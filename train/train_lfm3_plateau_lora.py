"""LoRA + plateau-gate training of Diffusion-LFM3-1.7B on the curated dataset list.

Frozen base: LFM3-1.7B (bf16, MPS).
Trainable:  LoRA (r/alpha) on q/k/v/o_proj + w1/w2/w3, full fp32 plateau_proj
            (13 conv layers) and per-layer h_scale.

Usage (smoke test, ~2 min):
  /Users/dion.aditya/miniconda3/bin/python3 train_lfm3_plateau_lora.py \
      --max-steps 4 --seq-len 256 --limit-per-dataset 5 --cache-data data_smoke.pt

Full run:
  /Users/dion.aditya/miniconda3/bin/python3 train_lfm3_plateau_lora.py \
      --seq-len 1024 --batch-size 1 --grad-accum 8 --max-steps 400 --lr 2e-4 \
      --output-dir lfm3-plateau-lora
"""

import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from datasets_lfm3 import DATASETS, iter_examples
from lfm3_plateau_graft import graft_plateau, load_plateau_state, plateau_state_dict

P = os.environ.get("LFM3_MODEL_ID", "summerAIO/Diffusion-LFM3-1.7B-pre")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="lfm3-plateau-lora")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--hold-bias", type=float, default=4.0)
    ap.add_argument("--reset-bias", type=float, default=-2.0)
    ap.add_argument("--cand-std", type=float, default=2e-3)
    ap.add_argument("--h-scale-init", type=float, default=0.1)
    ap.add_argument("--limit-per-dataset", type=int, default=None)
    ap.add_argument("--cache-data", default="lfm3_lora_data.pt")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--keys", nargs="*", default=None)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-adapter-dir", default=None)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--pack", action="store_true", help="pack tokenized examples into full seq-len chunks")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    return ap.parse_args()


def pick_dtype(dev, arg):
    if arg != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[arg]
    if dev == "cuda":
        cap = torch.cuda.get_device_capability()
        return torch.bfloat16 if cap[0] >= 8 else torch.float16
    if dev == "mps":
        return torch.bfloat16
    return torch.float32


def build_cache(args, tok):
    if os.path.exists(args.cache_data) and not args.rebuild_cache:
        data = torch.load(args.cache_data, weights_only=False)
        print(f"loaded data cache {args.cache_data}: {len(data)} examples", flush=True)
        return data
    keys = set(args.keys) if args.keys else None
    entries = [e for e in DATASETS if (not keys or e["key"] in keys)]
    data = []
    for e in entries:
        lim = args.limit_per_dataset if args.limit_per_dataset is not None else e.get("limit", 800)
        n = 0
        try:
            for key, out in iter_examples(e, limit=lim, seed=args.seed, streaming=True):
                if isinstance(out, str):
                    text = out
                    ids = [tok.bos_token_id] + tok(text, add_special_tokens=False)["input_ids"]
                else:
                    try:
                        text = tok.apply_chat_template(out, tokenize=False, add_generation_prompt=False)
                    except Exception:
                        continue
                    ids = tok(text, add_special_tokens=False)["input_ids"]
                if len(ids) < 32:
                    continue
                data.append(ids[: args.seq_len])
                n += 1
            print(f"[data] {e['key']}: {n} examples", flush=True)
        except Exception as ex:
            print(f"[data] {e['key']} FAILED: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
    torch.save(data, args.cache_data)
    print(f"cached {len(data)} examples -> {args.cache_data}", flush=True)
    return data


def pack_examples(data, seq_len, min_len=32):
    """Concatenate examples (each already starts with BOS) into near-full seq_len chunks."""
    packed, buf = [], []
    for ex in data:
        ex = ex[:seq_len]
        if len(ex) >= seq_len:
            if len(buf) >= min_len:
                packed.append(buf[:seq_len])
                buf = []
            packed.append(ex)
            continue
        if len(buf) + len(ex) > seq_len:
            if len(buf) >= min_len:
                packed.append(buf)
            buf = []
        buf.extend(ex)
    if len(buf) >= min_len:
        packed.append(buf)
    return packed


def build_model(args, dev, dtype):
    tok = AutoTokenizer.from_pretrained(P)
    base = AutoModelForCausalLM.from_pretrained(P, dtype=dtype).to(dev)
    for p in base.parameters():
        p.requires_grad_(False)
    graft_plateau(base, hold_bias=args.hold_bias, reset_bias=args.reset_bias,
                  cand_std=args.cand_std, h_scale_init=args.h_scale_init)
    if args.grad_checkpoint:
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

    if args.resume_adapter_dir and os.path.isdir(args.resume_adapter_dir):
        model = PeftModel.from_pretrained(base, args.resume_adapter_dir, is_trainable=True)
        pfile = os.path.join(args.resume_adapter_dir, "plateau_state.pt")
        if os.path.exists(pfile):
            load_plateau_state(model, torch.load(pfile, weights_only=False))
    else:
        lcfg = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
        )
        model = get_peft_model(base, lcfg)

    # plateau branch must stay trainable (get_peft_model froze it)
    for n, p in model.named_parameters():
        if "plateau_proj" in n or "h_scale" in n:
            p.requires_grad_(True)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    ntrain = sum(p.numel() for _, p in trainable)
    print(f"trainable: {ntrain/1e6:.2f}M / {total/1e6:.1f}M params", flush=True)
    return model, tok, trainable


def collate(examples, pad_id, device):
    L = max(len(e) for e in examples)
    B = len(examples)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    for i, e in enumerate(examples):
        t = torch.tensor(e, dtype=torch.long)
        ids[i, : len(e)] = t
        labels[i, : len(e)] = t
        attn[i, : len(e)] = 1
    return ids.to(device), labels.to(device), attn.to(device)


def save_ckpt(model, args, step):
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    torch.save(plateau_state_dict(model), os.path.join(args.output_dir, "plateau_state.pt"))
    with open(os.path.join(args.output_dir, "train_args.json"), "w") as f:
        json.dump({**vars(args), "step": step}, f, indent=2)
    print(f"saved checkpoint -> {args.output_dir} (step {step})", flush=True)


@torch.no_grad()
def sample_generation(model, tok, dev, prompt="Write a short story about a lighthouse keeper who finds a message in a bottle."):
    model.eval()
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    t0 = time.time()
    out = model.generate(ids, max_new_tokens=64, do_sample=False)
    txt = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    print(f"[sample] {txt!r} ({time.time()-t0:.1f}s)", flush=True)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = pick_dtype(dev, args.dtype)
    if dev == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability()} arch={torch.cuda.get_arch_list()}", flush=True)
    print(f"device={dev} dtype={dtype}", flush=True)

    model, tok, trainable = build_model(args, dev, dtype)
    data = build_cache(args, tok)
    if not data:
        raise SystemExit("no training data")
    if args.pack:
        before = len(data)
        data = pack_examples(data, args.seq_len)
        print(f"packed {before} examples into {len(data)} sequences of <= {args.seq_len} tokens", flush=True)

    rng = random.Random(args.seed)
    val_n = min(100, max(4, len(data) // 20))
    idx = list(range(len(data)))
    rng.shuffle(idx)
    val_ids = set(idx[:val_n])
    train_data = [data[i] for i in idx[val_n:]]
    val_data = [data[i] for i in idx[:val_n]]
    print(f"train={len(train_data)} val={len(val_data)} seq_len={args.seq_len}", flush=True)

    if args.eval_only:
        sample_generation(model, tok, dev)
        with torch.no_grad():
            model.eval()
            tot = 0.0
            for j in range(0, len(val_data), args.batch_size):
                ids, labels, attn = collate(val_data[j:j + args.batch_size], tok.pad_token_id, dev)
                loss = model(input_ids=ids, attention_mask=attn, labels=labels).loss
                tot += float(loss)
            print(f"val_loss={tot / max(1, math.ceil(len(val_data)/args.batch_size)):.4f}", flush=True)
        return

    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps = max(1, args.max_steps)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=min(20, steps // 10), num_training_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and dtype == torch.float16)) if dev == "cuda" else None

    model.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    t0 = time.time()
    loss_sum = 0.0
    tok_seen = 0
    while step < steps and train_data:
        batch = [rng.choice(train_data) for _ in range(args.batch_size)]
        ids, labels, attn = collate(batch, tok.pad_token_id, dev)
        out = model(input_ids=ids, attention_mask=attn, labels=labels)
        loss = out.loss
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss / args.grad_accum).backward()
        else:
            (loss / args.grad_accum).backward()
        loss_sum += float(loss.detach())
        tok_seen += int(attn.sum())
        micro += 1
        if micro % args.grad_accum != 0:
            continue
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        if scaler is not None and scaler.is_enabled():
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 5 == 0 or step == 1 or step == steps:
            holds = [l.conv.last_mean_hold for l in model.base_model.model.model.layers if not l.is_attention_layer]
            scales = [float(l.conv.h_scale.detach()) for l in model.base_model.model.model.layers if not l.is_attention_layer]
            dt = time.time() - t0
            mem = 0.0
            if dev == "mps":
                mem = torch.mps.current_allocated_memory() / 1e9
            elif dev == "cuda":
                mem = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"step {step}/{steps} loss={loss_sum/micro:.4f} lr={sched.get_last_lr()[0]:.2e} "
                f"hold={sum(holds)/len(holds):.3f} h_scale={sum(scales)/len(scales):.3f} "
                f"tok/s={tok_seen/max(dt,1e-6):.0f} peak={mem:.1f}GB",
                flush=True,
            )
        loss_sum = 0.0
        micro = 0
        if step % args.save_every == 0:
            save_ckpt(model, args, step)

    save_ckpt(model, args, step)
    sample_generation(model, tok, dev)
    model.eval()
    with torch.no_grad():
        tot = 0.0
        n = 0
        for j in range(0, len(val_data), args.batch_size):
            ids, labels, attn = collate(val_data[j:j + args.batch_size], tok.pad_token_id, dev)
            tot += float(model(input_ids=ids, attention_mask=attn, labels=labels).loss)
            n += 1
        print(f"val_loss={tot/max(n,1):.4f}", flush=True)


if __name__ == "__main__":
    main()
