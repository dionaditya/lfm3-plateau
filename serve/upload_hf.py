#!/usr/bin/env python3
"""Upload the LFM3 Plateau LoRA artifacts + model card to the HF Hub."""
import json
import os
import re
import sys
from pathlib import Path
from huggingface_hub import HfApi

REPO = os.environ.get("HF_REPO", "dionaditya/lfm3-1.7b-plateau-lora-longctx")
ADAPTER = Path(os.environ.get("ADAPTER_DIR", "/root/plateau-lfm3-results/adapter"))
CODE = Path(os.environ.get("CODE_DIR", "/root/plateau-lfm3-results/code"))
LOG = Path(os.environ.get("TRAIN_LOG", "/root/plateau-lfm3-results/train_long.log"))
CARD = Path("/root/plateau-lfm3-results/README.md")
TOKEN = os.environ["HF_TOKEN"]

log = LOG.read_text(errors="replace") if LOG.exists() else ""
steps = re.findall(r"^step (\d+)/(\d+) loss=([0-9.]+).*tok/s=([0-9]+) peak=([0-9.]+)GB", log, re.M)
last_step = steps[-1] if steps else ("400", "400", "n/a", "n/a", "n/a")
vals = re.findall(r"^val_loss=([0-9.]+)", log, re.M)
val_loss = vals[-1] if vals else "n/a"
packed = re.findall(r"packed (\d+) examples into (\d+) sequences", log)
pack_str = f"{packed[-1][0]} examples -> {packed[-1][1]} packed sequences" if packed else "n/a"
final_step_line = ""
for ln in log.splitlines():
    if ln.startswith("step 400/400"):
        final_step_line = ln
        break

card = f"""---
base_model: summerAIO/Diffusion-LFM3-1.7B-pre
library_name: peft
tags:
  - lora
  - peft
  - lfm3
  - plateau-rnn
  - long-context
  - creative-writing
  - roleplay
  - code
license: other
license_name: lfm-open-license-v1.0
language:
  - en
---

# LFM3-1.7B + Plateau RNN + LoRA — long-context (4096) creative & code

LoRA adapter plus a plateau-gated recurrent mixer grafted onto the 13 short-conv layers of
[`summerAIO/Diffusion-LFM3-1.7B-pre`](https://huggingface.co/summerAIO/Diffusion-LFM3-1.7B-pre),
trained on a single **NVIDIA V100 SXM2 16GB** with a 4096-token training context.

Live demo: <https://lfm3.qilion.web.id>

## What was trained

| | |
|---|---|
| Base model | `summerAIO/Diffusion-LFM3-1.7B-pre` (Lfm3ForCausalLM, 1.9B) |
| Method | LoRA r=16 / alpha=32 on q/k/v/o_proj + w1/w2/w3, plus full-fp32 plateau branch (13 conv layers) |
| Trainable params | 177.21M / 1899.9M (13.6M LoRA + ~163.6M plateau_proj + h_scale) |
| Precision | fp16 on CUDA (device auto-detect; CPU-friendly fallback) |
| Sequence length | **4096**, packed sequences, gradient checkpointing |
| Batch | 1 x grad-accum 8 |
| Optimiser | AdamW, lr 2e-4, cosine schedule, warmup 20 steps, grad clip 1.0 |
| Steps | 400 |
| Data | {pack_str} |

### Efficiency note

The plateau recurrence is a sequential scan over tokens. The reference Python loop took
~99% of wall clock (11.7 s fwd + 31.3 s bwd per 2048-token microbatch). This repo uses a
Triton forward/backward scan (`code/lfm3_plateau_graft.py`) that matches the reference
gradients to <1e-6 and brought training to ~{last_step[3]} tok/s at seq 4096.

## Results

| metric | value |
|---|---|
| final val loss | {val_loss} |
| last step | {last_step[0]}/{last_step[1]} |
| last logged loss | {last_step[2]} |
| throughput | {last_step[3]} tok/s |
| peak VRAM | {last_step[4]} GB of 16 |
| last line | `{final_step_line}` |

## Data (long-context additions)

Original 18-dataset code/CoT mix plus long-form creative additions:
- `zai-org/LongWriter-6k` (long-form writing instructions)
- `euclaise/writingprompts` (creative short stories)
- `agentlans/combined-roleplay` (multiturn roleplay; skipped in this run due to missing zstd codec)

17 datasets converted successfully; the two `angrygiraffe/` repos and `commitpackft` fail on
the current `datasets` release.

## Files

```
adapter_config.json
adapter_model.safetensors
plateau_state.pt            # fp32 plateau_proj weights + h_scale, 13 conv layers (~655 MB)
train_args.json
tokenizer.json / tokenizer_config.json / chat_template.jinja
train_long.log
code/                       # training + graft code (Triton scan included)
serve/                      # inference server, engine, loader, CLI chat, mac_setup.sh
```

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from lfm3_plateau_graft import graft_plateau, load_plateau_state

base_id = "summerAIO/Diffusion-LFM3-1.7B-pre"
adapter = "dionaditya/lfm3-1.7b-plateau-lora-longctx"
tok = AutoTokenizer.from_pretrained(adapter)
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16).to("cuda")
graft_plateau(base)
model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
load_plateau_state(model, torch.load("plateau_state.pt", map_location="cpu"))
model.eval()

msgs = [{{"role": "user", "content": "Write the opening of a slow-burn sci-fi novella."}}]
ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
          add_special_tokens=False, return_tensors="pt").to("cuda")
out = model.generate(**ids, max_new_tokens=512, do_sample=True, temperature=0.7,
                     top_p=0.9, pad_token_id=tok.pad_token_id)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

The plateau branch is required — loading the adapter without `graft_plateau` + `plateau_state.pt`
drops the recurrent mixer and changes the model.

### Run locally on a Mac (Apple Silicon / CPU)

The repo ships a device-agnostic serving stack under `serve/` (CUDA, Apple MPS or CPU):

```bash
cd serve
chmod +x mac_setup.sh && ./mac_setup.sh   # venv + deps + downloads this adapter
source .venv/bin/activate
python chat.py                            # terminal chat
uvicorn serve:app --host 127.0.0.1 --port 8000   # OpenAI-compatible API
```

On macOS Triton is unavailable, so the Plateau scan uses the pure-PyTorch loop — same math,
slower prefill. Device auto-detects CUDA > MPS > CPU (`LFM3_DEVICE` overrides; `LFM3_DTYPE=float32`
if MPS fp16 misbehaves). Lower `LFM3_CONTEXT_WINDOW` (e.g. 8192) for laptop speed. 16 GB unified
memory is recommended.
"""

CARD.write_text(card)
print(f"model card -> {CARD} ({len(card)} chars)", flush=True)

api = HfApi(token=TOKEN)
api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
print("repo ready", flush=True)

if ADAPTER.exists() and not os.environ.get("SKIP_ADAPTER"):
    api.upload_folder(folder_path=str(ADAPTER), repo_id=REPO, repo_type="model",
                      commit_message="Upload LoRA adapter, plateau state, tokenizer")
    print("adapter uploaded", flush=True)
else:
    print("adapter upload skipped", flush=True)

if CODE.exists():
    api.upload_folder(folder_path=str(CODE), path_in_repo="code", repo_id=REPO, repo_type="model",
                      allow_patterns=["*.py"], commit_message="Add training and graft code")
    print("code uploaded", flush=True)

SERVE = Path(__file__).resolve().parent
if SERVE.exists():
    api.upload_folder(folder_path=str(SERVE), path_in_repo="serve", repo_id=REPO, repo_type="model",
                      allow_patterns=["*.py", "mac_setup.sh"], ignore_patterns=["__pycache__/*"],
                      commit_message="Add serving stack (CUDA/MPS/CPU)")
    print("serve uploaded", flush=True)

if LOG.exists():
    api.upload_file(path_or_fileobj=str(LOG), path_in_repo="train_long.log", repo_id=REPO,
                    repo_type="model", commit_message="Add training log")
api.upload_file(path_or_fileobj=str(CARD), path_in_repo="README.md", repo_id=REPO,
                repo_type="model", commit_message="Add model card")
print("card uploaded", flush=True)

info = api.model_info(REPO, files_metadata=True, token=TOKEN)
files = sorted([(s.rfilename, getattr(s, "size", None)) for s in info.siblings])
print("VERIFY_FILES", json.dumps(files[:40]), flush=True)
print("VERIFY_URL", f"https://huggingface.co/{REPO}", flush=True)
