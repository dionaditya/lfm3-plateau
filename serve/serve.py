"""OpenAI-compatible inference server for LFM3-1.7B + Plateau RNN + LoRA (GPU box)."""
import os
import threading
import time

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from lfm3_plateau_graft import graft_plateau, load_plateau_state

MODEL_ID = os.environ.get("LFM3_MODEL_ID", "summerAIO/Diffusion-LFM3-1.7B-pre")
ADAPTER_DIR = os.environ.get("LFM3_ADAPTER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lfm3-plateau-lora-long"))
CONTEXT_WINDOW = int(os.environ.get("LFM3_CONTEXT_WINDOW", "65536"))  # 64k ctx; base model natively supports 256k positions
MAX_PROMPT_TOKENS = int(os.environ.get("LFM3_MAX_PROMPT_TOKENS", str(CONTEXT_WINDOW)))
MAX_NEW_TOKENS = int(os.environ.get("LFM3_MAX_NEW_TOKENS", str(CONTEXT_WINDOW)))  # safety ceiling; default = fill remaining window
MODEL_NAME = "lfm3-1.7b-plateau-lora-longctx"

print(f"loading tokenizer from {ADAPTER_DIR}", flush=True)
tok = AutoTokenizer.from_pretrained(ADAPTER_DIR if os.path.exists(os.path.join(ADAPTER_DIR, "tokenizer_config.json")) else MODEL_ID)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
print(f"loading base {MODEL_ID} (fp16 cuda)", flush=True)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to("cuda")
for p in base.parameters():
    p.requires_grad_(False)
graft_plateau(base)
from peft import PeftModel
model = PeftModel.from_pretrained(base, ADAPTER_DIR, is_trainable=False)
pfile = os.path.join(ADAPTER_DIR, "plateau_state.pt")
if os.path.exists(pfile):
    load_plateau_state(model, torch.load(pfile, map_location="cpu", weights_only=False))
model.eval()
torch.cuda.empty_cache()
print(f"model ready; vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

app = FastAPI(title="LFM3 Plateau LoRA API")
_lock = threading.Lock()


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = MODEL_NAME
    messages: list[Message]
    max_tokens: int | None = MAX_NEW_TOKENS
    temperature: float | None = 0.7
    top_p: float | None = 0.9


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "base": MODEL_ID,
        "adapter": ADAPTER_DIR,
        "context_window": CONTEXT_WINDOW,
        "vram_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "device": torch.cuda.get_device_name(0),
    }


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "created": int(time.time()), "owned_by": "dionaditya"}]}


def render_prompt(messages):
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = []
        for m in msgs:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)


PREFILL_CHUNK = int(os.environ.get("LFM3_PREFILL_CHUNK", "1024"))


def _prefill(ids, cache):
    """Forward the prompt in chunks. V100 has no flash-attention SDPA kernel and LFM3 passes
    explicit masks, so a single 50k+ forward materialises a huge math-backend attention matrix
    and OOMs; chunking bounds transient attention memory to ~chunk x full-kv."""
    logits = None
    for i in range(0, ids.shape[1], PREFILL_CHUNK):
        out = model(ids[:, i:i + PREFILL_CHUNK], cache=cache, use_cache=True)
        logits = out.logits[:, -1, :]
    return logits


def _sample_next(logits, temp, top_p):
    if temp <= 0:
        return logits.argmax(-1, keepdim=True)
    probs = torch.softmax(logits.float() / temp, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        drop = cum > top_p
        drop[..., 1:] = drop[..., :-1].clone()  # keep the first token that crosses top_p
        drop[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    return torch.multinomial(probs, num_samples=1)


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    msgs = [m.model_dump() for m in req.messages]
    prompt = render_prompt(msgs)
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
    if ids.shape[1] > MAX_PROMPT_TOKENS:
        ids = ids[:, -MAX_PROMPT_TOKENS:]
    if ids.shape[1] == 0:
        raise HTTPException(status_code=400, detail="empty prompt after tokenization")
    ids = ids.to("cuda")
    remaining = max(1, CONTEXT_WINDOW - int(ids.shape[1]))
    if req.max_tokens is not None:
        max_new = max(1, min(int(req.max_tokens), remaining))
    else:
        max_new = min(remaining, MAX_NEW_TOKENS)  # full generation until EOS or window end
    temp = float(req.temperature if req.temperature is not None else 0.7)
    top_p = float(req.top_p if req.top_p is not None else 0.9)
    t0 = time.time()
    with _lock:
        with torch.no_grad():
            cache = DynamicCache(config=model.config)
            logits = _prefill(ids, cache)
            new_tokens = []
            cur = logits
            for _ in range(max_new):
                nxt = _sample_next(cur, temp, top_p)
                new_tokens.append(nxt)
                if int(nxt[0, 0]) == tok.eos_token_id:
                    break
                cur = model(nxt, cache=cache, use_cache=True).logits[:, -1, :]
    new_ids = torch.cat(new_tokens, dim=-1)[0]  # 1-D: tok.decode() returns a list for 2-D input
    dt = time.time() - t0
    text = tok.decode(new_ids, skip_special_tokens=True)
    n_new = int(new_ids.shape[0])
    hit_eos = int(new_ids[-1]) == tok.eos_token_id
    return {
        "id": f"chatcmpl-{int(time.time()*1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop" if hit_eos else "length"}],
        "usage": {"prompt_tokens": int(ids.shape[1]), "completion_tokens": n_new, "total_tokens": int(ids.shape[1]) + n_new},
        "timings": {"elapsed_s": round(dt, 2), "tokens_per_s": round(n_new / max(dt, 1e-6), 1)},
    }
