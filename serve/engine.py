"""Generation engine for LFM3-1.7B + Plateau RNN + LoRA (device-agnostic)."""
import os
import threading
import time

import torch
from transformers.cache_utils import DynamicCache

MODEL_NAME = "lfm3-1.7b-plateau-lora-longctx"


class Lfm3Engine:
    def __init__(self, tok, model, device, context_window=None, max_prompt_tokens=None,
                 max_new_tokens=None, prefill_chunk=None):
        self.tok = tok
        self.model = model
        self.device = torch.device(device)
        self.context_window = int(context_window or os.environ.get("LFM3_CONTEXT_WINDOW", "65536"))
        self.max_prompt_tokens = int(max_prompt_tokens or os.environ.get("LFM3_MAX_PROMPT_TOKENS", str(self.context_window)))
        self.max_new_tokens = int(max_new_tokens or os.environ.get("LFM3_MAX_NEW_TOKENS", str(self.context_window)))
        if prefill_chunk is None:
            # V100 has no flash-attention kernel and LFM3 passes explicit masks, so a single
            # long forward materialises a huge math-backend attention matrix; MPS/CPU want
            # smaller chunks still. Chunking bounds transient attention memory.
            default_chunk = {"cuda": 1024, "mps": 512}.get(self.device.type, 128)
            prefill_chunk = os.environ.get("LFM3_PREFILL_CHUNK", str(default_chunk))
        self.prefill_chunk = int(prefill_chunk)
        self.lock = threading.Lock()

    def render_prompt(self, messages):
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs]
            parts.append("<|im_start|>assistant\n")
            return "\n".join(parts)

    def _prefill(self, ids, cache):
        logits = None
        for i in range(0, ids.shape[1], self.prefill_chunk):
            out = self.model(ids[:, i:i + self.prefill_chunk], cache=cache, use_cache=True)
            logits = out.logits[:, -1, :]
        return logits

    @staticmethod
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

    def chat(self, messages, max_tokens=None, temperature=0.7, top_p=0.9):
        """temperature/top_p may be None (defaults applied)."""
        if temperature is None:
            temperature = 0.7
        if top_p is None:
            top_p = 0.9
        prompt = self.render_prompt(messages)
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if ids.shape[1] > self.max_prompt_tokens:
            ids = ids[:, -self.max_prompt_tokens:]
        if ids.shape[1] == 0:
            raise ValueError("empty prompt after tokenization")
        ids = ids.to(self.device)
        remaining = max(1, self.context_window - int(ids.shape[1]))
        if max_tokens is not None:
            max_new = max(1, min(int(max_tokens), remaining))
        else:
            max_new = min(remaining, self.max_new_tokens)  # full generation until EOS or window end
        temp = float(0.7 if temperature is None else temperature)
        p = float(0.9 if top_p is None else top_p)
        t0 = time.time()
        with self.lock, torch.no_grad():
            cache = DynamicCache(config=self.model.config)
            logits = self._prefill(ids, cache)
            new_tokens = []
            cur = logits
            for _ in range(max_new):
                nxt = self._sample_next(cur, temp, p)
                new_tokens.append(nxt)
                if int(nxt[0, 0]) == self.tok.eos_token_id:
                    break
                cur = self.model(nxt, cache=cache, use_cache=True).logits[:, -1, :]
        new_ids = torch.cat(new_tokens, dim=-1)[0]  # 1-D: tok.decode() returns a list for 2-D input
        dt = time.time() - t0
        text = self.tok.decode(new_ids, skip_special_tokens=True)
        n_new = int(new_ids.shape[0])
        hit_eos = int(new_ids[-1]) == self.tok.eos_token_id
        return {
            "text": text,
            "prompt_tokens": int(ids.shape[1]),
            "completion_tokens": n_new,
            "total_tokens": int(ids.shape[1]) + n_new,
            "elapsed_s": round(dt, 2),
            "tokens_per_s": round(n_new / max(dt, 1e-6), 1),
            "finish_reason": "stop" if hit_eos else "length",
        }

    def device_info(self):
        d = {"type": self.device.type, "name": self.device.type}
        try:
            if self.device.type == "cuda":
                d["name"] = torch.cuda.get_device_name(0)
                d["memory_alloc_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
            elif self.device.type == "mps":
                d["name"] = "Apple MPS"
                if hasattr(torch.mps, "current_allocated_memory"):
                    d["memory_alloc_gb"] = round(torch.mps.current_allocated_memory() / 1e9, 2)
        except Exception:
            pass
        return d
