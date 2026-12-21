import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

P = "/Users/dion.aditya/.cache/huggingface/hub/models--summerAIO--Diffusion-LFM3-1.7B/snapshots/3210a07b5ff7db3580dc60e4c9c2f3535f22d087"

tok = AutoTokenizer.from_pretrained(P)
print("tok loaded", tok.bos_token_id, tok.eos_token_id, flush=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16).to(dev).eval()
print("load", round(time.time() - t0, 1), "s params", round(sum(x.numel() for x in m.parameters()) / 1e6, 1), "M dev", dev, flush=True)
ids = tok("The capital of France is", return_tensors="pt").input_ids.to(dev)
print("prompt ids", ids.shape, flush=True)
t0 = time.time()
with torch.no_grad():
    out = m(ids)
print("prefill", round(time.time() - t0, 2), "s params", flush=True)
lg = out.logits[0, -1].float()
print("top5", [(tok.decode([i]), round(float(v), 2)) for v, i in zip(*lg.topk(5))], flush=True)
t0 = time.time()
with torch.no_grad():
    gen = m.generate(ids, max_new_tokens=32, do_sample=False)
print("generate 32:", round(time.time() - t0, 2), "s", flush=True)
print("REPLY:", repr(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)), flush=True)
