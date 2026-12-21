"""Equivalence check: chunked prefill + manual greedy loop must match single-pass generate()."""
import os
import sys

import torch
from transformers.cache_utils import DynamicCache

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.join(HERE, "..", "serve")
sys.path.insert(0, SERVE)
from loader import load_model  # noqa: E402

tok, model, device = load_model()

prompt = "The capital of France is Paris. The capital of Japan is "
ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)

with torch.no_grad():
    outA = model.generate(input_ids=ids, max_new_tokens=48, do_sample=False, use_cache=True,
                          pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
genA = outA[0][ids.shape[1]:].tolist()

CHUNK = 8  # force many chunks
with torch.no_grad():
    cache = DynamicCache(config=model.config)
    logits = None
    for i in range(0, ids.shape[1], CHUNK):
        o = model(ids[:, i:i + CHUNK], cache=cache, use_cache=True)
        logits = o.logits[:, -1, :]
    toks = []
    cur = logits
    for _ in range(48):
        nxt = cur.argmax(-1, keepdim=True)
        toks.append(int(nxt[0, 0]))
        if int(nxt[0, 0]) == tok.eos_token_id:
            break
        cur = model(nxt, cache=cache, use_cache=True).logits[:, -1, :]
genB = toks

print("device:", device)
print("A(generate):", repr(tok.decode(torch.tensor(genA))))
print("B(chunked) :", repr(tok.decode(torch.tensor(genB))))
print("MATCH" if genA == genB else "MISMATCH", f"lenA={len(genA)} lenB={len(genB)}")
