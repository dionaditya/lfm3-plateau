"""Equivalence check: chunked prefill + manual greedy loop must match single-pass generate()."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from lfm3_plateau_graft import graft_plateau, load_plateau_state

MODEL_ID = "summerAIO/Diffusion-LFM3-1.7B-pre"
ADAPTER = "/home/riftuser/plateau_lfm3/lfm3-plateau-lora-long"
tok = AutoTokenizer.from_pretrained(ADAPTER)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to("cuda")
for p in base.parameters():
    p.requires_grad_(False)
graft_plateau(base)
model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
load_plateau_state(model, torch.load(f"{ADAPTER}/plateau_state.pt", map_location="cpu", weights_only=False))
model.eval()

prompt = "The capital of France is Paris. The capital of Japan is "
ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")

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

print("A(generate):", repr(tok.decode(torch.tensor(genA))))
print("B(chunked) :", repr(tok.decode(torch.tensor(genB))))
print("MATCH" if genA == genB else "MISMATCH", f"lenA={len(genA)} lenB={len(genB)}")