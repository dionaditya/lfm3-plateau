"""Needle test: ~50k-token prompt, fact at the very start, recall at the end."""
import json, time, urllib.request
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/home/riftuser/plateau_lfm3/lfm3-plateau-lora-long")
needle = "The secret access code for Vault 9 is BANANA-7421."
para = ("The quick brown fox jumps over the lazy dog while the rest of the world keeps turning "
        "around the sun at a steady and predictable pace, year after year, without complaint. ")
p_ids = len(tok(para, add_special_tokens=False)["input_ids"])
n_paras = 49000 // p_ids
text = needle + "\n" + "\n".join(f"{i}. {para}" for i in range(n_paras))
prompt = text + "\n\nQuestion: What is the secret access code for Vault 9? Answer with only the code.\n"
n = len(tok(prompt, add_special_tokens=False)["input_ids"])
print(f"prompt tokens: {n}", flush=True)
assert n > 40000, "prompt too short"

body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0.0}).encode()
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=1500) as r:
        d = json.loads(r.read())
    print(json.dumps({"usage": d["usage"], "timings": d["timings"],
                      "reply": d["choices"][0]["message"]["content"][:300],
                      "wall_s": round(time.time() - t0, 1)}, indent=1))
except Exception as e:
    print("ERROR:", e, flush=True)
    raise