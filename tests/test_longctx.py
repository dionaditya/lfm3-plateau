"""Needle-in-haystack at a target context size. Usage: test_longctx.py [target_tokens]"""
import json, sys, time, urllib.request
from transformers import AutoTokenizer

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 52000
tok = AutoTokenizer.from_pretrained("/home/riftuser/plateau_lfm3/lfm3-plateau-lora-long")
needle = "The secret access code for Vault 9 is BANANA-7421."
# varied filler, closer to a real long document than one repeated paragraph
FILLER = [
    "The railway administration published its annual report, noting a modest increase in freight tonnage across the northern corridor.",
    "Researchers at the marine institute recorded unusually warm sea surface temperatures along the continental shelf during late summer.",
    "A local bakery introduced a sourdough starter that has been maintained continuously since the workshop opened in the nineteenth century.",
    "The committee debated the proposed zoning changes for three hours before voting to defer the decision to the next quarterly meeting.",
    "Engineers discovered a hairline fracture in the weld seam and recommended ultrasonic re-inspection of all similar joints.",
    "The orchestra's spring program pairs a Mozart symphony with two contemporary commissions from composers in the region.",
    "Meteorologists expect a slow-moving frontal system to bring scattered showers through the weekend, with clearing by Tuesday.",
    "The archive team digitized twelve thousand photographic plates, correcting for silver mirroring and edge deterioration as they went.",
    "Field notes from the expedition describe a previously undocumented species of cave beetle found near the subterranean river.",
    "The stock exchange closed slightly lower after the central bank left its benchmark rate unchanged and signaled patience on cuts.",
]
parts = [needle]
i = 0
cur_len = len(tok(needle, add_special_tokens=False)["input_ids"])
while cur_len < TARGET - 400:
    i += 1
    seg = f"{i}. {FILLER[i % len(FILLER)]} "
    parts.append(seg)
    cur_len += len(tok(seg, add_special_tokens=False)["input_ids"])
text = "\n".join(parts)
prompt = text + f"\n\nQuestion: What is the secret access code for Vault 9? Answer with only the code.\n"
n = len(tok(prompt, add_special_tokens=False)["input_ids"])
print(f"target={TARGET} prompt tokens: {n}", flush=True)

body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
                  "max_tokens": 512}).encode()
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=1500) as r:
        d = json.loads(r.read())
    reply = d["choices"][0]["message"]["content"]
    if isinstance(reply, list):
        reply = "".join(str(x) for x in reply)
    print(json.dumps({"usage": d["usage"], "timings": d["timings"],
                      "finish": d["choices"][0]["finish_reason"],
                      "reply": reply[:400], "wall_s": round(time.time() - t0, 1)}, indent=1))
except Exception as e:
    print("ERROR:", e, flush=True)
    raise