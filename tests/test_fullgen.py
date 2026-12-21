"""Full-generation test: no max_tokens in request -> must run until EOS, well past old 512/1024 caps."""
import json, time, urllib.request

body = json.dumps({"messages": [{"role": "user",
    "content": "Output every integer from 1 to 300, one number per line. No other text."}],
    "temperature": 0.0}).encode()
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=3000) as r:
    d = json.loads(r.read())
reply = d["choices"][0]["message"]["content"]
if isinstance(reply, list):
    reply = "".join(str(x) for x in reply)
lines = reply.splitlines()
out = {"usage": d["usage"], "timings": d["timings"], "finish": d["choices"][0]["finish_reason"],
       "wall_s": round(time.time() - t0, 1),
       "first_lines": lines[:3], "last_lines": lines[-3:],
       "n_lines": len(lines),
       "contains_300": "\n300" in reply or reply.strip().endswith("300")}
json.dump(out, open("/home/riftuser/plateau_lfm3/fullgen_test.json", "w"), indent=1)
print(json.dumps(out, indent=1))