"""Qilion wrapper: chat UI + proxy to the GPU instance's OpenAI-compatible API over SSH tunnel."""
import json
import os
import time
import urllib.request
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

BACKEND = os.environ.get("LFM3_BACKEND", "http://127.0.0.1:8830")
HERE = Path(__file__).resolve().parent
app = FastAPI(title="LFM3 Plateau Chat")


def _get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _post(url, payload, timeout=300):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/health")
def health():
    try:
        gpu = _get(f"{BACKEND}/health", timeout=5)
        return {"ok": True, "gpu": gpu, "backend": BACKEND}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    messages = body.get("messages") or []
    if not messages:
        return JSONResponse({"error": "messages required"}, status_code=400)
    # normalize: clients may carry content as a list of parts; the backend expects strings
    clean = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            continue
        c = m.get("content", "")
        if isinstance(c, list):
            c = "".join(str(x) for x in c)
        clean.append({"role": str(m["role"]), "content": str(c)})
    messages = clean
    temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.7)
    payload = {
        "model": "lfm3-1.7b-plateau-lora-longctx",
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.9,
    }
    max_tokens = body.get("max_tokens")
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    t0 = time.time()
    try:
        # run_in_threadpool: never block the event loop on a (potentially very long) generation
        out = await run_in_threadpool(_post, f"{BACKEND}/v1/chat/completions", payload, 3600)
    except Exception as e:
        return JSONResponse({"error": f"backend error: {e}"}, status_code=502)
    return {
        "reply": out["choices"][0]["message"]["content"],
        "usage": out.get("usage", {}),
        "timings": out.get("timings", {}),
        "elapsed_s": round(time.time() - t0, 2),
    }
