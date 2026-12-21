"""OpenAI-compatible inference server for LFM3-1.7B + Plateau RNN + LoRA.

Runs on CUDA, Apple Silicon (MPS) or CPU. See loader.py for environment knobs.
"""
import os
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from engine import MODEL_NAME, Lfm3Engine
from loader import ADAPTER_DIR, MODEL_ID, load_model

tok, model, device = load_model()
engine = Lfm3Engine(tok, model, device)

app = FastAPI(title="LFM3 Plateau LoRA API")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = MODEL_NAME
    messages: list[Message]
    max_tokens: int | None = engine.max_new_tokens
    temperature: float | None = 0.7
    top_p: float | None = 0.9


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "base": MODEL_ID,
        "adapter": ADAPTER_DIR,
        "context_window": engine.context_window,
        "device": engine.device_info(),
    }


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "created": int(time.time()), "owned_by": "dionaditya"}]}


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    msgs = [m.model_dump() for m in req.messages]
    try:
        out = engine.chat(msgs, max_tokens=req.max_tokens, temperature=req.temperature, top_p=req.top_p)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "id": f"chatcmpl-{int(time.time()*1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": out["text"]}, "finish_reason": out["finish_reason"]}],
        "usage": {"prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"], "total_tokens": out["total_tokens"]},
        "timings": {"elapsed_s": out["elapsed_s"], "tokens_per_s": out["tokens_per_s"]},
    }
