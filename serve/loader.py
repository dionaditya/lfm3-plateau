"""Shared loader for LFM3-1.7B + Plateau RNN + LoRA. Works on CUDA, Apple MPS and CPU.

Environment:
  LFM3_MODEL_ID  base model (default summerAIO/Diffusion-LFM3-1.7B-pre)
  LFM3_ADAPTER   adapter directory (adapter_config.json, adapter_model.safetensors,
                 plateau_state.pt, tokenizer files). Default: ./lfm3-plateau-lora-long
  LFM3_DEVICE    auto (default) | cuda | mps | cpu
  LFM3_DTYPE     float16/fp16 | bfloat16/bf16 | float32/fp32. Default: fp16 on cuda/mps, fp32 on cpu
"""
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Locate lfm3_plateau_graft.py: flat (GPU box / HF download), ../train (git repo), ../code (HF repo)
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (_HERE, os.path.join(_HERE, "..", "train"), os.path.join(_HERE, "..", "code")):
    if os.path.exists(os.path.join(_cand, "lfm3_plateau_graft.py")) and _cand not in sys.path:
        sys.path.insert(0, _cand)
from lfm3_plateau_graft import graft_plateau, load_plateau_state

MODEL_ID = os.environ.get("LFM3_MODEL_ID", "summerAIO/Diffusion-LFM3-1.7B-pre")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ADAPTER = os.path.join(HERE, "lfm3-plateau-lora-long")
ADAPTER_DIR = os.environ.get("LFM3_ADAPTER", DEFAULT_ADAPTER)

_DTYPES = {
    "float16": torch.float16, "fp16": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float32": torch.float32, "fp32": torch.float32,
}


def pick_device():
    want = os.environ.get("LFM3_DEVICE", "auto").lower()
    if want != "auto":
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device):
    want = os.environ.get("LFM3_DTYPE", "").lower()
    if want:
        return _DTYPES[want]
    if device.type == "cpu":
        return torch.float32
    return torch.float16


def load_model():
    tok_src = ADAPTER_DIR if os.path.exists(os.path.join(ADAPTER_DIR, "tokenizer_config.json")) else MODEL_ID
    print(f"loading tokenizer from {tok_src}", flush=True)
    tok = AutoTokenizer.from_pretrained(tok_src)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = pick_device()
    dtype = pick_dtype(device)
    print(f"loading base {MODEL_ID} on {device} ({dtype})", flush=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    graft_plateau(base)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR, is_trainable=False)
    pfile = os.path.join(ADAPTER_DIR, "plateau_state.pt")
    if os.path.exists(pfile):
        load_plateau_state(model, torch.load(pfile, map_location="cpu", weights_only=False))
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"model ready on {device}", flush=True)
    return tok, model, device
