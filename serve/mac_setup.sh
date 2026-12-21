#!/usr/bin/env bash
# One-time setup for running LFM3-1.7B + Plateau RNN + LoRA locally on Apple Silicon (MPS) or CPU.
# Creates serve/.venv and downloads the adapter (~710 MB) into serve/lfm3-plateau-lora-long.
set -Eeuo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null; then
  echo "python3 not found; install Python 3.11+ (e.g. brew install python)"; exit 1
fi

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch "transformers==5.27.1" peft accelerate sentencepiece huggingface_hub fastapi uvicorn pydantic

if [ ! -f lfm3-plateau-lora-long/adapter_config.json ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download(
    "dionaditya/lfm3-1.7b-plateau-lora-longctx",
    local_dir="lfm3-plateau-lora-long",
    allow_patterns=["*.json", "*.safetensors", "*.pt", "*.jinja", "*.txt"],
    ignore_patterns=["train_long.log"],
)
print("adapter downloaded to", p)
PY
fi

python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "mps", bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()))
print("transformers", transformers.__version__, "peft", peft.__version__)
PY

echo
echo "Setup done. Run:"
echo "  source .venv/bin/activate && python chat.py"
echo "  source .venv/bin/activate && uvicorn serve:app --host 127.0.0.1 --port 8000"
