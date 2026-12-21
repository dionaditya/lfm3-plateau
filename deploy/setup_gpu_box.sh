#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -q "transformers==5.27.1" peft datasets accelerate sentencepiece huggingface_hub hf_transfer || {
  python -m pip install -q "transformers>=5.22.2" peft datasets accelerate sentencepiece huggingface_hub hf_transfer
}
python - <<'PY'
import torch, transformers, peft, datasets
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("cap", torch.cuda.get_device_capability(), "arch", torch.cuda.get_arch_list())
print("transformers", transformers.__version__, "peft", peft.__version__, "datasets", datasets.__version__)
PY
