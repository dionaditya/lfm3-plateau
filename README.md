# lfm3-plateau

LFM3-1.7B fine-tuned with a **Plateau-gated recurrent state** grafted onto the model's
short-conv layers, plus LoRA, served with a **64k context window**.

- Base model: `summerAIO/Diffusion-LFM3-1.7B-pre` (native 256k positions, fp16 serving)
- Adapter: LoRA r=16 α=32 + fp32 Plateau RNN branch per conv layer (`plateau_state.pt`)
- Trained on a CloudRift V100 SXM2 16GB: 400 steps, seq_len 4096, packed sequences,
  grad checkpointing, val_loss 0.9026
- Serving context window: **65536 tokens** (prompt + generation share the window;
  requests omit `max_tokens` to generate until EOS)
- Weights: https://huggingface.co/dionaditya/lfm3-1.7b-plateau-lora-longctx
- Live endpoint: https://lfm3.qilion.web.id

## Layout

```
train/
  plateau_lfm3.py            from-scratch reference implementation of the Plateau LFM3
  lfm3_plateau_graft.py      grafts the Plateau branch onto real LFM3 conv layers
                             (Triton scan fwd/bwd; fp32 state; h_scale mixing)
  datasets_lfm3.py           dataset loading/packing for long-context training
  train_lfm3_plateau_lora.py LoRA + Plateau training loop (resume, caching, eval)
  run_real_lfm3.py           numerical parity check: graft vs reference
  probe_datasets.py, probe_ref.py   dataset/reference probes

serve/
  serve.py                   OpenAI-compatible FastAPI server (CUDA / MPS / CPU)
  engine.py                  generation loop (chunked prefill + manual sampling)
  loader.py                  device-agnostic model loader (base + graft + adapter)
  chat.py                    interactive terminal chat
  mac_setup.sh               one-shot Apple Silicon (MPS) / CPU setup
  app.py                     host-side chat UI + proxy (nginx -> :8820)
  index.html                 chat frontend (Max selector defaults to "Full (until stop)")
  upload_hf.py               pushes adapter + plateau state + model card to HF

deploy/
  systemd/                   lfm3-serve (GPU box), lfm3-web + lfm3-tunnel (host)
  nginx/lfm3.qilion.web.id.conf   TLS vhost, proxy timeouts 3600s for long generations
  autopilot.sh               watch training -> pull artifacts -> HF upload -> deploy -> verify

tests/
  test_longctx.py            ~50k-token needle-in-haystack recall test (runs on GPU box)
  test_fullgen.py            full-generation test: no max_tokens, expects > old 1024 cap
```

## Deployment topology

```
user -> https://lfm3.qilion.web.id (nginx, TLS)
     -> 127.0.0.1:8820  lfm3-web.service   (this host: chat UI + API wrapper)
     -> 127.0.0.1:8830  lfm3-tunnel.service (SSH -L to GPU box)
     -> GPU box 127.0.0.1:8000  lfm3-serve.service (V100, model in VRAM)
```

The GPU instance stays private; only the SSH tunnel and the nginx vhost face the internet.

## Reproducing

Train (on the GPU box, inside `plateau_lfm3/`):

```bash
source .venv/bin/activate
export USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u train_lfm3_plateau_lora.py \
  --seq-len 4096 --batch-size 1 --grad-accum 8 --max-steps 400 --lr 2e-4 \
  --pack --grad-checkpoint --save-every 50 \
  --cache-data lfm3_long_data.pt --output-dir lfm3-plateau-lora-long
```

Serve:

```bash
# GPU box
sudo install -m 644 deploy/systemd/lfm3-serve.service /etc/systemd/system/
sudo systemctl enable --now lfm3-serve     # loads base + graft + adapter, :8000

# host
sudo install -m 644 deploy/systemd/lfm3-tunnel.service deploy/systemd/lfm3-web.service /etc/systemd/system/
sudo systemctl enable --now lfm3-tunnel lfm3-web
sudo install -m 644 deploy/nginx/lfm3.qilion.web.id.conf /etc/nginx/sites-available/
sudo ln -sfn /etc/nginx/sites-available/lfm3.qilion.web.id /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
```

Context-window knobs (env on `lfm3-serve`): `LFM3_CONTEXT_WINDOW` (default 65536),
`LFM3_MAX_PROMPT_TOKENS`, `LFM3_MAX_NEW_TOKENS`. A request without `max_tokens`
generates until EOS or the end of the remaining window; an explicit `max_tokens`
is honored up to the remaining window.

## Run locally on a Mac (Apple Silicon / MPS)

```bash
git clone https://github.com/dionaditya/lfm3-plateau.git
cd lfm3-plateau/serve
chmod +x mac_setup.sh && ./mac_setup.sh      # venv + deps + adapter (~710 MB) from HF
source .venv/bin/activate
python chat.py                               # interactive terminal chat
# or an OpenAI-compatible server on http://127.0.0.1:8000:
uvicorn serve:app --host 127.0.0.1 --port 8000
```

- First run downloads the base model (~3.8 GB) from `summerAIO/Diffusion-LFM3-1.7B-pre`.
- Device auto-detects: CUDA > Apple MPS > CPU (`LFM3_DEVICE` overrides; `LFM3_DTYPE=float32` if MPS fp16 misbehaves).
- On a Mac Triton is unavailable, so the Plateau scan uses the pure-PyTorch loop (same math, slower prefill). Decode on M-series is memory-bandwidth bound; 16 GB unified memory is recommended, 8 GB works for short prompts.
- Default context window is 65536; lower it for speed on a laptop: `LFM3_CONTEXT_WINDOW=8192 python chat.py`. `LFM3_PREFILL_CHUNK` (default 512 on MPS) bounds transient attention memory.
- Adapter can also be fetched straight from HF: `serve/lfm3-plateau-lora-long` is a snapshot of `dionaditya/lfm3-1.7b-plateau-lora-longctx` (includes `plateau_state.pt`, which is required).

## Verify

```bash
curl -fsS https://lfm3.qilion.web.id/api/health          # expect context_window: 65536
# on the GPU box:
.venv/bin/python tests/test_longctx.py                    # 50k-token needle recall
.venv/bin/python tests/test_fullgen.py                    # generation past old 512/1024 caps
```