#!/usr/bin/env bash
# Autonomous pipeline: watch training -> pull artifacts -> upload HF -> deploy GPU API + host chat UI + TLS -> Telegram.
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
LOG=/root/plateau-lfm3-autopilot.log
exec >>"$LOG" 2>&1

HOST=185.165.50.63
SSH_OPTS="-i /root/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o ServerAliveInterval=15"
SSH="ssh $SSH_OPTS riftuser@${HOST}"
SCP="scp $SSH_OPTS"
DOMAIN=lfm3.qilion.web.id
WEB_DIR=/root/plateau-lfm3-web
RES=/root/plateau-lfm3-results
HF_REPO=dionaditya/lfm3-1.7b-plateau-lora-longctx
CHAT_ID=8636214214

TG_TOKEN=$(grep -E '^TELEGRAM_BOT_TOKEN=' /root/.hermes/.env | tail -1 | cut -d= -f2- | tr -d "\"'\r ")
tg() {
  [ -n "${TG_TOKEN:-}" ] || return 0
  curl -sS -m 30 -X POST "https://api.telegram.org/bot${TG_TOKEN}/sendMessage" \
    -d "chat_id=${CHAT_ID}" --data-urlencode "text=$1" -d "disable_web_page_preview=true" >/dev/null 2>&1 || true
}
say() {
  local ts
  ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  echo "[$ts] $1"
  tg "$1"
}
fail() {
  say "❌ LFM3 autopilot failed: $1"
  touch /root/plateau-lfm3-autopilot.failed
  exit 1
}

[ -n "${HF_TOKEN:-}" ] || fail "HF_TOKEN not present in environment"
say "🤖 Autopilot armed. Watching training on CloudRift V100 SXM2 (\$0.25/h). Reports every ~15 min; will notify when training finishes, uploads to HF, and deploys https://${DOMAIN}."

# ---------------------------------------------------------------- wait for training
last_report=0
while true; do
  OUT=$($SSH 'tail -n 25 /home/riftuser/plateau_lfm3/train_long.log' 2>/dev/null || true)
  LAST=$(printf '%s\n' "$OUT" | grep -E '^step [0-9]+/[0-9]+' | tail -1)
  if printf '%s\n' "$OUT" | grep -q '^val_loss='; then
    VAL=$(printf '%s\n' "$OUT" | grep '^val_loss=' | tail -1)
    say "✅ Training finished: ${LAST:-step unknown} | ${VAL}"
    break
  fi
  ALIVE=$($SSH 'pgrep -f train_lfm3_plateau_lora.py >/dev/null && echo yes || echo no' 2>/dev/null || echo unknown)
  if [ "$ALIVE" = "no" ]; then
    say "⚠️ Training process missing without val_loss; attempting resume from checkpoint."
    $SSH 'cd /home/riftuser/plateau_lfm3 && tmux kill-session -t train 2>/dev/null; tmux new-session -d -s train "source .venv/bin/activate && export USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && python -u train_lfm3_plateau_lora.py --resume-adapter-dir lfm3-plateau-lora-long --seq-len 4096 --batch-size 1 --grad-accum 8 --max-steps 400 --lr 2e-4 --pack --grad-checkpoint --save-every 50 --cache-data lfm3_long_data.pt --output-dir lfm3-plateau-lora-long 2>&1 | tee -a train_long.log"' || true
    sleep 30
  fi
  NOW=$(date +%s)
  if [ $((NOW - last_report)) -ge 900 ]; then
    say "⏳ Training progress: ${LAST:-starting} · V100 SXM2 · ~18.5s/step"
    last_report=$NOW
  fi
  sleep 60
done

# ---------------------------------------------------------------- collect artifacts
mkdir -p "$RES/adapter" "$RES/code"
say "📥 Saving tokenizer and pulling adapter + plateau state (~700 MB) to this host."
$SSH 'cd /home/riftuser/plateau_lfm3 && source .venv/bin/activate && python - <<'"'"'PY'"'"'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("summerAIO/Diffusion-LFM3-1.7B-pre")
tok.save_pretrained("lfm3-plateau-lora-long")
print("tokenizer saved")
PY' || fail "tokenizer save failed"

$SSH 'tar czf /home/riftuser/plateau_lfm3/artifacts.tgz -C /home/riftuser/plateau_lfm3 lfm3-plateau-lora-long train_long.log' || fail "tar artifacts failed"
$SCP "riftuser@${HOST}:/home/riftuser/plateau_lfm3/artifacts.tgz" "$RES/artifacts.tgz" || fail "scp artifacts failed"
tar xzf "$RES/artifacts.tgz" -C "$RES" || fail "untar artifacts failed"
cp -r "$RES/lfm3-plateau-lora-long/." "$RES/adapter/"
rm -rf "$RES/artifacts.tgz" "$RES/lfm3-plateau-lora-long"
for f in lfm3_plateau_graft.py train_lfm3_plateau_lora.py datasets_lfm3.py; do
  $SCP "riftuser@${HOST}:/home/riftuser/plateau_lfm3/${f}" "$RES/code/${f}" || true
done
ls -lh "$RES/adapter" || true
say "📦 Artifacts pulled to ${RES} ($(du -sh "$RES/adapter" | cut -f1))."

# ---------------------------------------------------------------- upload to HF
say "☁️ Uploading adapter, plateau state and model card to https://huggingface.co/${HF_REPO} ..."
HF_REPO="$HF_REPO" ADAPTER_DIR="$RES/adapter" CODE_DIR="$RES/code" TRAIN_LOG="$RES/train_long.log" \
  /root/.venvs/tts/bin/python "$WEB_DIR/upload_hf.py" > "$RES/upload_hf.log" 2>&1
UP_RC=$?
if [ $UP_RC -eq 0 ]; then
  say "📤 Uploaded to HF: https://huggingface.co/${HF_REPO}"
else
  say "⚠️ HF upload exited $UP_RC - see ${RES}/upload_hf.log (continuing with deployment)."
fi

# ---------------------------------------------------------------- deploy GPU inference server
say "🖥️ Deploying inference API inside the GPU instance (127.0.0.1:8000, private)."
$SCP "$WEB_DIR/serve.py" "riftuser@${HOST}:/home/riftuser/plateau_lfm3/serve.py" || fail "scp serve.py failed"
$SCP "$WEB_DIR/lfm3-serve.service" "riftuser@${HOST}:/tmp/lfm3-serve.service" || fail "scp unit failed"
$SSH "cd /home/riftuser/plateau_lfm3 && source .venv/bin/activate && python -m pip install -q fastapi uvicorn" || fail "pip fastapi failed"
$SSH "sudo install -m 644 /tmp/lfm3-serve.service /etc/systemd/system/lfm3-serve.service && sudo systemctl daemon-reload && sudo systemctl enable --now lfm3-serve.service" || fail "start lfm3-serve failed"

OK=0
for i in $(seq 1 60); do
  if $SSH 'curl -fsS -m 5 http://127.0.0.1:8000/health' >/dev/null 2>&1; then OK=1; break; fi
  sleep 5
done
[ "$OK" = 1 ] || fail "GPU inference server did not become healthy"
say "✅ GPU inference API healthy: $($SSH 'curl -fsS -m 5 http://127.0.0.1:8000/health' | head -c 250)"

# ---------------------------------------------------------------- host tunnel + wrapper
install -m 644 "$WEB_DIR/lfm3-tunnel.service" /etc/systemd/system/lfm3-tunnel.service || fail "install tunnel unit"
install -m 644 "$WEB_DIR/lfm3-web.service" /etc/systemd/system/lfm3-web.service || fail "install web unit"
systemctl daemon-reload
systemctl enable --now lfm3-tunnel.service || fail "start tunnel"
systemctl enable --now lfm3-web.service || fail "start web wrapper"
sleep 3
systemctl restart lfm3-web.service
OK=0
for i in $(seq 1 20); do
  if curl -fsS -m 5 http://127.0.0.1:8820/api/health >/dev/null 2>&1; then OK=1; break; fi
  sleep 2
done
[ "$OK" = 1 ] || fail "host wrapper health failed"
say "✅ Host wrapper healthy on 127.0.0.1:8820 via SSH tunnel 127.0.0.1:8830."

# ---------------------------------------------------------------- nginx + TLS
cat > /tmp/lfm3-http.conf <<CONF
server {
    listen 80;
    listen [::]:80;
    server_name ${DOMAIN};
    location ^~ /.well-known/acme-challenge/ {
        root /var/www/acme;
        default_type "text/plain";
        try_files \$uri =404;
    }
    location / { return 301 https://\$host\$request_uri; }
}
CONF
if [ ! -f "/etc/letsencrypt/live/${DOMAIN}/fullchain.pem" ]; then
  cat > /tmp/lfm3-acme.conf <<CONF
server {
    listen 80;
    listen [::]:80;
    server_name ${DOMAIN};
    location ^~ /.well-known/acme-challenge/ { root /var/www/acme; }
    location / { return 503; }
}
CONF
  install -m 644 /tmp/lfm3-acme.conf "/etc/nginx/sites-available/${DOMAIN}"
  ln -sfn "/etc/nginx/sites-available/${DOMAIN}" "/etc/nginx/sites-enabled/${DOMAIN}"
  nginx -t && systemctl reload nginx || fail "nginx acme config failed"
  certbot certonly --webroot -w /var/www/acme -d "${DOMAIN}" --non-interactive --agree-tos --register-unsafely-without-email --keep-until-expiring || fail "certbot failed"
fi
cat > /tmp/lfm3-https.conf <<CONF
server {
    listen 80;
    listen [::]:80;
    server_name ${DOMAIN};
    location ^~ /.well-known/acme-challenge/ {
        root /var/www/acme;
        default_type "text/plain";
        try_files \$uri =404;
    }
    location / { return 301 https://\$host\$request_uri; }
}

server {
    listen 443 ssl;
    listen [::]:443 ssl;
    http2 on;
    server_name ${DOMAIN};

    ssl_certificate     /etc/letsencrypt/live/${DOMAIN}/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/${DOMAIN}/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_prefer_server_ciphers off;
    ssl_session_cache shared:SSL:10m;
    ssl_session_timeout 1d;

    access_log /var/log/nginx/${DOMAIN}.access.log;
    error_log  /var/log/nginx/${DOMAIN}.error.log;

    client_max_body_size 2m;
    add_header Strict-Transport-Security "max-age=31536000" always;
    add_header X-Content-Type-Options nosniff always;
    add_header Referrer-Policy strict-origin-when-cross-origin always;

    location / {
        proxy_pass http://127.0.0.1:8820;
        proxy_http_version 1.1;
        proxy_set_header Host              \$host;
        proxy_set_header X-Real-IP         \$remote_addr;
        proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_set_header X-Forwarded-Host  \$host;
        proxy_connect_timeout 10s;
        proxy_send_timeout    300s;
        proxy_read_timeout    300s;
    }
}
CONF
install -m 644 /tmp/lfm3-https.conf "/etc/nginx/sites-available/${DOMAIN}"
ln -sfn "/etc/nginx/sites-available/${DOMAIN}" "/etc/nginx/sites-enabled/${DOMAIN}"
nginx -t && systemctl reload nginx || fail "nginx https config failed"
say "🔒 TLS vhost installed for ${DOMAIN}."

# ---------------------------------------------------------------- verify end-to-end
sleep 2
PAGE_CODE=$(curl -sS -o /tmp/lfm3_page.html -w '%{http_code}' "https://${DOMAIN}/" || echo 000)
HEALTH=$(curl -sS -m 10 "https://${DOMAIN}/api/health" || true)
CHAT_JSON=$(curl -sS -m 120 -X POST "https://${DOMAIN}/api/chat" -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Reply with one short friendly sentence confirming you are online."}],"max_tokens":32,"temperature":0.2}' || true)
echo "VERIFY page=${PAGE_CODE} health=${HEALTH} chat=${CHAT_JSON}"
REPLY=$(printf '%s' "$CHAT_JSON" | python3 -c "import sys,json; d=json.load(sys.stdin); print((d.get('reply') or d.get('error') or '')[:300])" 2>/dev/null || true)
say "🚀 DEPLOYED: https://${DOMAIN}
- Chat UI + API wrapper on this host (nginx -> 127.0.0.1:8820 -> SSH tunnel 8830 -> GPU instance 8000)
- Model: LFM3-1.7B + Plateau RNN + LoRA, 4096 ctx
- HF: https://huggingface.co/${HF_REPO}
- Health: ${HEALTH}
- Test reply: ${REPLY}
- GPU instance stays running for serving at \$0.25/h (V100 SXM2 16GB)."
date -u +%FT%TZ > /root/plateau-lfm3-autopilot.done
