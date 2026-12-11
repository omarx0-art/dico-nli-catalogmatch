#!/usr/bin/env bash
# Start the API on the Codespace-forwarded port 7860. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."

# First run: generate local secrets. .env is gitignored and never leaves the VM.
if [ ! -f .env ]; then
  python - <<'PY'
import secrets
from pathlib import Path
Path(".env").write_text(
    "ADMIN_TOKEN=" + secrets.token_urlsafe(24) + "\n"
    "API_KEYS=" + secrets.token_urlsafe(18) + "\n",
    encoding="utf-8",
)
PY
  chmod 600 .env
fi

# Self-healing: the release asset may not have been published when the
# devcontainer was created, or the disk was reset.
if [ ! -f model/model.safetensors ]; then
  bash scripts/download_model.sh
fi

set -a
# shellcheck disable=SC1091
. ./.env
set +a

export ENABLE_PRIMARY="${ENABLE_PRIMARY:-1}"
export TORCH_THREADS="${TORCH_THREADS:-2}"
export PUBLIC_DEMO_KEY="${PUBLIC_DEMO_KEY:-demo}"
export API_RATE_PER_S="${API_RATE_PER_S:-300}"
export API_BURST="${API_BURST:-600}"
export ENSEMBLE_PRIMARY_WEIGHT="${ENSEMBLE_PRIMARY_WEIGHT:-0.5}"

pkill -f "uvicorn app.main:app" 2>/dev/null || true
sleep 1
nohup python -m uvicorn app.main:app \
  --host 0.0.0.0 --port 7860 --workers 1 --timeout-keep-alive 65 \
  > /tmp/catalogmatch.log 2>&1 &
echo "[serve] pid $! -> /tmp/catalogmatch.log"
echo "[serve] admin token: $(grep '^ADMIN_TOKEN=' .env | cut -d= -f2)"
echo "[serve] api key:     $(grep '^API_KEYS=' .env | cut -d= -f2)"
