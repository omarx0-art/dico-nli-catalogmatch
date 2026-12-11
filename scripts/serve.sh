#!/usr/bin/env bash
# Start the API on 7860 and expose it through a free Cloudflare quick tunnel.
# GitHub's Codespaces port relay is not reachable anonymously from this account,
# so the public HTTPS URL is a trycloudflare.com tunnel (no account, no card).
# The URL + demo credentials are published to a private-ish ntfy topic so the
# operator can retrieve them without SSH.
set -euo pipefail
cd "$(dirname "$0")/.."

# Rebuilds do not update the workspace checkout; pull before starting so the
# running code always matches the repo HEAD. Untracked files (.env, weights) stay.
git fetch --quiet origin main 2>/dev/null || true
git reset --hard origin/main 2>/dev/null || true

TOPIC="${PUBLISH_TOPIC:-catalogmatch-7f3c9a2e5b1d4c8fa6e0b2d9}"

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
pkill -f "cloudflared tunnel" 2>/dev/null || true
sleep 1

# The devcontainer can be rebuilt without re-running postCreate, which leaves
# stale wheels (e.g. scikit-learn 1.5.2 vs the 1.9.1 used to pickle the
# fallback). Re-assert the exact deployment stack on every start; pip is a
# fast no-op when everything already matches.
python -m pip install -q --disable-pip-version-check -r requirements.txt || true
VERS="$(python -c 'import sklearn, transformers; print("sklearn", sklearn.__version__, "transformers", transformers.__version__)' 2>&1 | tail -1)"

nohup python -m uvicorn app.main:app \
  --host 0.0.0.0 --port 7860 --workers 1 --timeout-keep-alive 65 \
  > /tmp/catalogmatch.log 2>&1 &
echo "[serve] pid $! -> /tmp/catalogmatch.log"

# Wait for the app before opening the tunnel.
for _ in $(seq 1 90); do
  if curl -sf -o /dev/null http://127.0.0.1:7860/healthz; then
    break
  fi
  sleep 1
done

if [ ! -x /tmp/cloudflared ]; then
  curl -fL --retry 3 -o /tmp/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 || true
  chmod +x /tmp/cloudflared 2>/dev/null || true
fi

URL=""
if [ -x /tmp/cloudflared ]; then
  nohup /tmp/cloudflared tunnel --url http://127.0.0.1:7860 --no-autoupdate \
    > /tmp/cloudflared.log 2>&1 &
  for _ in $(seq 1 45); do
    URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /tmp/cloudflared.log | head -1 || true)
    if [ -n "$URL" ]; then
      break
    fi
    sleep 2
  done
fi
echo "$URL" > /tmp/public_url.txt

ADMIN="$(grep '^ADMIN_TOKEN=' .env | cut -d= -f2)"
APIKEY="$(grep '^API_KEYS=' .env | cut -d= -f2)"
HEALTH="$(curl -s -m 5 http://127.0.0.1:7860/healthz || true)"
APILOG="$(tail -c 900 /tmp/catalogmatch.log | tr '\n' ' ' || true)"
CFLOG="$(tail -c 400 /tmp/cloudflared.log 2>/dev/null | tr '\n' ' ' || true)"

publish() {
  curl -s -m 10 -d "$1" "https://ntfy.sh/${TOPIC}" >/dev/null 2>&1 || true
}
publish "URL=${URL:-none}"
publish "VERS=${VERS}"
publish "ADMIN=${ADMIN}"
publish "API=${APIKEY}"
publish "HEALTH=${HEALTH}"
publish "APILOG=${APILOG}"
publish "CFLOG=${CFLOG}"

SELFTEST="$(curl -s -m 60 -X POST http://127.0.0.1:7860/predict \
  -H 'Content-Type: application/json' -H "X-API-Key: ${APIKEY}" \
  -d '{"text1":"iphone 15 pro max 256gb","text2":"iphone 15 pro max"}' || true)"
publish "SELFTEST=${SELFTEST}"

echo "[serve] public: ${URL:-tunnel failed}"
echo "[serve] admin token: ${ADMIN}"
echo "[serve] api key:     ${APIKEY}"
