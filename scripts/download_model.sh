#!/usr/bin/env bash
# Download the fine-tuned checkpoint published as a public GitHub Release asset.
# No token, no HF account, no card. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p model
if [ -f model/model.safetensors ]; then
  echo "[model] already present ($(du -h model/model.safetensors | cut -f1))"
  exit 0
fi
URL="${MODEL_URL:-https://github.com/omarx0-art/dico-nli-catalogmatch/releases/download/v1-model/model.safetensors}"
echo "[model] downloading $URL"
for attempt in 1 2 3 4 5; do
  if curl -fL --retry 3 --retry-delay 5 -o model/model.safetensors.part "$URL"; then
    mv model/model.safetensors.part model/model.safetensors
    echo "[model] ready ($(du -h model/model.safetensors | cut -f1))"
    exit 0
  fi
  echo "[model] attempt $attempt failed, retrying in 10s" >&2
  sleep 10
done
echo "[model] FATAL: could not download the checkpoint" >&2
exit 1
