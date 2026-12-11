# Free demo deployment: Hugging Face Spaces (Docker, CPU basic).
# No credit card, public HTTPS URL, 2 vCPU / 16 GB RAM, sleeps after 48 h idle.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    TOKENIZERS_PARALLELISM=false \
    HOME=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image (and the free build) small.
RUN pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY model ./model
COPY fallback ./fallback

RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=6s --start-period=45s --retries=3 \
    CMD curl -fsS http://localhost:7860/healthz || exit 1

# One worker keeps the in-process metrics/cache coherent. Torch itself uses
# TORCH_THREADS=2, and the dynamic batcher saturates both vCPUs.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--timeout-keep-alive", "65"]
