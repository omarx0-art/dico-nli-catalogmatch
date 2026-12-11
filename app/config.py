"""Runtime configuration (environment driven, safe defaults for the free demo)."""

from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw is None else int(raw)


def _default_model_path() -> str:
    explicit = os.getenv("MODEL_ID")
    if explicit:
        return explicit
    local = ROOT_DIR / "model"
    if (local / "config.json").is_file():
        return str(local)
    # Last resort: an untrained backbone so the demo still boots.
    return "distilbert-base-uncased"


class Settings:
    # --- model -----------------------------------------------------------
    model_id: str = _default_model_path()
    enable_primary: bool = _env_bool("ENABLE_PRIMARY", True)
    max_length: int = _env_int("MAX_LENGTH", 64)
    model_timeout_ms: int = _env_int("MODEL_TIMEOUT_MS", 2000)
    torch_threads: int = _env_int("TORCH_THREADS", 2)

    # --- fallback --------------------------------------------------------
    fallback_path: str = os.getenv("FALLBACK_PATH", str(ROOT_DIR / "fallback" / "fallback.joblib"))
    # Primary-path ensemble: 0.5 blends the transformer with the shadow model,
    # which is both a cheap accuracy win and a permanent warm standby.
    # Set to 1.0 to serve the transformer alone.
    ensemble_primary_weight: float = float(os.getenv("ENSEMBLE_PRIMARY_WEIGHT", "0.5"))

    # --- dynamic batching / queue ---------------------------------------
    max_batch: int = _env_int("MAX_BATCH", 16)
    max_batch_wait_ms: int = _env_int("MAX_BATCH_WAIT_MS", 12)
    max_queue: int = _env_int("MAX_QUEUE", 512)
    # Above this queue occupancy the service sheds straight to the fallback
    # instead of letting latency grow (graceful degradation).
    shed_queue_ratio: float = float(os.getenv("SHED_QUEUE_RATIO", "0.6"))

    # --- circuit breaker -------------------------------------------------
    breaker_fail_threshold: int = _env_int("BREAKER_FAIL_THRESHOLD", 3)
    breaker_cooldown_s: int = _env_int("BREAKER_COOLDOWN_S", 15)

    # --- cache -----------------------------------------------------------
    cache_size: int = _env_int("CACHE_SIZE", 20000)
    cache_ttl_s: int = _env_int("CACHE_TTL_S", 86400)

    # --- auth / limits ---------------------------------------------------
    require_api_key: bool = _env_bool("REQUIRE_API_KEY", True)
    api_keys: tuple[str, ...] = tuple(
        k.strip() for k in os.getenv("API_KEYS", "demo-key").split(",") if k.strip()
    )
    public_demo_key: str = os.getenv("PUBLIC_DEMO_KEY", "demo")
    demo_rate_per_s: float = float(os.getenv("DEMO_RATE_PER_S", "5"))
    demo_burst: int = _env_int("DEMO_BURST", 20)
    api_rate_per_s: float = float(os.getenv("API_RATE_PER_S", "50"))
    api_burst: int = _env_int("API_BURST", 100)
    admin_token: str = os.getenv("ADMIN_TOKEN", "change-me-admin")
    max_text_chars: int = _env_int("MAX_TEXT_CHARS", 512)

    # --- storage ---------------------------------------------------------
    db_path: str = os.getenv("DB_PATH", str(ROOT_DIR / "data" / "usage.db"))
    log_requests: bool = _env_bool("LOG_REQUESTS", True)

    # --- misc ------------------------------------------------------------
    version: str = os.getenv("APP_VERSION", "1.0.0")
    title: str = os.getenv("APP_TITLE", "DiCo-NLI Relation API")
    cors_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()
    )


settings = Settings()
