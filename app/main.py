"""FastAPI application: the DiCo-NLI relation API + demo dashboard."""

from __future__ import annotations

import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import APP_DIR, settings
from .ratelimit import RateLimiter
from .schemas import (
    AdminModeRequest,
    AdminStatusResponse,
    BatchRequest,
    BatchResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from .service import PredictionService

MAX_BODY_BYTES = 256 * 1024
STATIC_DIR = APP_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = PredictionService(settings)
    await service.start()
    app.state.service = service
    app.state.limiter = RateLimiter()
    if settings.admin_token == "change-me-admin":
        print("[warn] ADMIN_TOKEN is using the insecure default value", flush=True)
    yield
    await service.stop()


app = FastAPI(
    title=settings.title,
    version=settings.version,
    description=(
        "Directional phrase-relation API (DiCo-NLI): EQUIVALENCE, FORWARD_ENTAILMENT, "
        "BACKWARD_ENTAILMENT, NEGATIVE_OTHER. Includes cache, batching, circuit breaker, "
        "fallback and an admin failure switch."
    ),
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def context_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    started = time.perf_counter()

    declared = request.headers.get("content-length")
    if declared and int(declared) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=413,
            content={"detail": "request body too large", "request_id": request_id},
        )

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def _service(request: Request) -> PredictionService:
    return request.app.state.service


def _api_key(request: Request) -> str:
    key = request.headers.get("x-api-key")
    if not key:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
    return (key or "").strip()


def _authorize(request: Request) -> str:
    key = _api_key(request)
    if not settings.require_api_key:
        return key or "anonymous"

    is_demo = key == settings.public_demo_key
    is_known = any(secrets.compare_digest(key, candidate) for candidate in settings.api_keys)
    if not key or not (is_demo or is_known):
        raise HTTPException(status_code=401, detail="missing or invalid API key (use header X-API-Key)")

    limiter: RateLimiter = request.app.state.limiter
    capacity = settings.demo_burst if is_demo else settings.api_burst
    rate = settings.demo_rate_per_s if is_demo else settings.api_rate_per_s
    allowed, retry_after = limiter.check(key, capacity=capacity, refill_per_s=rate)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": f"{retry_after:.2f}"},
        )
    return key


def _require_admin(request: Request) -> None:
    token = request.headers.get("x-admin-token", "")
    if not token or not secrets.compare_digest(token, settings.admin_token):
        raise HTTPException(status_code=403, detail="invalid admin token")


def _clean(payload: dict) -> dict:
    return {key: value for key, value in payload.items() if not key.startswith("_")}


def _bypass_cache(request: Request) -> bool:
    return request.headers.get("x-bypass-cache", "").strip().lower() in {"1", "true", "yes"}


def _respond(payload: dict) -> JSONResponse:
    status = int(payload.get("_status", 200))
    headers = {"X-Model": str(payload.get("model", "unknown"))}
    if payload.get("cached"):
        headers["X-Cache"] = "HIT"
    if status == 503:
        headers["Retry-After"] = "1"
    return JSONResponse(status_code=status, content=_clean(payload), headers=headers)


def _validate_pair(text1: str, text2: str) -> tuple[str, str]:
    text1 = " ".join(str(text1).split())
    text2 = " ".join(str(text2).split())
    if not text1 or not text2:
        raise HTTPException(status_code=422, detail="text1 and text2 must be non-empty")
    if len(text1) > settings.max_text_chars or len(text2) > settings.max_text_chars:
        raise HTTPException(status_code=422, detail="text is too long")
    return text1, text2


# --------------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dashboard", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "dashboard.html")


# ------------------------------------------------------------------ predict
@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(request: Request, body: PredictRequest) -> JSONResponse:
    key = _authorize(request)
    text1, text2 = _validate_pair(body.text1, body.text2)
    payload = await _service(request).predict(
        text1,
        text2,
        api_key=key,
        include_reverse=body.include_reverse,
        request_id=request.state.request_id,
        bypass_cache=_bypass_cache(request),
    )
    return _respond(payload)


@app.post("/predict/batch", response_model=BatchResponse, tags=["inference"])
async def predict_batch(request: Request, body: BatchRequest) -> JSONResponse:
    key = _authorize(request)
    pairs = [_validate_pair(pair.text1, pair.text2) for pair in body.pairs]
    payload = await _service(request).predict_batch(
        pairs,
        api_key=key,
        include_reverse=body.include_reverse,
        request_id=request.state.request_id,
        bypass_cache=_bypass_cache(request),
    )
    cleaned = {
        "request_id": payload["request_id"],
        "count": payload["count"],
        "latency_ms": payload["latency_ms"],
        "results": [_clean(item) for item in payload["results"]],
    }
    return JSONResponse(content=cleaned)


# ------------------------------------------------------------------- health
@app.get("/healthz", response_model=HealthResponse, tags=["ops"])
async def healthz(request: Request) -> HealthResponse:
    service = _service(request)
    status = service.status()
    return HealthResponse(
        status="ok" if status["model_loaded"] else "degraded",
        version=settings.version,
        uptime_s=status["uptime_s"],
        model_loaded=status["model_loaded"],
        model_id=status["model_id"],
        mode=status["mode"],
        breaker=status["breaker"],
        queue_depth=status["queue_depth"],
    )


@app.get("/warmup", include_in_schema=False)
async def warmup(request: Request) -> dict:
    service = _service(request)
    await service.predict("a red car", "a car", api_key="warmup", record=False)
    return {"status": "warm"}


@app.get("/stats", tags=["ops"])
async def stats(request: Request) -> dict:
    service = _service(request)
    snapshot = service.stats.snapshot()
    snapshot["runtime"] = service.status()
    snapshot["recent"] = service.store.recent(limit=15)
    snapshot["db"] = service.store.counts()
    return snapshot


@app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
async def metrics(request: Request) -> str:
    service = _service(request)
    status = service.status()
    extra = [
        ("dico_queue_depth", {}, status["queue_depth"]),
        ("dico_mode", {"mode": status["mode"]}, 1),
        ("dico_breaker_state", {"state": status["breaker"]}, 1),
        ("dico_cache_entries", {}, status["cache_entries"]),
        ("dico_batches_total", {}, status["batch"]["batches"]),
        ("dico_batch_items_total", {}, status["batch"]["items"]),
    ]
    return service.stats.prometheus(extra)


# -------------------------------------------------------------------- admin
@app.get("/admin/status", response_model=AdminStatusResponse, tags=["admin"])
async def admin_status(request: Request) -> AdminStatusResponse:
    _require_admin(request)
    service = _service(request)
    status = service.status()
    return AdminStatusResponse(stats=service.stats.snapshot(), **status)


@app.post("/admin/mode", tags=["admin"])
async def admin_mode(request: Request, body: AdminModeRequest) -> dict:
    _require_admin(request)
    service = _service(request)
    service.set_mode(body.mode, body.slow_ms)
    note = {
        "on": "primary model enabled",
        "off": "primary model disabled: all traffic served by the fallback",
        "slow": f"primary model delayed by {body.slow_ms} ms to exercise timeouts",
    }[body.mode]
    return {"ok": True, "mode": body.mode, "note": note, "status": service.status()}


@app.post("/admin/reset", tags=["admin"])
async def admin_reset(request: Request) -> dict:
    _require_admin(request)
    service = _service(request)
    service.cache.clear()
    service.set_mode("on", 0)
    service.stats = type(service.stats)()
    return {"ok": True, "status": service.status()}
