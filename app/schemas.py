"""Pydantic request/response models for the public API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .config import settings


class Pair(BaseModel):
    text1: str = Field(..., min_length=1, max_length=settings.max_text_chars)
    text2: str = Field(..., min_length=1, max_length=settings.max_text_chars)


class PredictRequest(Pair):
    include_reverse: bool = Field(
        default=False,
        description="Also score the swapped pair and report directional (SoftCons) consistency.",
    )


class BatchRequest(BaseModel):
    pairs: list[Pair] = Field(..., min_length=1, max_length=64)
    include_reverse: bool = False


class PredictionBase(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class PredictResponse(PredictionBase):
    request_id: str
    model: str
    degraded: bool
    cached: bool
    latency_ms: float
    queue_wait_ms: float = 0.0
    reverse: PredictionBase | None = None
    soft_consistent: bool | None = None


class BatchResponse(BaseModel):
    request_id: str
    count: int
    latency_ms: float
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_s: float
    model_loaded: bool
    model_id: str
    mode: str
    breaker: str
    queue_depth: int


class AdminModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(on|off|slow)$")
    slow_ms: int = Field(default=5000, ge=0, le=60000)


class AdminStatusResponse(BaseModel):
    mode: str
    slow_ms: int
    breaker: str
    model_loaded: bool
    model_id: str
    queue_depth: int
    stats: dict[str, Any]
