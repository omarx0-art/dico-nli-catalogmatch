"""Prediction service: cache -> circuit breaker -> batched model -> fallback."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass

from .batcher import DynamicBatcher, OverloadedError
from .breaker import CircuitBreaker
from .cache import TTLCache
from .config import Settings
from .fallback import FallbackModel
from .labels import LABELS, reverse_label, soft_consistent
from .primary import PrimaryModel
from .stats import Stats
from .storage import UsageStore


@dataclass
class RuntimeMode:
    mode: str = "on"  # on | off | slow
    slow_ms: int = 5000


class PredictionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.primary: PrimaryModel | None = None
        self.primary_error: str | None = None
        self.fallback = FallbackModel(settings.fallback_path)
        self.breaker = CircuitBreaker(settings.breaker_fail_threshold, settings.breaker_cooldown_s)
        self.cache = TTLCache(settings.cache_size, settings.cache_ttl_s)
        self.mode = RuntimeMode()
        self.stats = Stats()
        self.store = UsageStore(settings.db_path, enabled=settings.log_requests)
        self.batcher: DynamicBatcher | None = None
        self.started_at = time.time()

    async def start(self) -> None:
        if not self.settings.enable_primary:
            self.primary = None
            self.primary_error = "primary model disabled by ENABLE_PRIMARY=0"
            print("[startup] primary model disabled by configuration", flush=True)
        else:
            try:
                self.primary = await asyncio.to_thread(
                    PrimaryModel,
                    self.settings.model_id,
                    self.settings.max_length,
                    self.settings.torch_threads,
                )
                print(f"[startup] primary model loaded: {self.settings.model_id}", flush=True)
            except Exception as exc:
                self.primary = None
                self.primary_error = str(exc)
                print(f"[startup] primary model unavailable, serving fallback only: {exc}", flush=True)

        self.batcher = DynamicBatcher(
            self._infer_primary,
            self.settings.max_batch,
            self.settings.max_batch_wait_ms,
            self.settings.max_queue,
        )
        await self.batcher.start()
        await self.store.start()
        print(f"[startup] fallback={self.fallback.kind} port_ready", flush=True)

    async def stop(self) -> None:
        if self.batcher:
            await self.batcher.stop()
        await self.store.stop()

    # ------------------------------------------------------------------ mode
    def set_mode(self, mode: str, slow_ms: int = 5000) -> None:
        self.mode.mode = mode
        self.mode.slow_ms = slow_ms
        self.breaker.success()

    # --------------------------------------------------------------- primary
    def _infer_primary(self, pairs: list[tuple[str, str]]) -> list[dict]:
        if self.primary is None:
            raise RuntimeError(self.primary_error or "primary model is not loaded")
        if self.mode.mode == "slow":
            time.sleep(self.mode.slow_ms / 1000.0)
        return self.primary.predict_batch(pairs)

    @property
    def primary_available(self) -> bool:
        return self.primary is not None and self.mode.mode != "off"

    def _blend(self, primary: dict, shadow: dict) -> dict:
        weight = self.settings.ensemble_primary_weight
        if weight >= 1.0:
            return primary
        if weight <= 0.0:
            return shadow
        probabilities = {
            label: weight * float(primary["probabilities"].get(label, 0.0))
            + (1.0 - weight) * float(shadow["probabilities"].get(label, 0.0))
            for label in LABELS
        }
        label = max(probabilities, key=probabilities.__getitem__)
        blended = dict(primary)
        blended.update(
            {"label": label, "confidence": probabilities[label], "probabilities": probabilities}
        )
        return blended

    # ------------------------------------------------------------- core path
    async def _predict_core(self, text1: str, text2: str, bypass_cache: bool = False) -> tuple[dict, str, float]:
        """Returns (prediction, source, queue_wait_ms)."""
        key = self.cache.make_key(text1, text2)
        if not bypass_cache:
            entry = self.cache.get(key)
            if entry is not None and (entry.source == "primary" or not self.primary_available):
                value = dict(entry.value)
                value["_degraded"] = entry.source == "fallback"
                return value, "cache", 0.0

        use_primary = (
            self.primary_available
            and self.breaker.allow()
            and self.batcher is not None
            and (self.batcher.depth / max(1, self.settings.max_queue)) < self.settings.shed_queue_ratio
        )
        if use_primary:
            started = time.perf_counter()
            try:
                assert self.batcher is not None
                result = await asyncio.wait_for(
                    self.batcher.submit((text1, text2)),
                    timeout=self.settings.model_timeout_ms / 1000.0,
                )
                self.breaker.success()
                wait_ms = max(0.0, (time.perf_counter() - started) * 1000.0 - result.get("inference_ms", 0.0))
                if self.settings.ensemble_primary_weight < 1.0:
                    try:
                        shadow = self.fallback.predict_batch([(text1, text2)])[0]
                        result = self._blend(result, shadow)
                    except Exception as exc:
                        print(f"[predict] blend failed ({type(exc).__name__}: {exc}); using primary only", flush=True)
                if not bypass_cache:
                    self.cache.set(key, result, source="primary")
                return result, "primary", wait_ms
            except OverloadedError:
                raise
            except Exception as exc:
                self.breaker.failure()
                print(f"[predict] primary failed ({type(exc).__name__}: {exc}); using fallback", flush=True)

        result = self.fallback.predict_batch([(text1, text2)])[0]
        if not bypass_cache:
            self.cache.set(key, result, source="fallback")
        return result, "fallback", 0.0

    # ------------------------------------------------------------- public API
    async def predict(
        self,
        text1: str,
        text2: str,
        *,
        api_key: str,
        include_reverse: bool = False,
        request_id: str | None = None,
        record: bool = True,
        bypass_cache: bool = False,
    ) -> dict:
        request_id = request_id or uuid.uuid4().hex
        started = time.perf_counter()

        try:
            result, source, queue_wait_ms = await self._predict_core(text1, text2, bypass_cache)
            status = 200
            error: str | None = None
        except OverloadedError:
            result = self.fallback.predict_batch([(text1, text2)])[0]
            source, queue_wait_ms, status = "fallback", 0.0, 503
            error = "overloaded"
        except Exception as exc:  # pragma: no cover - last-resort safety net
            result = self.fallback.predict_batch([(text1, text2)])[0]
            source, queue_wait_ms, status = "fallback", 0.0, 500
            error = str(exc)

        latency_ms = (time.perf_counter() - started) * 1000.0
        probabilities = {label: float(result["probabilities"].get(label, 0.0)) for label in LABELS}
        payload = {
            "request_id": request_id,
            "label": result["label"],
            "confidence": float(result["confidence"]),
            "probabilities": probabilities,
            "model": "primary" if source == "primary" else ("cache" if source == "cache" else "fallback"),
            "degraded": source == "fallback" or bool(result.get("_degraded")),
            "cached": source == "cache",
            "latency_ms": round(latency_ms, 2),
            "queue_wait_ms": round(queue_wait_ms, 2),
            "reverse": None,
            "soft_consistent": None,
            "_status": status,
            "_error": error,
        }

        if include_reverse:
            reverse_result, reverse_source, _ = await self._predict_core(text2, text1, bypass_cache)
            payload["reverse"] = {
                "label": reverse_result["label"],
                "confidence": float(reverse_result["confidence"]),
                "probabilities": {
                    label: float(reverse_result["probabilities"].get(label, 0.0)) for label in LABELS
                },
            }
            payload["soft_consistent"] = soft_consistent(result["label"], reverse_result["label"])
            if reverse_source != "primary" and payload["model"] == "primary":
                # One direction served by the fallback: report the weakest source.
                payload["model"] = "mixed"

        if record:
            self.stats.record(
                latency_ms=latency_ms,
                status=status,
                source="primary" if source == "primary" else ("cache" if source == "cache" else "fallback"),
                label=result["label"],
                cached=source == "cache",
                degraded=payload["degraded"],
                api_key=api_key,
                queue_wait_ms=queue_wait_ms,
            )
            await self.store.log(
                request_id=request_id,
                api_key=api_key,
                text1=text1,
                text2=text2,
                label=result["label"],
                source=source,
                confidence=float(result["confidence"]),
                latency_ms=latency_ms,
                status=status,
                cached=source == "cache",
                degraded=payload["degraded"],
            )
        return payload

    async def predict_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        api_key: str,
        include_reverse: bool = False,
        request_id: str | None = None,
        bypass_cache: bool = False,
    ) -> dict:
        request_id = request_id or uuid.uuid4().hex
        started = time.perf_counter()
        results = []
        for index, (text1, text2) in enumerate(pairs):
            results.append(
                await self.predict(
                    text1,
                    text2,
                    api_key=api_key,
                    include_reverse=include_reverse,
                    request_id=f"{request_id}-{index}",
                    record=False,
                    bypass_cache=bypass_cache,
                )
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        for item in results:
            self.stats.record(
                latency_ms=item["latency_ms"],
                status=item["_status"],
                source=item["model"] if item["model"] in {"primary", "fallback", "cache"} else "fallback",
                label=item["label"],
                cached=item["cached"],
                degraded=item["degraded"],
                api_key=api_key,
                queue_wait_ms=item["queue_wait_ms"],
            )
        return {
            "request_id": request_id,
            "count": len(results),
            "latency_ms": round(latency_ms, 2),
            "results": results,
        }

    def status(self) -> dict:
        return {
            "mode": self.mode.mode,
            "slow_ms": self.mode.slow_ms,
            "breaker": self.breaker.snapshot(),
            "model_loaded": self.primary is not None,
            "model_id": self.settings.model_id,
            "primary_error": self.primary_error,
            "queue_depth": self.batcher.depth if self.batcher else 0,
            "batch": {
                "batches": self.batcher.batches if self.batcher else 0,
                "items": self.batcher.items if self.batcher else 0,
                "max_observed": self.batcher.max_observed_batch if self.batcher else 0,
                "max_batch": self.settings.max_batch,
                "max_wait_ms": self.settings.max_batch_wait_ms,
            },
            "fallback": self.fallback.kind,
            "cache_entries": len(self.cache),
            "uptime_s": round(time.time() - self.started_at, 1),
        }
