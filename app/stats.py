"""In-memory metrics: counters, latency quantiles, per-minute series."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Iterable


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[index]


class Stats:
    def __init__(self, window: int = 20000, minutes: int = 60) -> None:
        self.started_at = time.time()
        self.latencies: deque[float] = deque(maxlen=window)
        self.counters: dict[str, int] = defaultdict(int)
        self.by_label: dict[str, int] = defaultdict(int)
        self.by_key: dict[str, int] = defaultdict(int)
        self.minutes = minutes
        self.series: dict[int, dict[str, float]] = {}

    def record(
        self,
        *,
        latency_ms: float,
        status: int,
        source: str,
        label: str | None,
        cached: bool,
        degraded: bool,
        api_key: str,
        queue_wait_ms: float = 0.0,
    ) -> None:
        self.counters["requests"] += 1
        self.counters[f"status_{status}"] += 1
        self.counters[f"source_{source}"] += 1
        if cached:
            self.counters["cache_hits"] += 1
        if degraded:
            self.counters["degraded"] += 1
        if status >= 500:
            self.counters["errors"] += 1
        if label:
            self.by_label[label] += 1
        self.by_key[api_key] += 1
        self.latencies.append(latency_ms)
        self.counters["queue_wait_ms_total"] = int(
            self.counters.get("queue_wait_ms_total", 0) + queue_wait_ms
        )

        bucket = int(time.time() // 60) * 60
        entry = self.series.setdefault(
            bucket,
            {"requests": 0.0, "errors": 0.0, "fallback": 0.0, "latency_sum": 0.0, "latency_max": 0.0},
        )
        entry["requests"] += 1
        entry["latency_sum"] += latency_ms
        entry["latency_max"] = max(entry["latency_max"], latency_ms)
        if status >= 500:
            entry["errors"] += 1
        if source == "fallback":
            entry["fallback"] += 1

        cutoff = bucket - self.minutes * 60
        for key in [k for k in self.series if k < cutoff]:
            self.series.pop(key, None)

    def snapshot(self) -> dict:
        values = sorted(self.latencies)
        now = time.time()
        series = []
        for bucket in sorted(self.series):
            entry = self.series[bucket]
            requests = entry["requests"]
            series.append(
                {
                    "t": bucket,
                    "requests": int(requests),
                    "errors": int(entry["errors"]),
                    "fallback": int(entry["fallback"]),
                    "avg_latency_ms": round(entry["latency_sum"] / requests, 2) if requests else 0.0,
                    "max_latency_ms": round(entry["latency_max"], 2),
                }
            )
        requests = self.counters.get("requests", 0)
        return {
            "uptime_s": round(now - self.started_at, 1),
            "requests": requests,
            "errors": self.counters.get("errors", 0),
            "error_rate": round(self.counters.get("errors", 0) / requests, 4) if requests else 0.0,
            "cache_hits": self.counters.get("cache_hits", 0),
            "cache_hit_rate": round(self.counters.get("cache_hits", 0) / requests, 4) if requests else 0.0,
            "degraded": self.counters.get("degraded", 0),
            "by_source": {
                "primary": self.counters.get("source_primary", 0),
                "fallback": self.counters.get("source_fallback", 0),
                "cache": self.counters.get("source_cache", 0),
            },
            "by_label": dict(self.by_label),
            "by_api_key": dict(self.by_key),
            "latency_ms": {
                "p50": round(_quantile(values, 0.50), 2),
                "p90": round(_quantile(values, 0.90), 2),
                "p95": round(_quantile(values, 0.95), 2),
                "p99": round(_quantile(values, 0.99), 2),
                "max": round(values[-1], 2) if values else 0.0,
                "count": len(values),
            },
            "series": series,
        }

    def prometheus(self, extra: Iterable[tuple[str, dict[str, str], float]]) -> str:
        lines: list[str] = []
        snap = self.snapshot()
        lines.append("# HELP dico_requests_total Total prediction requests.")
        lines.append("# TYPE dico_requests_total counter")
        lines.append(f"dico_requests_total {snap['requests']}")
        lines.append("# TYPE dico_errors_total counter")
        lines.append(f"dico_errors_total {snap['errors']}")
        lines.append("# TYPE dico_cache_hits_total counter")
        lines.append(f"dico_cache_hits_total {snap['cache_hits']}")
        lines.append("# TYPE dico_degraded_total counter")
        lines.append(f"dico_degraded_total {snap['degraded']}")
        for source, value in snap["by_source"].items():
            lines.append(f'dico_requests_by_source_total{{source="{source}"}} {value}')
        for quantile, value in snap["latency_ms"].items():
            if quantile == "count":
                continue
            lines.append(f'dico_request_latency_ms{{quantile="{quantile}"}} {value}')
        for name, labels, value in extra:
            label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
            lines.append(f"{name}{{{label_str}}} {value}" if label_str else f"{name} {value}")
        return "\n".join(lines) + "\n"
