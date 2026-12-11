"""In-process token-bucket rate limiting per API key."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Bucket:
    capacity: float
    refill_per_s: float
    tokens: float = field(default=0.0)
    updated_at: float = field(default_factory=time.time)

    def take(self, amount: float = 1.0) -> tuple[bool, float]:
        now = time.time()
        elapsed = now - self.updated_at
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_s)
        self.updated_at = now
        if self.tokens >= amount:
            self.tokens -= amount
            return True, 0.0
        missing = amount - self.tokens
        retry_after = missing / self.refill_per_s if self.refill_per_s > 0 else 1.0
        return False, max(0.05, retry_after)


class RateLimiter:
    def __init__(self) -> None:
        self._buckets: dict[str, Bucket] = {}

    def check(self, key: str, capacity: int, refill_per_s: float) -> tuple[bool, float]:
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = Bucket(capacity=float(capacity), refill_per_s=refill_per_s, tokens=float(capacity))
            self._buckets[key] = bucket
        return bucket.take()

    def reset(self) -> None:
        self._buckets.clear()
