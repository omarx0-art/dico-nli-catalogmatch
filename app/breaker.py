"""Circuit breaker guarding the primary model."""

from __future__ import annotations

import time
from enum import Enum


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(self, fail_threshold: int, cooldown_s: float) -> None:
        self.fail_threshold = max(1, fail_threshold)
        self.cooldown_s = float(cooldown_s)
        self.state = BreakerState.CLOSED
        self.failures = 0
        self.opened_at = 0.0
        self.trips = 0

    def allow(self) -> bool:
        if self.state is BreakerState.OPEN:
            if time.time() - self.opened_at >= self.cooldown_s:
                self.state = BreakerState.HALF_OPEN
                return True
            return False
        return True

    def success(self) -> None:
        self.state = BreakerState.CLOSED
        self.failures = 0

    def failure(self) -> None:
        self.failures += 1
        if self.state is BreakerState.HALF_OPEN or self.failures >= self.fail_threshold:
            self.state = BreakerState.OPEN
            self.opened_at = time.time()
            self.trips += 1

    def snapshot(self) -> str:
        return self.state.value
