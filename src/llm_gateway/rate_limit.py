"""An in-memory token bucket, one per team.

The clock is injectable so tests can advance time without sleeping.
State lives in this process only: run one gateway process, or put a
shared store behind the same small interface (see README limitations).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable


class TokenBucket:
    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (math.isfinite(capacity) and math.isfinite(refill_per_second)):
            raise ValueError("capacity and refill_per_second must be finite")
        if capacity <= 0 or refill_per_second <= 0:
            raise ValueError("capacity and refill_per_second must be positive")
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self._clock = clock
        self._tokens = capacity
        self._updated_at = clock()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._updated_at)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_second)
        self._updated_at = now

    def try_acquire(self, cost: float = 1.0) -> tuple[bool, float]:
        """Take ``cost`` tokens if available.

        Returns ``(allowed, retry_after_seconds)``; the wait is 0.0 when
        the request is allowed.
        """
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("cost must be positive and finite")
        with self._lock:
            self._refill()
            if self._tokens >= cost:
                self._tokens -= cost
                return True, 0.0
            missing = cost - self._tokens
            return False, missing / self.refill_per_second

    @property
    def available(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens


class RateLimiter:
    def __init__(self, buckets: dict[str, TokenBucket]) -> None:
        self._buckets = buckets

    def check(self, team_id: str) -> tuple[bool, float]:
        return self._buckets[team_id].try_acquire()
