"""A small in-memory sliding-window rate limiter (no extra dependency).

Each client may make `max_calls` requests per `window_seconds`. State lives in this
process only: with several workers each one counts separately.
"""

import threading
import time
from collections import deque
from typing import Callable

_MAX_KEYS = 10_000  # bound memory: forget idle clients when too many are tracked


class RateLimiter:
    def __init__(self, max_calls: int, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self._max_calls = max_calls
        self._window = window_seconds
        self._clock = clock
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record a call. Return None if allowed, else the seconds to wait before retrying."""
        if self._max_calls <= 0:  # 0 disables the limit
            return None
        now = self._clock()
        with self._lock:
            if len(self._calls) > _MAX_KEYS:
                self._forget_idle(now)
            calls = self._calls.setdefault(key, deque())
            while calls and now - calls[0] >= self._window:
                calls.popleft()
            if len(calls) >= self._max_calls:
                return self._window - (now - calls[0])
            calls.append(now)
            return None

    def _forget_idle(self, now: float) -> None:
        for key in [k for k, calls in self._calls.items() if not calls or now - calls[-1] >= self._window]:
            del self._calls[key]
