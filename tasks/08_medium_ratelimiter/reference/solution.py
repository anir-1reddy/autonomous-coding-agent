import time
from collections import deque


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float, clock=None):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.clock = clock if clock is not None else time.monotonic
        self._hits = deque()

    def allow_request(self) -> bool:
        now = self.clock()
        while self._hits and now - self._hits[0] >= self.window_seconds:
            self._hits.popleft()
        if len(self._hits) >= self.max_requests:
            return False
        self._hits.append(now)
        return True
