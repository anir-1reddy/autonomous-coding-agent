## Sliding-window rate limiter (medium)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import RateLimiter
```

### What to implement
Class `RateLimiter(max_requests: int, window_seconds: float, clock=...)`:

- `clock` is a zero-argument callable returning the current time as a
  float (float seconds). Tests pass a controlled fake clock; the default
  should be time.monotonic.
- `allow_request() -> bool` decides whether one request is allowed NOW
  (according to clock()). A request is allowed when fewer than
  max_requests requests were allowed within the last window_seconds.
  Allowed requests are remembered with THEIR timestamps; timestamps older
  than window_seconds no longer restrict anything.
- max_requests >= 1, window_seconds > 0.

### Shape of the hidden tests
```python
class FakeClock:
    def __init__(self, times): ...   # hands out the next time on each call

limiter = RateLimiter(2, 1.0, clock=FakeClock([0.0, 0.5, 0.9, 1.2, 1.5]))
# -> True, True, False, True, True
