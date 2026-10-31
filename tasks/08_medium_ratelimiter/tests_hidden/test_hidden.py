from solution import RateLimiter


class FakeClock:
    def __init__(self, times):
        self.times = list(times)
        self.index = 0

    def __call__(self):
        value = self.times[self.index]
        self.index += 1
        return value


def test_reference_sequence():
    limiter = RateLimiter(2, 1.0, clock=FakeClock([0.0, 0.5, 0.9, 1.2, 1.5]))
    assert limiter.allow_request() is True   # t = 0.0
    assert limiter.allow_request() is True   # t = 0.5
    assert limiter.allow_request() is False  # t = 0.9 (2 hits within 1s)
    assert limiter.allow_request() is True   # t = 1.2 (hit at 0.0 expired)
    assert limiter.allow_request() is True   # t = 1.5 (hit at 0.5 now expired)


def test_steady_rhythm_is_always_allowed():
    limiter = RateLimiter(2, 10.0, clock=FakeClock([0, 10, 20, 30]))
    assert [limiter.allow_request() for _ in range(4)] == [True] * 4


def test_first_request_always_allowed():
    limiter = RateLimiter(1, 5.0, clock=FakeClock([0.0, 1.0, 2.0]))
    assert limiter.allow_request() is True
    assert limiter.allow_request() is False
    assert limiter.allow_request() is False
