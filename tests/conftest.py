import pytest

import main
from ratelimit import RateLimiter


@pytest.fixture(autouse=True)
def fresh_ask_limiter(monkeypatch):
    """Every test starts with an empty, generous limiter so tests never affect each other."""
    monkeypatch.setattr(main, "ask_limiter", RateLimiter(1000))
