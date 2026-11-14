import pytest
from fakes import ScriptedLLM, final
from fastapi.testclient import TestClient

import main
from assistant import Assistant
from embeddings import TfidfEmbedder
from rag import Retriever, load_chunks
from ratelimit import RateLimiter
from repository import ScoreRepository
from service import LeaderboardService


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_calls_over_the_limit_are_refused_with_a_wait_time():
    clock = Clock()
    limiter = RateLimiter(2, 60, clock)

    assert limiter.check("a") is None
    assert limiter.check("a") is None
    clock.now = 10
    assert limiter.check("a") == pytest.approx(50)  # oldest call leaves the window at t=60


def test_window_slides_and_clients_are_independent():
    clock = Clock()
    limiter = RateLimiter(1, 60, clock)

    assert limiter.check("a") is None
    assert limiter.check("b") is None  # another client has its own budget
    assert limiter.check("a") is not None
    clock.now = 60
    assert limiter.check("a") is None  # window passed


def test_zero_disables_the_limit():
    limiter = RateLimiter(0)

    assert all(limiter.check("a") is None for _ in range(100))


def test_ask_returns_429_with_retry_after_when_over_the_limit(monkeypatch):
    service = LeaderboardService(ScoreRepository(":memory:"))
    retriever = Retriever(TfidfEmbedder(), load_chunks("docs"))
    llm = ScriptedLLM(final("a"), final("b"), final("c"))
    monkeypatch.setattr(main, "assistant", Assistant(llm, service, retriever, 0.15))
    monkeypatch.setattr(main, "ask_limiter", RateLimiter(2))
    client = TestClient(main.app)

    codes = [client.post("/ask", json={"question": "hi"}).status_code for _ in range(3)]

    assert codes == [200, 200, 429]
    refused = client.post("/ask", json={"question": "hi"})
    assert int(refused.headers["retry-after"]) >= 1
    assert len(llm.calls) == 2  # the refused requests never reached the model


def test_other_endpoints_are_not_rate_limited(monkeypatch):
    monkeypatch.setattr(main, "ask_limiter", RateLimiter(1))
    client = TestClient(main.app)

    assert all(client.get("/").status_code == 200 for _ in range(5))
