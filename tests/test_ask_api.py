import httpx
import pytest
from fakes import ScriptedLLM, final
from fastapi.testclient import TestClient

import main
from assistant import OUT_OF_SCOPE_ANSWER, Assistant
from config import Settings
from embeddings import TfidfEmbedder
from factory import build_assistant
from llm import OpenAICompatibleChat
from rag import Retriever, load_chunks
from repository import ScoreRepository
from service import LeaderboardService


@pytest.fixture
def service():
    service = LeaderboardService(ScoreRepository(":memory:"))
    service.submit_score("Mia", 1500)
    service.submit_score("Alp", 1200)
    return service


@pytest.fixture
def client(monkeypatch, service):
    """Offline assistant (no key, no network) on top of a fresh in-memory database."""
    monkeypatch.setattr(main, "service", service)
    monkeypatch.setattr(main, "assistant", build_assistant(service, Settings()))
    return TestClient(main.app)


def with_llm(monkeypatch, service, llm) -> TestClient:
    retriever = Retriever(TfidfEmbedder(), load_chunks("docs"))
    monkeypatch.setattr(main, "assistant", Assistant(llm, service, retriever, min_similarity=0.15))
    return TestClient(main.app)


def test_data_question_returns_200_with_answer_and_tools(client):
    response = client.post("/ask", json={"question": "What rank is Alp?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Alp has a best score of 1200 (rank 2).",
        "sources": [],
        "tools_used": ["get_player"],
    }


def test_rules_question_returns_200_with_cited_sources(client):
    response = client.post("/ask", json={"question": "Can I submit a negative score?"})

    body = response.json()
    assert response.status_code == 200
    assert body["tools_used"] == ["search_rules"]
    assert "negative" in body["answer"] and "[" in body["answer"]  # answer carries a citation
    assert {"id", "source", "heading", "text", "score"} <= set(body["sources"][0])
    assert body["sources"][0]["source"] == "scoring-rules.md"


def test_question_is_trimmed_and_500_characters_are_allowed(monkeypatch, service):
    client = with_llm(monkeypatch, service, ScriptedLLM(final("hi"), final("hi")))

    assert client.post("/ask", json={"question": "x" * 500}).status_code == 200
    assert client.post("/ask", json={"question": "  hello  "}).status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "    "},
        {"question": "x" * 501},
        {"question": 123},
        {"question": None},
        {},
        {"q": "wrong field name"},
    ],
)
def test_invalid_question_returns_422(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_model_failure_returns_503_without_a_stack_trace(monkeypatch, service):
    secret = "sk-secret-123"
    settings = Settings(api_key=secret)
    failing = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500, text=secret)))
    client = with_llm(monkeypatch, service, OpenAICompatibleChat(settings, failing))

    response = client.post("/ask", json={"question": "Who is top 3?"})

    assert response.status_code == 503
    assert response.json() == {"detail": "The language model is unavailable. Please try again later."}
    assert secret not in response.text
    assert "Traceback" not in response.text


def test_model_timeout_returns_503(monkeypatch, service):
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    llm = OpenAICompatibleChat(Settings(api_key="k"), httpx.Client(transport=httpx.MockTransport(timeout)))

    response = with_llm(monkeypatch, service, llm).post("/ask", json={"question": "Who is top 3?"})

    assert response.status_code == 503


def test_model_that_skips_tools_gets_the_out_of_scope_answer(monkeypatch, service):
    client = with_llm(monkeypatch, service, ScriptedLLM(final("Mia has 1 million points.")))

    response = client.post("/ask", json={"question": "How many points does Mia have?"})

    assert response.json()["answer"] == OUT_OF_SCOPE_ANSWER


def test_existing_endpoints_still_work(client):
    assert client.get("/").status_code == 200
    assert client.get("/leaderboard?top=1").json() == [{"rank": 1, "player_name": "Mia", "score": 1500}]
    assert client.get("/players/Alp").json()["rank"] == 2


def test_full_online_path_against_a_fake_openai_compatible_server(monkeypatch, service):
    """Chat + embeddings + tool calling over real HTTP-shaped JSON, with the network faked."""
    import json

    from embeddings import OpenAICompatibleEmbedder

    sent = {"chat": [], "embeddings": 0}

    def provider(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            sent["embeddings"] += 1
            # Fake embedding: one dimension per keyword. Good enough to rank the tie chunk first.
            def vec(text):
                return [float(text.lower().count(word)) for word in ("tie", "negative", "status")]
            return httpx.Response(
                200,
                json={"data": [{"index": i, "embedding": vec(t)} for i, t in enumerate(body["input"])]},
            )
        sent["chat"].append(body)
        if body["messages"][-1]["role"] == "user":  # step 1: the model asks for the docs tool
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "abc",
                        "type": "function",
                        "function": {"name": "search_rules", "arguments": '{"query": "how are ties ranked"}'},
                    }
                ],
            }
        else:  # step 2: the model answers from the tool result
            message = {"role": "assistant", "content": "The earlier player ranks higher [1]."}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    http = httpx.Client(transport=httpx.MockTransport(provider))
    settings = Settings(base_url="https://llm.example/v1", api_key="k", model="m", embedding_model="e")
    retriever = Retriever(OpenAICompatibleEmbedder(settings, http), load_chunks("docs"))
    llm = OpenAICompatibleChat(settings, http)
    monkeypatch.setattr(main, "assistant", Assistant(llm, service, retriever, min_similarity=0.3))

    response = TestClient(main.app).post("/ask", json={"question": "How are ties ranked?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The earlier player ranks higher [1]."
    assert body["tools_used"] == ["search_rules"]
    assert body["sources"][0]["source"] == "ranking-and-ties.md"
    assert sent["embeddings"] == 2  # one call for all chunks, one for the query
    assert all(call["temperature"] == 0 and call["tools"] for call in sent["chat"])
    assert sent["chat"][1]["messages"][-1]["tool_call_id"] == "abc"
