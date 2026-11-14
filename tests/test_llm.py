import json

import httpx
import pytest

from config import Settings
from embeddings import OpenAICompatibleEmbedder
from llm import LLMError, OpenAICompatibleChat

SECRET = "sk-test-secret-key"
SETTINGS = Settings(base_url="https://llm.example/v1", api_key=SECRET, model="m", embedding_model="e")


def client_with(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_chat_sends_temperature_zero_model_tools_and_auth_header():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    chat = OpenAICompatibleChat(SETTINGS, client_with(handler))

    reply = chat.chat([{"role": "user", "content": "q"}], tools=[{"type": "function"}])

    assert reply["content"] == "hi"
    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["body"]["temperature"] == 0
    assert seen["body"]["model"] == "m"
    assert seen["body"]["tools"] == [{"type": "function"}]


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(500, text="boom"),
        lambda request: httpx.Response(429, json={"error": "rate limited"}),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: httpx.Response(200, json={"unexpected": True}),
    ],
)
def test_bad_responses_become_llm_error(handler):
    chat = OpenAICompatibleChat(SETTINGS, client_with(handler))

    with pytest.raises(LLMError):
        chat.chat([{"role": "user", "content": "q"}])


def test_timeout_and_network_errors_become_llm_error():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def refused(request):
        raise httpx.ConnectError("refused")

    for handler in (timeout, refused):
        with pytest.raises(LLMError):
            OpenAICompatibleChat(SETTINGS, client_with(handler)).chat([])


def test_error_messages_and_logs_never_contain_the_api_key(caplog):
    chat = OpenAICompatibleChat(SETTINGS, client_with(lambda request: httpx.Response(401, text=SECRET)))

    with pytest.raises(LLMError) as error:
        chat.chat([{"role": "user", "content": "q"}])

    assert SECRET not in str(error.value)
    assert SECRET not in caplog.text
    assert SECRET not in repr(SETTINGS)


def test_embedder_returns_vectors_in_input_order():
    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == "e" and body["input"] == ["a", "b"]
        # The API may answer out of order; "index" says which input each vector belongs to.
        return httpx.Response(
            200,
            json={"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]},
        )

    embedder = OpenAICompatibleEmbedder(SETTINGS, client_with(handler))

    assert embedder.embed_documents(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]


def test_embedder_failure_becomes_llm_error():
    embedder = OpenAICompatibleEmbedder(SETTINGS, client_with(lambda r: httpx.Response(503)))

    with pytest.raises(LLMError):
        embedder.embed_query("q")
