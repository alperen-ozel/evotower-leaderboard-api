"""Client for any OpenAI-compatible chat completions API.

Works with OpenAI, free-tier providers and a local Ollama server: they all speak
the same JSON over HTTP. Every failure becomes one exception type, LLMError, so
the HTTP layer can answer with a clean 503 instead of a stack trace.
"""

import logging
from typing import Protocol

import httpx

from config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """The model API failed (network, timeout, bad status, unexpected answer)."""


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Return the assistant message: {"role", "content", "tool_calls"?}."""
        ...


class OpenAICompatibleChat:
    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self._settings = settings
        self._client = client or httpx.Client(timeout=settings.timeout_seconds)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        payload: dict = {
            "model": self._settings.model,
            "messages": messages,
            "temperature": 0,  # same input -> (almost) same output, easier to test
        }
        if tools:
            payload["tools"] = tools

        data = post_json(
            self._client,
            f"{self._settings.base_url}/chat/completions",
            self._settings.api_key,
            payload,
        )
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError("Unexpected response shape from the chat API") from error
        return message


def post_json(client: httpx.Client, url: str, api_key: str | None, payload: dict) -> dict:
    """POST JSON and return the decoded body. Never logs the payload or the key."""
    try:
        response = client.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException as error:
        logger.warning("Model API timed out")
        raise LLMError("The model API timed out") from error
    except httpx.HTTPStatusError as error:
        # Only the status code is logged: the body could echo the prompt back.
        logger.warning("Model API returned HTTP %s", error.response.status_code)
        raise LLMError(f"The model API returned HTTP {error.response.status_code}") from error
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("Model API call failed: %s", type(error).__name__)
        raise LLMError("The model API call failed") from error
