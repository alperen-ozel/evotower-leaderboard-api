"""Test doubles. No network, no API key."""

import json


class ScriptedLLM:
    """Returns pre-written replies, one per call, and records what it was sent.

    A reply is a dict, or a function(messages) -> dict when it must depend on the
    conversation (for example to quote a tool result).
    """

    def __init__(self, *replies):
        self._replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages, tools=None):
        self.calls.append(json.loads(json.dumps(messages)))  # snapshot, messages keep growing
        reply = self._replies.pop(0)
        return reply(messages) if callable(reply) else reply


def tool_call(name: str, arguments, call_id: str = "call_1") -> dict:
    """A model reply that asks for one tool. `arguments` may be a dict or a raw string."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}],
    }


def final(text: str) -> dict:
    return {"role": "assistant", "content": text}
