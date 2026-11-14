"""The tools the model may call, and strict validation of the arguments it sends.

Arguments written by a model are untrusted input, exactly like a JSON body from a
client: they are checked here, with the same limits as the service, before any
service method is called.
"""

import json

from service import MAX_NAME_LENGTH, LeaderboardService

MAX_TOP = 100  # same limit as GET /leaderboard
MAX_QUERY_LENGTH = 500  # same limit as the question itself

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_top_players",
            "description": (
                "Get the current top players (rank, name, best score), best first. "
                "Use for questions about who is first, the top N, or the leader."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "top": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_TOP,
                        "description": "How many players to return.",
                    }
                },
                "required": ["top"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_player",
            "description": (
                "Get one player's best score and rank. Use for questions about a named "
                "player: their rank, score, or distance to another player."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "maxLength": MAX_NAME_LENGTH,
                        "description": "Exact player name (case-sensitive).",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_rules",
            "description": (
                "Search the game's rules and API documentation. Use for questions about "
                "rules, ties, validation, status codes, limits or how the API behaves."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "maxLength": MAX_QUERY_LENGTH,
                        "description": "The question to look up, in plain English.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_NAMES = frozenset(schema["function"]["name"] for schema in TOOL_SCHEMAS)
DATA_TOOLS = frozenset({"get_top_players", "get_player"})


class ToolArgumentError(ValueError):
    """The model sent arguments that break the tool's rules."""


def validate_arguments(tool_name: str, raw_arguments: str | dict | None) -> dict:
    """Parse and validate the arguments of one tool call. Raise ToolArgumentError if bad."""
    arguments = _as_dict(raw_arguments)
    allowed = {
        "get_top_players": {"top"},
        "get_player": {"name"},
        "search_rules": {"query"},
    }.get(tool_name)
    if allowed is None:
        raise ToolArgumentError(f"unknown tool '{tool_name}'")
    unexpected = set(arguments) - allowed
    if unexpected:
        raise ToolArgumentError(f"unexpected arguments: {sorted(unexpected)}")

    if tool_name == "get_top_players":
        top = arguments.get("top")
        # `type(...) is int` also rejects True/False, which are ints in Python.
        if type(top) is not int or not 1 <= top <= MAX_TOP:
            raise ToolArgumentError(f"top must be an integer between 1 and {MAX_TOP}")
        return {"top": top}

    if tool_name == "get_player":
        return {"name": _clean_text(arguments.get("name"), "name", MAX_NAME_LENGTH)}

    return {"query": _clean_text(arguments.get("query"), "query", MAX_QUERY_LENGTH)}


def run_data_tool(service: LeaderboardService, tool_name: str, arguments: dict) -> dict:
    """Run a data tool with ALREADY validated arguments. Errors become data, not exceptions."""
    if tool_name == "get_top_players":
        return {"players": service.get_leaderboard(arguments["top"])}
    try:
        return service.get_player(arguments["name"])
    except LookupError as error:
        return {"error": str(error)}


def _as_dict(raw_arguments: str | dict | None) -> dict:
    if raw_arguments is None or raw_arguments == "":
        return {}
    if isinstance(raw_arguments, str):
        try:
            raw_arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as error:
            raise ToolArgumentError("arguments are not valid JSON") from error
    if not isinstance(raw_arguments, dict):
        raise ToolArgumentError("arguments must be a JSON object")
    return raw_arguments


def _clean_text(value: object, field: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ToolArgumentError(f"{field} must be a string")
    value = value.strip()
    if not value:
        raise ToolArgumentError(f"{field} must not be empty")
    if len(value) > max_length:
        raise ToolArgumentError(f"{field} must be at most {max_length} characters")
    return value
