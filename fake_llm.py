"""A deterministic stand-in for a language model, used when no API key is set.

It is NOT intelligent: it picks tools with keyword rules and writes answers from
templates. Its job is to let the app, the tests and CI run with no key and no
network, and to exercise the exact same tool-calling code path as a real model.
"""

import json
import math
import re
from collections import Counter

from embeddings import tokenize

_TOP_N = re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE)
_LEADER_CUES = re.compile(
    r"first place|number one|\bleader\b|top player|who is (?:winning|leading|first|top|best)|\bwinning\b",
    re.IGNORECASE,
)
_GAP_CUES = re.compile(r"how far|how many points|\bneed|behind|\bgap\b|catch|\bpass\b|overtake|\bbeat\b", re.IGNORECASE)
_PASS_CUES = re.compile(r"\bpass\b|overtake|\bbeat\b|catch", re.IGNORECASE)
_PLAYER_CUES = re.compile(
    r"rank|score|point|player|how far|\bneed|\bpass\b|\bbeat\b|behind|ahead|\bgap\b|catch|position|standing|\bplace\b",
    re.IGNORECASE,
)
_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-z0-9_]*\b")
_NOT_NAMES = frozenset({"I", "Unity", "EvoTower", "SQLite", "UTC", "JSON"})


class OfflineLLM:
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        if any(m["role"] == "tool" for m in messages):
            return {"role": "assistant", "content": self._compose(question, messages)}
        return {"role": "assistant", "content": None, "tool_calls": self._route(question)}

    # ----- step 1: choose tools -----

    def _route(self, question: str) -> list[dict]:
        # A capitalized word is only a player name if the question is about players.
        names = _player_names(question) if _PLAYER_CUES.search(question) else []
        top_n = _TOP_N.search(question)
        wants_leader = bool(_LEADER_CUES.search(question))

        calls = []
        if top_n or wants_leader:
            calls.append(("get_top_players", {"top": int(top_n.group(1)) if top_n else 1}))
        calls.extend(("get_player", {"name": name}) for name in names)
        if not calls:
            calls.append(("search_rules", {"query": question}))

        return [
            {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls)
        ]

    # ----- step 2: answer from tool results -----

    def _compose(self, question: str, messages: list[dict]) -> str:
        results = _tool_results(messages)

        docs = [content for name, content in results if name == "search_rules"]
        if docs:
            return _best_sentence(question, docs[0])

        top = next((r["players"] for n, r in results if n == "get_top_players" and "players" in r), None)
        players = [r for n, r in results if n == "get_player"]
        found = [p for p in players if "error" not in p]

        parts = []
        if top is not None and not found:
            parts.append(_describe_top(top))
        for player in players:
            if "error" in player:
                parts.append(f"I could not find that player ({player['error']}).")
            else:
                parts.append(f"{player['player_name']} has a best score of {player['best_score']} (rank {player['rank']}).")

        gap = _gap_sentence(question, found, top)
        if gap:
            parts.append(gap)
        return " ".join(parts) or "I could not get the leaderboard data."


def _player_names(question: str) -> list[str]:
    """Capitalized words that are not the first word of the question."""
    names = []
    for match in _CAPITALIZED.finditer(question):
        word = match.group()
        if match.start() == 0 or word in _NOT_NAMES or (len(word) > 1 and word.isupper()):
            continue
        if word not in names:
            names.append(word)
    return names[:3]


def _tool_results(messages: list[dict]) -> list[tuple[str, object]]:
    """Pair every tool message with the name of the call that produced it."""
    name_by_id = {
        call["id"]: call["function"]["name"]
        for m in messages
        for call in (m.get("tool_calls") or [])
    }
    results = []
    for m in messages:
        if m["role"] != "tool":
            continue
        name = name_by_id.get(m["tool_call_id"], "")
        results.append((name, m["content"] if name == "search_rules" else json.loads(m["content"])))
    return results


def _best_sentence(question: str, sources_text: str) -> str:
    """Extractive answer: the source sentence closest to the question (TF-IDF cosine)."""
    candidates = []  # (source number, sentence)
    for block in re.split(r"\n\n(?=\[\d+\])", sources_text):
        number = re.match(r"\[(\d+)\]", block)
        body = block.split("\n", 1)[1] if "\n" in block else block
        if number:
            carry = ""
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(body.split())):
                if len(sentence) < 20:  # "No." alone is not an answer: join it to the next sentence
                    carry += sentence + " "
                    continue
                candidates.append((number.group(1), carry + sentence))
                carry = ""
    if not candidates:
        return "I don't know based on the leaderboard docs."

    # Score = sum of the IDF weights of the question words found in the sentence.
    # (Cosine would divide by sentence length and favour short, vaguely related sentences.)
    sentence_tokens = [set(tokenize(sentence)) for _, sentence in candidates]
    document_frequency = Counter(token for tokens in sentence_tokens for token in tokens)
    n = len(candidates)
    scores = [
        sum(math.log((1 + n) / (1 + document_frequency[t])) + 1 for t in set(tokenize(question)) & tokens)
        for tokens in sentence_tokens
    ]
    number, sentence = candidates[scores.index(max(scores))]
    return f"{sentence} [{number}]"


def _describe_top(top: list[dict]) -> str:
    if not top:
        return "There are no scores yet."
    listing = ", ".join(f"{p['rank']}. {p['player_name']} ({p['score']})" for p in top)
    return f"Top {len(top)}: {listing}."


def _gap_sentence(question: str, found: list[dict], top: list[dict] | None) -> str | None:
    """Distance in points between a player and the leader (or another player)."""
    if not found or not _GAP_CUES.search(question):
        return None
    me = found[0]
    if len(found) > 1:
        other_name, other_score, other_rank = found[1]["player_name"], found[1]["best_score"], found[1]["rank"]
    elif top:
        other_name, other_score, other_rank = top[0]["player_name"], top[0]["score"], top[0]["rank"]
    else:
        return None

    if me["player_name"] == other_name:
        return f"{other_name} is already in first place."
    if me["rank"] <= other_rank:
        return f"{me['player_name']} is already ahead of {other_name}."
    gap = other_score - me["best_score"]
    if _PASS_CUES.search(question):
        return f"{me['player_name']} needs {gap + 1} more points to pass {other_name} (the gap is {gap})."
    return f"{me['player_name']} is {gap} points behind {other_name}."
