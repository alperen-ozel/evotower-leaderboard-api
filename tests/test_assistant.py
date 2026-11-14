import json
from unittest.mock import Mock

import pytest
from fakes import ScriptedLLM, final, tool_call

from assistant import GAVE_UP_ANSWER, IDK_ANSWER, MAX_STEPS, OUT_OF_SCOPE_ANSWER, Assistant
from config import Settings
from embeddings import TfidfEmbedder
from factory import build_assistant
from llm import LLMError
from rag import Retriever, load_chunks
from repository import ScoreRepository
from service import LeaderboardService


@pytest.fixture
def service():
    service = LeaderboardService(ScoreRepository(":memory:"))
    for name, score in [("Mia", 1500), ("Alp", 1200), ("Bob", 900)]:
        service.submit_score(name, score)
    return service


@pytest.fixture(scope="module")
def retriever():
    return Retriever(TfidfEmbedder(), load_chunks("docs"))


def make_assistant(llm, service, retriever):
    return Assistant(llm, service, retriever, min_similarity=TfidfEmbedder.default_min_similarity)


def last_tool_message(llm: ScriptedLLM, call_index: int = 1) -> str:
    return llm.calls[call_index][-1]["content"]


# ---------- tool calling ----------


def test_tool_call_runs_the_right_service_method_and_the_answer_uses_its_result(service, retriever):
    spy = Mock(wraps=service)
    llm = ScriptedLLM(
        tool_call("get_top_players", {"top": 2}),
        lambda messages: final(f"The leader is {json.loads(messages[-1]['content'])['players'][0]['player_name']}."),
    )

    result = make_assistant(llm, spy, retriever).ask("Who is top 2?")

    spy.get_leaderboard.assert_called_once_with(2)
    spy.get_player.assert_not_called()
    assert json.loads(last_tool_message(llm))["players"][1] == {"rank": 2, "player_name": "Alp", "score": 1200}
    assert result.answer == "The leader is Mia."
    assert result.tools_used == ["get_top_players"]
    assert result.sources == []


def test_get_player_tool_receives_the_stripped_name(service, retriever):
    spy = Mock(wraps=service)
    llm = ScriptedLLM(tool_call("get_player", {"name": " Alp "}), final("Alp is second."))

    result = make_assistant(llm, spy, retriever).ask("What rank is Alp?")

    spy.get_player.assert_called_once_with("Alp")
    assert json.loads(last_tool_message(llm)) == {"player_name": "Alp", "best_score": 1200, "rank": 2}
    assert result.tools_used == ["get_player"]


def test_unknown_player_is_reported_to_the_model_not_raised(service, retriever):
    llm = ScriptedLLM(tool_call("get_player", {"name": "Nobody"}), final("There is no player called Nobody."))

    result = make_assistant(llm, service, retriever).ask("What rank is Nobody?")

    assert "not found" in json.loads(last_tool_message(llm))["error"]
    assert result.answer == "There is no player called Nobody."


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("get_top_players", {"top": 0}),
        ("get_top_players", {"top": 1000}),
        ("get_top_players", {"top": "3"}),
        ("get_player", {"name": ""}),
        ("get_player", {"name": "x" * 500}),
        ("get_player", {"name": "Alp", "admin": True}),
        ("get_player", "this is not json"),
    ],
)
def test_bad_tool_arguments_never_reach_the_service(service, retriever, name, arguments):
    spy = Mock(wraps=service)
    llm = ScriptedLLM(tool_call(name, arguments), final("Sorry, I could not do that."))

    result = make_assistant(llm, spy, retriever).ask("anything")

    assert spy.method_calls == []  # the service was not touched at all
    assert "invalid tool call" in json.loads(last_tool_message(llm))["error"]
    assert result.answer == "Sorry, I could not do that."


def test_unknown_tool_names_are_refused_and_not_reported_as_used(service, retriever):
    llm = ScriptedLLM(tool_call("drop_table", {}), final("no"))

    result = make_assistant(llm, service, retriever).ask("x")

    assert "unknown tool" in json.loads(last_tool_message(llm))["error"]
    assert result.tools_used == []
    assert result.answer == OUT_OF_SCOPE_ANSWER  # no real tool ran, so nothing grounds the answer


def test_a_model_cannot_make_us_run_too_many_tools_in_one_step(service, retriever):
    many = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "get_top_players", "arguments": '{"top": 1}'}}
            for i in range(20)
        ],
    }
    spy = Mock(wraps=service)
    llm = ScriptedLLM(many, final("done"))

    make_assistant(llm, spy, retriever).ask("x")

    assert spy.get_leaderboard.call_count == 4


def test_two_tool_calls_in_one_step_are_both_answered(service, retriever):
    reply = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "get_player", "arguments": '{"name": "Alp"}'}},
            {"id": "b", "type": "function", "function": {"name": "get_player", "arguments": '{"name": "Mia"}'}},
        ],
    }
    llm = ScriptedLLM(reply, final("Mia is 300 points ahead."))

    result = make_assistant(llm, service, retriever).ask("How far is Alp from Mia?")

    tool_messages = [m for m in llm.calls[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["a", "b"]  # every call gets its own result
    assert result.tools_used == ["get_player"]


# ---------- guard rails ----------


def test_answer_without_any_tool_is_not_passed_on(service, retriever):
    llm = ScriptedLLM(final("Alp has 99999 points, trust me."))

    result = make_assistant(llm, service, retriever).ask("How many points does Alp have?")

    assert result.answer == OUT_OF_SCOPE_ANSWER
    assert result.tools_used == []


def test_endless_tool_calling_stops_after_max_steps(service, retriever):
    llm = ScriptedLLM(*[tool_call("get_top_players", {"top": 1}) for _ in range(MAX_STEPS)])

    result = make_assistant(llm, service, retriever).ask("x")

    assert result.answer == GAVE_UP_ANSWER
    assert len(llm.calls) == MAX_STEPS


def test_model_api_failure_propagates_as_llm_error(service, retriever):
    llm = Mock()
    llm.chat.side_effect = LLMError("down")

    with pytest.raises(LLMError):
        make_assistant(llm, service, retriever).ask("x")


# ---------- RAG ----------


def test_rules_question_puts_numbered_sources_in_the_prompt_and_returns_them(service, retriever):
    llm = ScriptedLLM(
        tool_call("search_rules", {"query": "How are ties ranked?"}),
        final("The player who reached the score first ranks higher [1]."),
    )

    result = make_assistant(llm, service, retriever).ask("How are ties ranked?")

    prompt_sources = last_tool_message(llm)
    assert prompt_sources.startswith("[1] (ranking-and-ties.md")
    assert "reached that score first" in prompt_sources
    assert result.answer.endswith("[1].")
    assert result.tools_used == ["search_rules"]
    assert result.sources[0]["id"] == 1
    assert result.sources[0]["source"] == "ranking-and-ties.md"
    assert 0 < result.sources[0]["score"] <= 1


def test_no_relevant_chunk_gives_i_dont_know_without_asking_the_model_again(service, retriever):
    llm = ScriptedLLM(tool_call("search_rules", {"query": "What is the capital of France?"}))

    result = make_assistant(llm, service, retriever).ask("What is the capital of France?")

    assert result.answer == IDK_ANSWER
    assert result.sources == []
    assert result.tools_used == ["search_rules"]
    assert len(llm.calls) == 1  # the model never got a chance to guess


def test_a_stricter_threshold_turns_a_weak_match_into_i_dont_know(service, retriever):
    llm = ScriptedLLM(tool_call("search_rules", {"query": "How are ties ranked?"}))
    strict = Assistant(llm, service, retriever, min_similarity=0.99)

    assert strict.ask("How are ties ranked?").answer == IDK_ANSWER


# ---------- the offline model, end to end through the real code path ----------


@pytest.fixture
def offline(service):
    return build_assistant(service, Settings())  # no API key -> OfflineLLM + TF-IDF


@pytest.mark.parametrize(
    "question,tools,expected_text",
    [
        ("Who is top 3?", ["get_top_players"], "1. Mia (1500), 2. Alp (1200), 3. Bob (900)"),
        ("What rank is Alp?", ["get_player"], "Alp has a best score of 1200 (rank 2)"),
        ("How far is Alp from first place?", ["get_top_players", "get_player"], "300 points behind Mia"),
        ("How many points does Alp need to pass Mia?", ["get_player"], "301 more points"),
        ("How are ties ranked?", ["search_rules"], "[1]"),
        ("Can I submit a negative score?", ["search_rules"], "negative score is not allowed"),
    ],
)
def test_offline_assistant_routes_and_answers_from_real_data(offline, question, tools, expected_text):
    result = offline.ask(question)

    assert result.tools_used == tools
    assert expected_text in result.answer


def test_offline_assistant_says_i_dont_know_for_off_topic_questions(offline):
    assert offline.ask("What is the capital of France?").answer == IDK_ANSWER
