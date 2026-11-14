import pytest

from repository import ScoreRepository
from service import MAX_NAME_LENGTH, LeaderboardService
from tools import ToolArgumentError, run_data_tool, validate_arguments


@pytest.mark.parametrize(
    "tool,raw,expected",
    [
        ("get_top_players", '{"top": 3}', {"top": 3}),
        ("get_top_players", {"top": 100}, {"top": 100}),
        ("get_player", '{"name": "  Alp  "}', {"name": "Alp"}),
        ("search_rules", '{"query": "How are ties ranked?"}', {"query": "How are ties ranked?"}),
    ],
)
def test_valid_arguments_are_accepted_and_cleaned(tool, raw, expected):
    assert validate_arguments(tool, raw) == expected


@pytest.mark.parametrize(
    "tool,raw",
    [
        ("get_top_players", '{"top": 0}'),
        ("get_top_players", '{"top": 101}'),
        ("get_top_players", '{"top": -5}'),
        ("get_top_players", '{"top": "3"}'),  # text, not an integer
        ("get_top_players", '{"top": 2.5}'),
        ("get_top_players", '{"top": true}'),  # True == 1 in Python, but it is not a number here
        ("get_top_players", "{}"),
        ("get_top_players", '{"top": 3, "extra": 1}'),
        ("get_player", '{"name": ""}'),
        ("get_player", '{"name": "   "}'),
        ("get_player", '{"name": 42}'),
        ("get_player", "{}"),
        ("get_player", '{"name": "' + "x" * (MAX_NAME_LENGTH + 1) + '"}'),
        ("search_rules", '{"query": ""}'),
        ("search_rules", '{"query": "' + "x" * 501 + '"}'),
        ("get_player", "not json"),
        ("get_player", "[1, 2]"),
        ("delete_everything", "{}"),
    ],
)
def test_bad_arguments_are_rejected(tool, raw):
    with pytest.raises(ToolArgumentError):
        validate_arguments(tool, raw)


def test_data_tools_return_service_results_and_unknown_player_becomes_an_error_value():
    service = LeaderboardService(ScoreRepository(":memory:"))
    service.submit_score("Alp", 100)

    assert run_data_tool(service, "get_top_players", {"top": 5}) == {
        "players": [{"rank": 1, "player_name": "Alp", "score": 100}]
    }
    assert run_data_tool(service, "get_player", {"name": "Alp"})["rank"] == 1
    assert "not found" in run_data_tool(service, "get_player", {"name": "Nobody"})["error"]
