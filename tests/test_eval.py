"""The offline evaluation doubles as a regression test for retrieval and routing."""

import pytest

from config import Settings
from eval.run_eval import answer_ok, load_questions, run_eval, tools_ok


@pytest.fixture(scope="module")
def report():
    return run_eval(load_questions(), Settings(docs_dir="docs"))


def test_questions_file_is_well_formed():
    questions = load_questions()

    assert len(questions) >= 15
    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["type"] for q in questions} == {"data", "rules", "unknown"}
    for q in questions:
        assert q["expected_tools"]
        if q["type"] == "rules":
            assert q["expected_doc"].endswith(".md")


def test_offline_retrieval_quality_does_not_regress(report):
    hits, total = report["hit@3"]
    assert hits == total  # the right document is always among the 3 best chunks
    assert report["hit@1"][0] >= 8
    assert report["answered"][0] >= 9


def test_offline_routing_data_answers_and_idk_are_perfect(report):
    for metric in ("tools", "data", "idk"):
        good, total = report[metric]
        assert good == total, metric


@pytest.mark.parametrize(
    "question,used,expected",
    [
        ({"type": "data", "expected_tools": ["get_player"]}, ["get_player"], True),
        ({"type": "data", "expected_tools": ["get_player"]}, ["get_player", "get_top_players"], True),
        ({"type": "data", "expected_tools": ["get_player"]}, ["search_rules"], False),
        ({"type": "data", "expected_tools": ["get_player"]}, [], False),
        ({"type": "rules", "expected_tools": ["search_rules"]}, ["search_rules"], True),
        ({"type": "rules", "expected_tools": ["search_rules"]}, ["search_rules", "get_player"], False),
    ],
)
def test_tool_choice_scoring(question, used, expected):
    assert tools_ok(question, used) is expected


def test_answer_check_supports_alternatives_and_ignores_case():
    assert answer_ok("Alp is 300 points behind", [["300", "301"]])
    assert answer_ok("MIA and alp", ["mia", "Alp"])
    assert not answer_ok("Mia only", ["Mia", "Alp"])
