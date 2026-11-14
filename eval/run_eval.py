"""Evaluate the assistant on eval/questions.jsonl.

    python eval/run_eval.py                 # offline: fake model + TF-IDF, no key, no network
    set -a; source .env; set +a; python eval/run_eval.py   # real model (needs LLM_API_KEY)

Metrics
  retrieval hit@3     rules questions: is the expected doc among the 3 best chunks?
  retrieval hit@1     same, but it must be the single best chunk (stricter)
  answered            rules questions that were NOT wrongly refused with "I don't know"
  tool-choice acc.    were the expected tools used, and nothing from the wrong family?
  data correctness    do data answers contain the real numbers from the database?
  idk accuracy        do off-topic questions get "I don't know"?
"""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `python eval/run_eval.py` can import the project modules

from assistant import IDK_ANSWER  # noqa: E402
from config import Settings  # noqa: E402
from embeddings import build_embedder  # noqa: E402
from factory import build_assistant  # noqa: E402
from llm import LLMError  # noqa: E402
from rag import Retriever, load_chunks  # noqa: E402
from repository import ScoreRepository  # noqa: E402
from service import LeaderboardService  # noqa: E402
from tools import DATA_TOOLS  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
# Fixed data, so expected answers are known. Bob reaches 900 before Zed, so Bob ranks 3 and Zed 4.
SEED_SCORES = [("Mia", 1500), ("Alp", 1200), ("Bob", 900), ("Zed", 900)]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tools_ok(question: dict, used: list[str]) -> bool:
    """Expected tools were all used, and no tool from the wrong family (data vs docs)."""
    if not set(question["expected_tools"]) <= set(used):
        return False
    if question["type"] == "data":
        return set(used) <= DATA_TOOLS
    return set(used) == {"search_rules"}


def answer_ok(answer: str, requirements: list) -> bool:
    """Each requirement is a string, or a list of alternatives (any one of them is enough)."""
    text = answer.lower()
    return all(
        any(option.lower() in text for option in ([req] if isinstance(req, str) else req))
        for req in requirements
    )


def run_eval(questions: list[dict], settings: Settings) -> dict:
    service = LeaderboardService(ScoreRepository(":memory:"))
    for name, score in SEED_SCORES:
        service.submit_score(name, score)
    assistant = build_assistant(service, settings)
    retriever = Retriever(build_embedder(settings), load_chunks(settings.docs_dir))

    rows = []
    for q in questions:
        row = {"id": q["id"], "question": q["question"], "type": q["type"], "checks": {}}
        try:
            if "expected_doc" in q:
                sources = [h.chunk.source for h in retriever.search(q["question"], 3)]
                row["checks"]["hit@3"] = q["expected_doc"] in sources
                row["checks"]["hit@1"] = sources[:1] == [q["expected_doc"]]
            result = assistant.ask(q["question"])
        except LLMError as error:
            row["error"] = str(error)
            row["checks"]["tools"] = False
            rows.append(row)
            continue

        row["answer"] = result.answer
        row["tools_used"] = result.tools_used
        row["checks"]["tools"] = tools_ok(q, result.tools_used)
        if "expected_doc" in q:
            row["checks"]["answered"] = result.answer != IDK_ANSWER
        if "expect_in_answer" in q:
            row["checks"]["data"] = answer_ok(result.answer, q["expect_in_answer"])
        if q.get("expect_idk"):
            row["checks"]["idk"] = result.answer == IDK_ANSWER
        rows.append(row)

    def score(check: str) -> tuple[int, int]:
        values = [r["checks"][check] for r in rows if check in r["checks"]]
        return sum(values), len(values)

    return {"rows": rows, **{name: score(name) for name in ("hit@3", "hit@1", "answered", "tools", "data", "idk")}}


def main() -> None:
    settings = Settings.from_env()
    if not os.environ.get("DOCS_DIR"):
        settings = replace(settings, docs_dir=str(ROOT / "docs"))

    mode = (
        "offline (rule-based fake model + TF-IDF embeddings)"
        if settings.offline
        else f"model={settings.model}, embeddings={settings.embedding_model or 'TF-IDF (local)'}"
    )
    print(f"Mode: {mode}\n")

    report = run_eval(load_questions(), settings)
    for row in report["rows"]:
        flags = " ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in row["checks"].items())
        print(f"[{row['id']}] {row['question']}\n     tools={row.get('tools_used')} {flags}")
        if row.get("error"):
            print(f"     error: {row['error']}")
        elif not all(row["checks"].values()):
            print(f"     answer: {row['answer']}")

    print("\nResults")
    for label, key in [
        ("Retrieval hit@3 (rules questions)", "hit@3"),
        ("Retrieval hit@1 (stricter)", "hit@1"),
        ("Rules questions answered, not refused (threshold check)", "answered"),
        ("Tool-choice accuracy (all questions)", "tools"),
        ("Data answer correctness (data questions)", "data"),
        ("I-don't-know accuracy (off-topic questions)", "idk"),
    ]:
        good, total = report[key]
        print(f"  {label}: {good}/{total} = {good / total:.0%}")


if __name__ == "__main__":
    main()
