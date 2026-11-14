# Game Leaderboard API

![Tests](https://github.com/alperen-ozel/evotower-leaderboard-api/actions/workflows/tests.yml/badge.svg)

A REST API that stores player scores and serves rankings for our team's upcoming hyper-casual mobile game (Unity, iOS and Android). Players submit scores; the API returns the top players and any player's best score and rank.

Built with Python, FastAPI and SQLite, with a pytest suite that runs on every push through GitHub Actions.

## Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/scores` | Save a score. Body: `{"player_name": "Alp", "score": 900}`. Returns `201`. |
| `GET` | `/leaderboard?top=10` | The top `top` players (1–100, default 10), best first. |
| `GET` | `/players/{name}` | A player's best score and rank. `404` if the player is unknown. |
| `POST` | `/ask` | Ask the [leaderboard assistant](#leaderboard-assistant) a question in plain English. Returns `200`, `422` (empty or over 500 chars), `429` (rate limit) or `503` (model API down). |

Interactive docs are generated automatically at `/docs` when the server is running.

Example:

```bash
curl -X POST localhost:8000/scores -H "Content-Type: application/json" \
     -d '{"player_name": "Alp", "score": 900}'

curl "localhost:8000/leaderboard?top=3"
# [{"rank": 1, "player_name": "Alp", "score": 900}, ...]
```

## Ranking rules

- Each player appears once, with their **best** score.
- Higher score ranks higher.
- On equal scores, the player who **reached that score first** ranks higher, so every player has a unique rank and `/players/{name}` always matches the leaderboard.

## Design

The code is split into three layers, each with one job:

```
HTTP request
   │
   ▼
main.py          FastAPI routes: parse and validate the request, map errors to status codes
   │
   ▼
service.py       LeaderboardService: business rules (validation, ranking). No HTTP, no SQL.
   │
   ▼
repository.py    ScoreRepository: all SQL, on SQLite via the standard sqlite3 module
```

Because the service only depends on the repository's methods, tests can swap in an in-memory database (`ScoreRepository(":memory:")`) without touching the API code.

Key decisions:

- **Store every score, rank by best.** Keeping the full history makes it possible to add stats later; the best score per player is computed in SQL.
- **Size-k min-heap for the top list.** Instead of sorting all players, the service keeps a heap of size `k = top` whose root is the weakest player in the current top. A new player only enters if they beat that root.
- **Parameterised SQL everywhere.** User input never becomes part of a query string; a test checks that SQL-injection text is stored as plain text.
- **Strict input validation.** Names are trimmed, must be 1–50 characters; scores must be integers between 0 and 2³¹ − 1 (Unity's `int`). Booleans and numeric strings are rejected.

## Complexity

n = number of players, m = number of stored scores, k = `top`.

| Operation | Time | Space | Notes |
| --- | --- | --- | --- |
| `POST /scores` | O(log m) | O(1) | Insert into the table and the index (both B-trees) |
| `GET /leaderboard` | O(m + n log n) + O(n log k) | O(n + k) | SQL reads the index in order to get each player's best score, then groups n rows; the heap keeps the top k in O(n log k) instead of sorting all n |
| `GET /players/{name}` | O(log m) + O(m + n log n) | O(n) | The player's best score is an index search; counting the players ranked above uses the same grouping |

The index on `(player_name, score)` replaced two full-table scans with index searches. You can check it with SQLite's `EXPLAIN QUERY PLAN`; a test does exactly that.

## Leaderboard assistant

`POST /ask` with `{"question": "How far is Alp from first place?"}` returns
`{"answer": "...", "sources": [...], "tools_used": [...]}`.

It answers two kinds of questions:

- **Data questions** ("Who is top 3?", "What rank is Alp?") use **tool calling**. The model
  does not know any scores. It asks us to run `get_top_players` or `get_player`, which call the
  existing `LeaderboardService`, and it answers from the result.
- **Rules questions** ("How are ties ranked?") use **RAG** over the markdown files in `docs/`.
  The best chunks are put in the prompt with numbers, and the answer cites them like `[1]`.
  If no chunk is similar enough, the answer is *"I don't know based on the leaderboard docs."*

```mermaid
flowchart LR
    Q[question] --> R{router:<br/>model picks a tool}
    R -->|get_top_players / get_player| T[validate arguments,<br/>call LeaderboardService]
    R -->|search_rules| S[embed query,<br/>cosine top-k over doc chunks]
    S -->|best score below threshold| IDK["I don't know"]
    S -->|numbered sources| L
    T -->|tool result| L[LLM writes the answer]
    L --> A[answer + sources + tools_used]
```

| File | One job |
|---|---|
| `llm.py` | Call any OpenAI-compatible chat API (temperature 0). Every failure becomes `LLMError`. |
| `embeddings.py` | API embedder, or a local TF-IDF embedder for offline mode. |
| `rag.py` | Chunk markdown by heading (then by size with overlap), in-memory vector index, cosine top-k. |
| `tools.py` | Tool schemas and strict validation of the arguments the model sends. |
| `assistant.py` | The loop: model → tool → result → model, with guard rails. |
| `fake_llm.py` | Deterministic offline stand-in for the model. |
| `factory.py`, `config.py` | Choose real or offline parts from environment variables. |

### Run it with a real model

Copy `.env.example` to `.env` (it is git-ignored), fill in the values, then load it:

```bash
cp .env.example .env            # edit .env
set -a; source .env; set +a
uvicorn main:app --reload
```

| Variable | Meaning |
|---|---|
| `LLM_BASE_URL` | Base URL of an OpenAI-compatible API (it must serve `/chat/completions`). |
| `LLM_API_KEY` | The key. **If it is not set, the app runs in offline mode.** |
| `LLM_MODEL` | Chat model. It must support tool calling. |
| `EMBEDDING_MODEL` | Optional. If empty, document search uses the local TF-IDF embedder. |

Any provider with an OpenAI-compatible API works, including free tiers (check the provider's
current limits) and a local [Ollama](https://ollama.com) server: use
`LLM_BASE_URL=http://localhost:11434/v1`, any non-empty `LLM_API_KEY` (Ollama ignores it), and
a model that supports tools. The commented Ollama block in `.env.example` has a starting point.

**Offline mode** (no `LLM_API_KEY`) uses a rule-based fake model and TF-IDF vectors, so the app,
the tests and CI run with no key and no network.

### Docker

```bash
docker build -t leaderboard-api .
docker run --env-file .env -p 8000:8000 leaderboard-api   # or without --env-file for offline mode
```

### Evaluation

`eval/questions.jsonl` has 18 questions: 6 about data (with the expected tools and numbers),
10 about rules (with the expected document) and 2 off-topic (the expected answer is "I don't know").
Run it offline, or with a real model when the environment variables are set:

```bash
python eval/run_eval.py
```

| Metric | What it measures | Offline result |
|---|---|---|
| Retrieval hit@3 | Expected doc is among the 3 best chunks (10 rules questions) | 10/10 = 100% |
| Retrieval hit@1 | Expected doc is the single best chunk | 8/10 = 80% |
| Rules questions answered | Not wrongly refused with "I don't know" | 9/10 = 90% |
| Tool-choice accuracy | Expected tools used, none from the wrong family (18 questions) | 18/18 = 100% |
| Data answer correctness | The answer contains the real numbers from the database | 6/6 = 100% |
| "I don't know" accuracy | Off-topic questions are refused | 2/2 = 100% |

How to read these numbers honestly:

- **Retrieval numbers are real measurements** of the TF-IDF embedder on this corpus. The two
  misses are useful: "How many entries can I request at most?" finds the right document but
  scores 0.14, just under the 0.15 threshold, so it is wrongly refused. A real embedding model
  would likely score higher; the threshold needs tuning per embedder.
- **Tool-choice, data and "I don't know" at 100% only test the plumbing.** The offline model is a
  keyword router I wrote, so it is expected to pass. These numbers say nothing about how a real
  model behaves. Real-model results have not been measured yet: run the command above with your
  own `.env`.
- The question set is small and was written by the same person who wrote the docs, so it
  probably flatters retrieval. It is a regression test (`tests/test_eval.py` runs it in CI),
  not a benchmark.

### Safety

- The API key is read only from the environment, is never logged and never appears in error messages.
- Questions are limited to 500 characters, and `/ask` is limited to 20 requests per minute per client IP (`ASK_RATE_LIMIT_PER_MINUTE`, 429 with `Retry-After`). Model API failures and timeouts return a clean 503.
- Tool arguments written by the model are untrusted: they are validated (types, `top` 1-100, name
  length, no extra keys) before any service method runs. Tools are read-only.
- If the model answers without calling any tool, the answer is discarded, because nothing grounds it.

### Known limitations

- **Prompt injection is reduced, not solved.** Player names are user input and appear in tool
  results. The system prompt says to treat tool results as data and the tools are read-only, but
  a model can still be influenced by a hostile name.
- `/ask` has no authentication. The rate limit is in memory, per IP and per process, so it slows
  abuse but does not stop a determined one; behind a proxy all clients share one IP unless the
  proxy forwards the real address.
- TF-IDF only matches shared words (with a tiny stemmer); it does not understand synonyms.
- The vector index is in memory and built on the first question after a restart. This is fine for
  a few dozen chunks, not for thousands of documents.
- Each question is independent (no chat memory), English only. The docs describe the code at the
  time of writing and must be updated when the rules change.

## Running locally

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs.

### With Docker

```bash
docker build -t leaderboard-api .
docker run -p 8000:8000 leaderboard-api
```

## Tests

```bash
python -m pytest -v
```

142 tests cover the service, the API, the assistant (RAG, tool calling, rate limit) and the database: normal flows, ranking and tie-breaks, input limits, wrong types, unknown players, SQL-injection text and index use. Each test runs against a fresh in-memory database.

GitHub Actions runs on every push and pull request: first the test suite and the offline evaluation, then a job that builds the Docker image, starts the container and checks that the API answers (including a `/ask` question).

## How this was built

I developed this project with Claude Code as an AI pair programmer. Design choices, edge cases and complexity were worked through step by step, and the full test suite runs in CI so that every change, AI-written or not, is verified before it is kept.

## Possible next steps

- Authentication so scores can only come from the game client (`/ask` already has a per-IP rate limit; the score endpoints do not).
- Caching the top list, and moving to PostgreSQL for concurrent writes at scale.
- Deployment to AWS.
