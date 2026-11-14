from dataclasses import asdict
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, StrictInt, StringConstraints

from config import Settings
from factory import build_assistant
from llm import LLMError
from ratelimit import RateLimiter
from repository import ScoreRepository
from service import LeaderboardService

app = FastAPI(title="Game Leaderboard API")

repository = ScoreRepository()
service = LeaderboardService(repository)
# Cheap to build: the docs index and the model client only do work on the first question.
_settings = Settings.from_env()
assistant = build_assistant(service, _settings)
# /ask costs model quota, so it is limited per client IP. Behind a reverse proxy every
# request shares the proxy's IP: configure the proxy to limit instead, or forward the real IP.
ask_limiter = RateLimiter(_settings.ask_rate_limit_per_minute)


class ScoreIn(BaseModel):
    player_name: str
    score: StrictInt  # rejects True/False and numeric strings


class AskIn(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class SourceOut(BaseModel):
    id: int
    source: str
    heading: str
    text: str
    score: float


class AskOut(BaseModel):
    answer: str
    sources: list[SourceOut]
    tools_used: list[str]


@app.get("/")
def read_root():
    return {"message": "Leaderboard API is running"}


@app.post("/scores", status_code=201)
def create_score(body: ScoreIn):
    try:
        return service.submit_score(body.player_name, body.score)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/leaderboard")
def get_leaderboard(top: int = Query(10, ge=1, le=100)):
    return service.get_leaderboard(top)


@app.get("/players/{name}")
def get_player(name: str):
    try:
        return service.get_player(name)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error))


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn, request: Request):
    retry_after = ask_limiter.check(request.client.host if request.client else "unknown")
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many questions. Please slow down.",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
    try:
        return asdict(assistant.ask(body.question))
    except LLMError:
        # llm.py already logged the cause (status code only, never the prompt or the key).
        raise HTTPException(status_code=503, detail="The language model is unavailable. Please try again later.")
