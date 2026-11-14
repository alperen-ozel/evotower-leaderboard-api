"""Wiring: choose real or offline parts from the settings and assemble the assistant."""

from assistant import Assistant
from config import Settings
from embeddings import build_embedder
from fake_llm import OfflineLLM
from llm import OpenAICompatibleChat
from rag import Retriever, load_chunks
from service import LeaderboardService


def build_assistant(service: LeaderboardService, settings: Settings | None = None) -> Assistant:
    settings = settings or Settings.from_env()
    llm = OfflineLLM() if settings.offline else OpenAICompatibleChat(settings)
    embedder = build_embedder(settings)
    min_similarity = (
        settings.min_similarity if settings.min_similarity is not None else embedder.default_min_similarity
    )
    return Assistant(
        llm=llm,
        service=service,
        retriever=Retriever(embedder, load_chunks(settings.docs_dir)),
        min_similarity=min_similarity,
        top_k=settings.top_k,
    )
