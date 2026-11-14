"""Settings for the assistant, read from environment variables only.

Nothing secret lives in the code or the repository: the API key comes from the
environment (see .env.example for the variable names).
"""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None  # None means "offline mode"
    model: str = "gpt-4o-mini"
    embedding_model: str | None = None  # None means "use the local TF-IDF embedder"
    timeout_seconds: float = 20.0
    docs_dir: str = "docs"
    top_k: int = 3
    min_similarity: float | None = None  # None means "use the embedder's default"
    ask_rate_limit_per_minute: int = 20  # per client IP; 0 disables the limit

    # Custom repr: the API key must never appear in logs or tracebacks.
    def __repr__(self) -> str:
        return (
            f"Settings(base_url={self.base_url!r}, model={self.model!r}, "
            f"embedding_model={self.embedding_model!r}, offline={self.offline})"
        )

    @property
    def offline(self) -> bool:
        return not self.api_key

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        min_similarity = env.get("RAG_MIN_SIMILARITY")
        return cls(
            base_url=env.get("LLM_BASE_URL", cls.base_url).rstrip("/"),
            api_key=env.get("LLM_API_KEY") or None,
            model=env.get("LLM_MODEL", cls.model),
            embedding_model=env.get("EMBEDDING_MODEL") or None,
            timeout_seconds=float(env.get("LLM_TIMEOUT_SECONDS", cls.timeout_seconds)),
            docs_dir=env.get("DOCS_DIR", cls.docs_dir),
            top_k=int(env.get("RAG_TOP_K", cls.top_k)),
            min_similarity=float(min_similarity) if min_similarity else None,
            ask_rate_limit_per_minute=int(env.get("ASK_RATE_LIMIT_PER_MINUTE", cls.ask_rate_limit_per_minute)),
        )
