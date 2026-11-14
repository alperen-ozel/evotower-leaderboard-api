"""Turn text into vectors, so that similar meaning means similar direction.

Two interchangeable embedders:
- OpenAICompatibleEmbedder calls a real /embeddings API.
- TfidfEmbedder runs locally with no network (offline mode, tests, CI).
"""

import math
import re
from collections import Counter
from typing import Protocol

import httpx

from config import Settings
from llm import LLMError, post_json


class Embedder(Protocol):
    # Cosine scores are not comparable between embedders, so each one
    # suggests its own "relevant enough" threshold.
    default_min_similarity: float

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OpenAICompatibleEmbedder:
    default_min_similarity = 0.30

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self._settings = settings
        self._client = client or httpx.Client(timeout=settings.timeout_seconds)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = post_json(
            self._client,
            f"{self._settings.base_url}/embeddings",
            self._settings.api_key,
            {"model": self._settings.embedding_model, "input": texts},
        )
        try:
            items = sorted(data["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in items]
        except (KeyError, TypeError) as error:
            raise LLMError("Unexpected response shape from the embeddings API") from error
        if len(vectors) != len(texts):
            raise LLMError("The embeddings API returned the wrong number of vectors")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its me my "
    "of on or so that the their then there this to was what when where which who why "
    "will with you your".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords, with a very small stemmer.

    The stemmer only cuts common endings so that "ties", "tied" style variants and
    "scores"/"score" meet in the middle. It is crude on purpose: no extra library.
    """
    return [_stem(word) for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith("ss"):
                return word
            stem = word[: -len(suffix)]
            # "boxes" -> "box" but "scores" -> "score" (plain "s" is cut instead).
            if suffix == "es" and not stem.endswith(("s", "x", "z", "ch", "sh")):
                continue
            if suffix in ("ing", "ed") and len(stem) >= 4 and stem[-1] == stem[-2]:
                stem = stem[:-1]  # "submitted" -> "submitt" -> "submit"
            return stem
    return word


class TfidfEmbedder:
    """Classic TF-IDF vectors, fitted on the documents it embeds.

    tf  = how often a word appears in the text
    idf = log(how rare the word is across all documents): rare words matter more
    """

    default_min_similarity = 0.15

    def __init__(self):
        self._position: dict[str, int] = {}
        self._idf: dict[str, float] = {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        tokenized = [tokenize(text) for text in texts]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized:
            document_frequency.update(set(tokens))

        n = len(texts)
        self._position = {word: i for i, word in enumerate(sorted(document_frequency))}
        self._idf = {
            word: math.log((1 + n) / (1 + count)) + 1 for word, count in document_frequency.items()
        }
        return [self._vector(tokens) for tokens in tokenized]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(tokenize(text))

    def _vector(self, tokens: list[str]) -> list[float]:
        vector = [0.0] * len(self._position)
        for word, count in Counter(tokens).items():
            position = self._position.get(word)
            if position is not None:  # words never seen in the documents carry no signal
                vector[position] = count * self._idf[word]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


def build_embedder(settings: Settings) -> Embedder:
    if settings.offline or not settings.embedding_model:
        return TfidfEmbedder()
    return OpenAICompatibleEmbedder(settings)
