"""Retrieval part of RAG: chunk documents, index the chunks, find the closest ones."""

import heapq
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from embeddings import Embedder

DEFAULT_MAX_CHARS = 600
DEFAULT_OVERLAP = 100

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_WHITESPACE = re.compile(r"\s")


@dataclass(frozen=True)
class Chunk:
    source: str  # file name, e.g. "ranking-and-ties.md"
    heading: str  # "Leaderboard ranking > How ties are ranked"
    text: str

    @property
    def embedding_text(self) -> str:
        # The heading is part of the meaning, so it is embedded together with the body.
        return f"{self.heading}\n{self.text}" if self.heading else self.text


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, -1..1


def chunk_markdown(
    text: str,
    source: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Split markdown by heading first, then split long sections by size with overlap."""
    if max_chars <= 0 or not 0 <= overlap < max_chars:
        raise ValueError("need max_chars > 0 and 0 <= overlap < max_chars")

    chunks = []
    for heading, body in _split_sections(text):
        body = body.strip()
        if not body:  # a heading with nothing under it
            continue
        for piece in _split_with_overlap(body, max_chars, overlap):
            chunks.append(Chunk(source=source, heading=heading, text=piece))
    return chunks


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs. Lines inside code fences are never headings."""
    sections: list[tuple[str, str]] = []
    path: list[tuple[int, str]] = []  # stack of (level, title)
    heading = ""
    body: list[str] = []
    in_fence = False

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            sections.append((heading, "\n".join(body)))
            body = []
            level = len(match.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, match.group(2)))
            heading = " > ".join(title for _, title in path)
        else:
            body.append(line)

    sections.append((heading, "\n".join(body)))
    return sections


def _split_with_overlap(text: str, max_chars: int, overlap: int) -> list[str]:
    """Cut at word boundaries; each piece repeats the last `overlap` chars of the previous."""
    if len(text) <= max_chars:
        return [text]

    pieces = []
    start = 0
    while True:
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if cut > start + overlap:  # only cut early if we still make progress
                end = cut
        pieces.append(text[start:end].strip())
        if end >= len(text):
            return pieces
        # Step back by `overlap`, then move forward to the next word start.
        start = end - overlap
        space = _WHITESPACE.search(text, start)
        start = space.end() if space and space.end() < end else end


def load_chunks(docs_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), path.name))
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class VectorIndex:
    """In-memory vector store: brute-force search is fine for a few dozen chunks."""

    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self._items = list(zip(chunks, vectors))

    def search(self, query_vector: list[float], k: int) -> list[Hit]:
        """Top-k by cosine similarity, best first. O(n log k) with a size-k heap."""
        scored = (Hit(chunk, cosine_similarity(query_vector, vector)) for chunk, vector in self._items)
        return heapq.nlargest(k, scored, key=lambda hit: hit.score)


class Retriever:
    """Builds the index on first use (so importing the app never needs the network)."""

    def __init__(self, embedder: Embedder, chunks: list[Chunk]):
        self._embedder = embedder
        self._chunks = chunks
        self._index: VectorIndex | None = None
        self._lock = threading.Lock()

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not query.strip() or not self._chunks:
            return []
        index = self._get_index()
        return index.search(self._embedder.embed_query(query), k)

    def _get_index(self) -> VectorIndex:
        with self._lock:
            if self._index is None:
                vectors = self._embedder.embed_documents([c.embedding_text for c in self._chunks])
                self._index = VectorIndex(self._chunks, vectors)
            return self._index
