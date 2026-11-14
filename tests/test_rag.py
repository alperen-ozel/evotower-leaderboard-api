import pytest

from embeddings import TfidfEmbedder, tokenize
from rag import Retriever, VectorIndex, chunk_markdown, cosine_similarity, load_chunks

DOC = """# Title

Intro text.

## First

Body one.

### Nested

Body nested.

## Second

Body two.
"""


# ---------- chunking ----------


def test_chunks_follow_markdown_headings_and_keep_the_heading_path():
    chunks = chunk_markdown(DOC, "doc.md")

    assert [(c.heading, c.text) for c in chunks] == [
        ("Title", "Intro text."),
        ("Title > First", "Body one."),
        ("Title > First > Nested", "Body nested."),
        ("Title > Second", "Body two."),
    ]
    assert all(c.source == "doc.md" for c in chunks)


@pytest.mark.parametrize("text", ["", "   \n\n  ", "# Only a heading", "# A\n## B\n"])
def test_empty_or_bodyless_input_gives_no_chunks(text):
    assert chunk_markdown(text, "doc.md") == []


def test_text_before_the_first_heading_is_kept():
    chunks = chunk_markdown("Loose text.\n\n# H\n\nBody.", "doc.md")

    assert [(c.heading, c.text) for c in chunks] == [("", "Loose text."), ("H", "Body.")]


def test_hash_lines_inside_code_fences_are_not_headings():
    text = "# Title\n\n```\n# not a heading\n```\n"

    chunks = chunk_markdown(text, "doc.md")

    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].text


def test_long_section_is_split_by_size_with_overlap():
    words = [f"w{i}" for i in range(120)]
    text = "# T\n\n" + " ".join(words)

    chunks = chunk_markdown(text, "doc.md", max_chars=100, overlap=30)

    assert len(chunks) > 2
    assert all(len(c.text) <= 100 for c in chunks)
    assert all(c.heading == "T" for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        # The start of the next chunk repeats the end of the previous one.
        first_words = current.text.split()[:2]
        assert " ".join(first_words) in previous.text
    # Nothing is lost: every word still appears in at least one chunk.
    covered = {word for c in chunks for word in c.text.split()}
    assert covered == set(words)


def test_short_section_is_not_split():
    assert len(chunk_markdown("# T\n\nshort", "doc.md", max_chars=100, overlap=30)) == 1


@pytest.mark.parametrize("max_chars,overlap", [(0, 0), (10, 10), (10, 20), (10, -1)])
def test_invalid_chunk_settings_are_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_markdown("# T\n\nbody", "doc.md", max_chars=max_chars, overlap=overlap)


# ---------- embeddings and vector search ----------


def test_tokenizer_lowercases_drops_stopwords_and_stems():
    assert tokenize("The Scores were SUBMITTED, and ranked!") == ["score", "were", "submit", "rank"]
    assert tokenize("ties") == tokenize("tie")


def test_cosine_similarity_basics():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 0]) == 0.0  # zero vector: no direction, no similarity


def test_vector_index_returns_top_k_best_first():
    chunks = chunk_markdown("# A\n\na\n\n# B\n\nb\n\n# C\n\nc", "doc.md")
    index = VectorIndex(chunks, [[1, 0], [0.6, 0.8], [0, 1]])

    hits = index.search([1, 0], k=2)

    assert [hit.chunk.heading for hit in hits] == ["A", "B"]
    assert hits[0].score > hits[1].score


def test_unknown_words_give_zero_similarity():
    embedder = TfidfEmbedder()
    (doc_vector,) = embedder.embed_documents(["ties are ranked by time"])

    assert cosine_similarity(embedder.embed_query("zzz qqq"), doc_vector) == 0.0


# ---------- retrieval over the real docs ----------


@pytest.fixture(scope="module")
def retriever():
    return Retriever(TfidfEmbedder(), load_chunks("docs"))


@pytest.mark.parametrize(
    "question,expected_source",
    [
        ("How are ties ranked?", "ranking-and-ties.md"),
        ("Can I submit a negative score?", "scoring-rules.md"),
        ("Is my best or latest score shown?", "ranking-and-ties.md"),
        ("What does status 422 mean?", "api-reference.md"),
        ("Is there a weekly leaderboard?", "limits-and-faq.md"),
    ],
)
def test_rules_question_retrieves_the_right_document(retriever, question, expected_source):
    hits = retriever.search(question, k=3)

    assert expected_source in [hit.chunk.source for hit in hits]
    assert hits[0].chunk.source == expected_source


def test_irrelevant_question_scores_below_the_default_threshold(retriever):
    hits = retriever.search("What is the capital of France?", k=3)

    assert all(hit.score < TfidfEmbedder.default_min_similarity for hit in hits)


def test_blank_query_returns_nothing(retriever):
    assert retriever.search("   ", k=3) == []
