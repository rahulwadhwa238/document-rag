
import numpy as np

from app.retrieval.retriever import SemanticRetriever


class FakeEmbeddingService:
    """Deterministic embeddings for fast, offline tests."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = {
            "Redis is used for caching.": [1.0, 0.0],
            "PostgreSQL stores relational data.": [0.0, 1.0],
            "Redis improves response time.": [0.9, 0.1],
        }
        return np.array([vectors[text] for text in texts])

    def embed_query(self, query: str) -> np.ndarray:
        if query == "How is caching handled?":
            return np.array([1.0, 0.0])
        raise ValueError("Unexpected test query")


def make_chunk(
    chunk_id: str,
    space_id: str,
    text: str,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "space_id": space_id,
        "document_id": "doc_1",
        "document_name": "design.pdf",
        "page_number": 1,
        "line_start": 1,
        "line_end": 3,
        "text": text,
    }


def test_search_ranks_relevant_chunks_first():
    chunks = [
        make_chunk("chunk_1", "space_a", "Redis is used for caching."),
        make_chunk(
            "chunk_2",
            "space_a",
            "PostgreSQL stores relational data.",
        ),
        make_chunk(
            "chunk_3",
            "space_a",
            "Redis improves response time.",
        ),
    ]

    retriever = SemanticRetriever(FakeEmbeddingService())

    results = retriever.search(
        query="How is caching handled?",
        chunks=chunks,
        space_id="space_a",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk_1"
    assert results[0]["score"] == 1.0
    assert all("page_number" in result for result in results)


def test_search_never_returns_another_space():
    chunks = [
        make_chunk("allowed", "space_a", "Redis is used for caching."),
        make_chunk("private", "space_b", "Redis improves response time."),
    ]

    retriever = SemanticRetriever(FakeEmbeddingService())

    results = retriever.search(
        query="How is caching handled?",
        chunks=chunks,
        space_id="space_a",
    )

    assert results
    assert all(result["space_id"] == "space_a" for result in results)


def test_search_returns_empty_for_unknown_space():
    chunks = [
        make_chunk("chunk_1", "space_a", "Redis is used for caching."),
    ]

    retriever = SemanticRetriever(FakeEmbeddingService())

    results = retriever.search(
        query="How is caching handled?",
        chunks=chunks,
        space_id="space_unknown",
    )

    assert results == []


def test_search_filters_results_below_minimum_score():
    chunks = [
        make_chunk(
            "chunk_1",
            "space_a",
            "Redis is used for caching.",
        ),
    ]

    retriever = SemanticRetriever(FakeEmbeddingService())

    results = retriever.search(
        query="How is caching handled?",
        chunks=chunks,
        space_id="space_a",
        min_score=1.1,
    )

    assert results == []
