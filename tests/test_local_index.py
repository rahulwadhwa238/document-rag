
import numpy as np
from app.retrieval.local_index import LocalIndex


class FakeEmbeddingService:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = {
            "Redis is used for caching.": [1.0, 0.0],
            "PostgreSQL stores relational data.": [0.0, 1.0],
        }
        return np.array([vectors[text] for text in texts])

    def embed_query(self, query: str) -> np.ndarray:
        if query == "How is caching handled?":
            return np.array([1.0, 0.0])
        raise ValueError("Unexpected test query")


def make_chunk(chunk_id: str, space_id: str, text: str) -> dict:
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


def test_index_embeds_chunks_and_searches_by_similarity():
    index = LocalIndex(FakeEmbeddingService())
    index.add_chunks([
        make_chunk("redis", "space_a", "Redis is used for caching."),
        make_chunk("postgres", "space_a", "PostgreSQL stores relational data."),
    ])

    results = index.search(
        query="How is caching handled?",
        space_id="space_a",
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "redis"
    assert results[0]["score"] == 1.0


def test_index_does_not_return_chunks_from_other_spaces():
    index = LocalIndex(FakeEmbeddingService())
    index.add_chunks([
        make_chunk("redis_a", "space_a", "Redis is used for caching."),
        make_chunk("postgres_b", "space_b", "PostgreSQL stores relational data."),
    ])

    results = index.search(
        query="How is caching handled?",
        space_id="space_b",
        min_score=0.0,
    )

    assert results
    assert all(result["space_id"] == "space_b" for result in results)


def test_empty_index_returns_no_results():
    index = LocalIndex(FakeEmbeddingService())

    results = index.search(
        query="How is caching handled?",
        space_id="space_a",
    )

    assert results == []
