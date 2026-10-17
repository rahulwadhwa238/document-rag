
from app.retrieval.embedding_service import EmbeddingService


def test_embedding_service_returns_normalized_vectors():
    service = EmbeddingService()

    vectors = service.embed_texts([
        "Redis is used for caching.",
        "PostgreSQL stores relational data.",
    ])

    assert vectors.shape == (2, 384)

    for vector in vectors:
        assert abs(float((vector**2).sum()) - 1.0) < 1e-5
