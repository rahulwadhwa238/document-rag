
import numpy as np
import pytest

from app.retrieval.index_storage import IndexStorage


def test_save_and_load_index(tmp_path):
    storage = IndexStorage(str(tmp_path))

    chunks = [
        {
            "chunk_id": "chunk_1",
            "space_id": "space_a",
            "document_id": "doc_1",
            "text": "Redis is used for caching.",
            "page_number": 2,
            "line_start": 3,
            "line_end": 5,
        }
    ]

    embeddings = np.array([[1.0, 0.0]], dtype=np.float32)

    storage.save(chunks, embeddings)
    loaded_chunks, loaded_embeddings = storage.load()

    assert loaded_chunks == chunks
    np.testing.assert_array_equal(loaded_embeddings, embeddings)


def test_load_missing_index_returns_empty_data(tmp_path):
    storage = IndexStorage(str(tmp_path))

    chunks, embeddings = storage.load()

    assert chunks == []
    assert embeddings.shape == (0, 384)


def test_save_rejects_mismatched_counts(tmp_path):
    storage = IndexStorage(str(tmp_path))

    with pytest.raises(ValueError, match="Chunk count"):
        storage.save(
            [{"chunk_id": "chunk_1"}],
            np.empty((0, 384), dtype=np.float32),
        )
