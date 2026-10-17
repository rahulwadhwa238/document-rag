
from typing import Any
from typing import Protocol
import numpy as np

class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...

class LocalIndex:
    def __init__(self, embedding_service: EmbeddingProvider):
        self.embedding_service = embedding_service
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty(
            (0, 384),
            dtype=np.float32,
        )

    def add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return

        texts = [chunk["text"] for chunk in chunks]
        new_embeddings = self.embedding_service.embed_texts(texts)

        if self.embeddings.shape[0] == 0:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack(
                [self.embeddings, new_embeddings]
            )

        self.chunks.extend(dict(chunk) for chunk in chunks)

    def search(
        self,
        query: str,
        space_id: str,
        top_k: int = 3,
        min_score: float = 0.30,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embedding = self.embedding_service.embed_query(query)

        permitted_indices = [
            index
            for index, chunk in enumerate(self.chunks)
            if chunk["space_id"] == space_id
        ]

        if not permitted_indices:
            return []

        permitted_embeddings = self.embeddings[permitted_indices]
        scores = permitted_embeddings @ query_embedding
        ranked_indices = np.argsort(scores)[::-1]

        results = []

        for ranked_index in ranked_indices:
            score = float(scores[ranked_index])

            if score < min_score:
                break

            original_index = permitted_indices[int(ranked_index)]
            result = dict(self.chunks[original_index])
            result["score"] = score
            results.append(result)

            if len(results) >= top_k:
                break

        return results