
from typing import Protocol
import numpy as np


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...


class SemanticRetriever:
    def __init__(self, embedding_service: EmbeddingProvider):
        self.embedding_service = embedding_service

    def search(
        self,
        query: str,
        chunks: list[dict],
        space_id: str,
        top_k: int = 3,
        min_score: float = 0.30
    ) -> list[dict]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        permitted_chunks = [
            chunk for chunk in chunks
            if chunk["space_id"] == space_id
        ]

        if not permitted_chunks:
            return []

        chunk_texts = [chunk["text"] for chunk in permitted_chunks]
        chunk_embeddings = self.embedding_service.embed_texts(chunk_texts)
        query_embedding = self.embedding_service.embed_query(query)

        scores = chunk_embeddings @ query_embedding
        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for index in ranked_indices:
            score = float(scores[index])
            
            if score < min_score:
                break

            result = dict(permitted_chunks[int(index)])
            result["score"] = float(scores[index])
            results.append(result)

            if len(results) >= top_k:
                break

        return results
