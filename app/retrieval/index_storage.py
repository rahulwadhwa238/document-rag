
import json
from pathlib import Path

import numpy as np


class IndexStorage:
    def __init__(self, index_dir: str = "data/index"):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.chunks_path = self.index_dir / "chunks.json"
        self.embeddings_path = self.index_dir / "embeddings.npy"

    def save(
        self,
        chunks: list[dict],
        embeddings: np.ndarray,
    ) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                "Chunk count must match embedding count"
            )

        with self.chunks_path.open("w", encoding="utf-8") as file:
            json.dump(chunks, file, ensure_ascii=False, indent=2)

        np.save(self.embeddings_path, embeddings)

    def load(self) -> tuple[list[dict], np.ndarray]:
        if not self.chunks_path.exists() or not self.embeddings_path.exists():
            return [], np.empty((0, 384), dtype=np.float32)

        with self.chunks_path.open("r", encoding="utf-8") as file:
            chunks = json.load(file)

        embeddings = np.load(
            self.embeddings_path,
            allow_pickle=False,
        )

        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                "Stored chunk count does not match embedding count"
            )

        return chunks, embeddings
