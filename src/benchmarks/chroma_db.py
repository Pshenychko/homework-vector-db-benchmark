import os
import shutil
from typing import List, Tuple
import numpy as np
import chromadb
from .base import VectorDB

COLLECTION = "benchmark"
BATCH_SIZE = 5000


class ChromaDB(VectorDB):
    def __init__(self, persist_dir: str = "./data/chroma_db"):
        self.persist_dir = persist_dir
        self.client = None
        self.collection = None

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        if os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine", "hnsw:M": 32, "hnsw:construction_ef": 200}
        )
        # Batch add
        for i in range(0, len(ids), BATCH_SIZE):
            end = min(i + BATCH_SIZE, len(ids))
            self.collection.add(
                ids=ids[i:end],
                embeddings=vectors[i:end].tolist(),
            )

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        results = self.collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=top_k,
        )
        ids_list = results["ids"][0]
        distances = results["distances"][0]
        # Chroma cosine returns distance, convert to similarity
        return [(doc_id, 1.0 - dist) for doc_id, dist in zip(ids_list, distances)]

    def disk_size_mb(self) -> float:
        total = 0
        for dirpath, _, filenames in os.walk(self.persist_dir):
            for f in filenames:
                total += os.path.getsize(os.path.join(dirpath, f))
        return total / (1024 * 1024)

    def cleanup(self) -> None:
        if os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir)
