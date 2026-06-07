import os
import shutil
import tempfile
from typing import List, Tuple
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, HnswConfigDiff
from .base import VectorDB

COLLECTION = "benchmark"
BATCH_SIZE = 1000


class QdrantDB(VectorDB):
    def __init__(self, host: str = "localhost", port: int = 6333):
        self.client = QdrantClient(host=host, port=port)
        self.host = host
        self.port = port

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        dim = vectors.shape[1]
        # Видалити якщо існує
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)

        self.client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(m=32, ef_construct=200),
        )

        # Batch upsert
        for i in range(0, len(ids), BATCH_SIZE):
            points = [
                PointStruct(id=idx, vector=vectors[i + j].tolist(), payload={"doc_id": ids[i + j]})
                for j, idx in enumerate(range(i, min(i + BATCH_SIZE, len(ids))))
            ]
            self.client.upsert(collection_name=COLLECTION, points=points)

        # Зачекати поки індекс побудується
        self.client.update_collection(
            collection_name=COLLECTION,
            hnsw_config=HnswConfigDiff(ef_construct=200),
        )
        # Store id->doc_id mapping
        self._ids = list(ids)

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        results = self.client.query_points(
            collection_name=COLLECTION,
            query=query_vec.tolist(),
            limit=top_k,
            with_payload=True,
        ).points
        return [(hit.payload["doc_id"], hit.score) for hit in results]

    def disk_size_mb(self) -> float:
        info = self.client.get_collection(COLLECTION)
        # Qdrant не дає disk size напряму через API, оцінюємо через points_count * dim * 4
        segments = info.segments_count or 1
        points = info.points_count or 0
        dim = info.config.params.vectors.size if info.config.params.vectors else 384
        # Наближена оцінка: vectors + HNSW graph
        return (points * dim * 4 + points * 32 * 4 * 2) / (1024 * 1024)

    def cleanup(self) -> None:
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
