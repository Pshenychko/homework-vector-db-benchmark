import os
import tempfile
from typing import List, Tuple
import numpy as np
import faiss
from .base import VectorDB


class FaissFlat(VectorDB):
    def __init__(self):
        self.index_obj = None
        self.ids_map: List[str] = []
        self._tmp_path = os.path.join(tempfile.gettempdir(), "faiss_flat.index")

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        dim = vectors.shape[1]
        self.index_obj = faiss.IndexFlatIP(dim)
        self.index_obj.add(vectors)
        self.ids_map = list(ids)
        faiss.write_index(self.index_obj, self._tmp_path)

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        q = query_vec.reshape(1, -1)
        scores, indices = self.index_obj.search(q, top_k)
        return [(self.ids_map[i], float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]

    def disk_size_mb(self) -> float:
        if os.path.exists(self._tmp_path):
            return os.path.getsize(self._tmp_path) / (1024 * 1024)
        return 0.0

    def cleanup(self) -> None:
        if os.path.exists(self._tmp_path):
            os.remove(self._tmp_path)
