from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np


class VectorDB(ABC):
    """Спільний інтерфейс для FAISS / Qdrant / Chroma / pgvector."""

    @abstractmethod
    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        """Побудувати індекс з векторів."""

    @abstractmethod
    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Знайти top-K найближчих векторів."""

    @abstractmethod
    def disk_size_mb(self) -> float:
        """Розмір індексу на диску в MB."""

    def cleanup(self) -> None:
        pass
