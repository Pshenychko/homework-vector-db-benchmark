import os
from typing import List, Tuple
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from .base import VectorDB

BATCH_SIZE = 5000


class PgvectorDB(VectorDB):
    def __init__(self, host="localhost", port=5432, user="bench", password="bench", dbname="bench"):
        self.conninfo = f"host={host} port={port} user={user} password={password} dbname={dbname}"
        self.conn = None
        self.dim = None

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        self.dim = vectors.shape[1]
        self.conn = psycopg.connect(self.conninfo)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute("DROP TABLE IF EXISTS items")
        self.conn.execute(f"""
            CREATE TABLE items (
                id TEXT PRIMARY KEY,
                embedding vector({self.dim})
            )
        """)
        self.conn.commit()

        # Batch insert
        with self.conn.cursor() as cur:
            with cur.copy("COPY items (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["text", "vector"])
                for i in range(len(ids)):
                    copy.write_row((ids[i], vectors[i]))
        self.conn.commit()

        # Create HNSW index
        self.conn.execute("""
            CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops)
            WITH (m = 32, ef_construction = 200)
        """)
        self.conn.commit()
        # Set ef_search
        self.conn.execute("SET hnsw.ef_search = 128")

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        result = self.conn.execute(
            "SELECT id, 1 - (embedding <=> %s::vector) AS score FROM items ORDER BY embedding <=> %s::vector LIMIT %s",
            (query_vec.tolist(), query_vec.tolist(), top_k)
        ).fetchall()
        return [(row[0], float(row[1])) for row in result]

    def disk_size_mb(self) -> float:
        row = self.conn.execute(
            "SELECT pg_total_relation_size('items') + COALESCE(pg_indexes_size('items'), 0)"
        ).fetchone()
        return row[0] / (1024 * 1024) if row else 0.0

    def cleanup(self) -> None:
        if self.conn:
            self.conn.execute("DROP TABLE IF EXISTS items")
            self.conn.commit()
            self.conn.close()
