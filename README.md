# Homework: Vector DB Benchmark

Порівняльний бенчмарк 5 векторних баз даних на датасеті BeIR/quora (~523K документів, 384d embeddings).

## Налаштування

- **Датасет:** BeIR/quora — 522 931 документ, 10 000 тестових queries з ground truth
- **Embedding model:** BAAI/bge-small-en-v1.5 (384 dimensions, L2-normalized)
- **Hardware:** MacBook (Apple Silicon), Docker для Qdrant та pgvector

## Vector DBs

| # | База | Тип |
|---|------|-----|
| 1 | FAISS Flat | baseline (exact search) |
| 2 | FAISS HNSW | approximate (M=32, ef_construction=200, ef_search=128) |
| 3 | Qdrant | Docker (HNSW, M=32, ef_construct=200) |
| 4 | Chroma | embedded persistent (HNSW, M=32, ef_construction=200) |
| 5 | pgvector | Postgres + HNSW через Docker (m=32, ef_construction=200) |

## Результати

| DB | Recall@10 | MRR@10 | Latency P50 (ms) | Latency P95 (ms) | Latency P99 (ms) | Disk (MB) | Index Time (s) |
|---|---|---|---|---|---|---|---|
| FAISS Flat | 0.9586 | 0.8802 | 3.695 | 3.890 | 4.056 | 766.0 | 0.38 |
| FAISS HNSW | 0.9584 | 0.8803 | 0.527 | 0.716 | 0.785 | 901.7 | 51.03 |
| Qdrant | 0.9586 | 0.8804 | 4.099 | 5.101 | 5.567 | 893.7 | 107.16 |
| Chroma | 0.9583 | 0.8800 | 1.674 | 3.259 | 4.317 | 998.0 | 170.94 |
| pgvector | 0.9582 | 0.8798 | 9.105 | 16.533 | 23.923 | 2956.9 | 2505.29 |

## Графіки

### Pareto Frontier: Recall@10 vs Query Latency (P50)

![Pareto Frontier](results/pareto_frontier.png)

### Latency Distribution: P50 / P95 / P99

![Latency Distribution](results/latency_distribution.png)

### Disk Size

![Disk Size](results/disk_size_chart.png)

## Як запустити

```bash
# 1. Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Docker (Qdrant + Postgres)
docker compose up -d

# 3. Завантажити датасет
python src/load_data.py

# 4. Згенерувати embeddings
python src/embed.py

# 5. Запустити бенчмарк
python src/runner.py --output results/results.csv

# 6. Згенерувати графіки
python src/plot.py --input results/results.csv --output results/

# 7. Зупинити Docker
docker compose down
```

## Структура проекту

```
homework-vector-db-benchmark/
├── README.md
├── requirements.txt
├── docker-compose.yml
├── .env.example
├── data/                        # датасет (не комітити)
├── src/
│   ├── load_data.py             # завантаження BeIR/quora
│   ├── embed.py                 # embedding + cache (.npy)
│   ├── benchmarks/
│   │   ├── base.py              # абстрактний VectorDB interface
│   │   ├── faiss_flat.py
│   │   ├── faiss_hnsw.py
│   │   ├── qdrant_db.py
│   │   ├── chroma_db.py
│   │   └── pgvector_db.py
│   ├── metrics.py
│   ├── runner.py
│   └── plot.py
└── results/
    ├── results.csv
    ├── pareto_frontier.png
    ├── latency_distribution.png
    └── disk_size_chart.png
```
