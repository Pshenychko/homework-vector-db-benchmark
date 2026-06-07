"""Benchmark runner для всіх vector DBs."""
import argparse
import json
import sys
import time
import csv
import numpy as np
from pathlib import Path

# Ensure src/ is in path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import recall_at_k, mrr_at_k
# Lazy imports to avoid missing optional dependencies
def _get_db_configs():
    configs = {}
    try:
        from benchmarks.faiss_flat import FaissFlat
        configs["faiss_flat"] = ("FAISS Flat", lambda: FaissFlat())
    except ImportError as e:
        print(f"Skip faiss_flat: {e}")
    try:
        from benchmarks.faiss_hnsw import FaissHNSW
        configs["faiss_hnsw"] = ("FAISS HNSW", lambda: FaissHNSW())
    except ImportError as e:
        print(f"Skip faiss_hnsw: {e}")
    try:
        from benchmarks.qdrant_db import QdrantDB
        configs["qdrant"] = ("Qdrant", lambda: QdrantDB())
    except ImportError as e:
        print(f"Skip qdrant: {e}")
    try:
        from benchmarks.chroma_db import ChromaDB
        configs["chroma"] = ("Chroma", lambda: ChromaDB())
    except ImportError as e:
        print(f"Skip chroma: {e}")
    try:
        from benchmarks.pgvector_db import PgvectorDB
        configs["pgvector"] = ("pgvector", lambda: PgvectorDB())
    except ImportError as e:
        print(f"Skip pgvector: {e}")
    return configs

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

WARMUP_QUERIES = 50
NUM_REPEATS = 3
TOP_K = 10


def load_qrels(path: Path):
    qrels = {}
    with open(path) as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and int(parts[2]) > 0:
                qrels.setdefault(parts[0], set()).add(parts[1])
    return qrels


def benchmark_db(db, name, doc_vectors, doc_ids, query_vectors, query_ids, qrels):
    print(f"\n{'='*60}")
    print(f"  Benchmarking: {name}")
    print(f"{'='*60}")

    # INDEX
    print("  Indexing...")
    t0 = time.perf_counter()
    db.index(doc_vectors, ids=doc_ids)
    index_time = time.perf_counter() - t0
    print(f"  Index time: {index_time:.2f}s")

    # WARMUP
    print(f"  Warmup ({WARMUP_QUERIES} queries)...")
    for q_vec in query_vectors[:WARMUP_QUERIES]:
        db.search(q_vec, top_k=TOP_K)

    # MEASURED QUERIES
    print(f"  Measuring ({len(query_vectors)} queries x {NUM_REPEATS} repeats)...")
    all_latencies = []
    recalls = []
    mrrs = []

    for repeat in range(NUM_REPEATS):
        latencies = []
        for q_vec, q_id in zip(query_vectors, query_ids):
            t0 = time.perf_counter()
            results = db.search(q_vec, top_k=TOP_K)
            latencies.append((time.perf_counter() - t0) * 1000)

            if repeat == 0:
                retrieved_ids = [doc_id for doc_id, _ in results]
                relevant = qrels.get(q_id, set())
                recalls.append(recall_at_k(retrieved_ids, relevant, TOP_K))
                mrrs.append(mrr_at_k(retrieved_ids, relevant, TOP_K))
        all_latencies.append(latencies)
        print(f"    Repeat {repeat+1}/{NUM_REPEATS} done")

    latencies_arr = np.median(np.array(all_latencies), axis=0)
    disk = db.disk_size_mb()

    result = {
        "db_name": name,
        "index_time_sec": round(index_time, 2),
        "disk_mb": round(disk, 1),
        "latency_p50_ms": round(float(np.percentile(latencies_arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_arr, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(latencies_arr, 99)), 3),
        "recall_at_10": round(float(np.mean(recalls)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "num_queries": len(query_vectors),
    }

    print(f"\n  Results for {name}:")
    for k, v in result.items():
        if k != "db_name":
            print(f"    {k}: {v}")

    db.cleanup()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/results.csv")
    parser.add_argument("--dbs", nargs="*", default=["faiss_flat", "faiss_hnsw", "qdrant", "chroma", "pgvector"])
    args = parser.parse_args()

    # Load data
    print("Loading embeddings...")
    doc_vectors = np.load(DATA_DIR / "corpus_embeddings.npy")
    query_vectors = np.load(DATA_DIR / "query_embeddings.npy")
    with open(DATA_DIR / "corpus_ids.json") as f:
        doc_ids = json.load(f)
    with open(DATA_DIR / "query_ids.json") as f:
        query_ids = json.load(f)
    qrels = load_qrels(DATA_DIR / "qrels.tsv")

    print(f"Corpus: {doc_vectors.shape}, Queries: {query_vectors.shape}")
    print(f"Qrels: {len(qrels)} queries with relevance judgements")

    # Filter queries to only those with qrels
    mask = [i for i, qid in enumerate(query_ids) if qid in qrels]
    query_vectors = query_vectors[mask]
    query_ids = [query_ids[i] for i in mask]
    print(f"Filtered queries with qrels: {len(query_ids)}")

    # Run benchmarks
    results = []
    db_configs = _get_db_configs()

    for db_key in args.dbs:
        if db_key not in db_configs:
            print(f"Unknown DB: {db_key}, skipping")
            continue
        name, factory = db_configs[db_key]
        try:
            db = factory()
            result = benchmark_db(db, name, doc_vectors, doc_ids, query_vectors, query_ids, qrels)
            results.append(result)
        except Exception as e:
            print(f"\n  ERROR benchmarking {name}: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    output_path = Path(__file__).resolve().parent.parent / args.output
    output_path.parent.mkdir(exist_ok=True)

    if results:
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to: {output_path}")

    # Print summary table
    print(f"\n{'='*60}")
    print(f"{'DB':<15} {'Recall@10':<10} {'MRR@10':<8} {'P50ms':<8} {'P95ms':<8} {'P99ms':<8} {'Disk MB':<8} {'Index s':<8}")
    print("-" * 75)
    for r in results:
        print(f"{r['db_name']:<15} {r['recall_at_10']:<10} {r['mrr_at_10']:<8} "
              f"{r['latency_p50_ms']:<8} {r['latency_p95_ms']:<8} {r['latency_p99_ms']:<8} "
              f"{r['disk_mb']:<8} {r['index_time_sec']:<8}")
    print("=" * 60)


if __name__ == "__main__":
    main()
