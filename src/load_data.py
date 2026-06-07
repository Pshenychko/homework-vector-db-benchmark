"""Завантаження BeIR/quora датасету."""
import json
import os
from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    DATA_DIR.mkdir(exist_ok=True)

    print("Завантаження BeIR/quora corpus...")
    corpus = load_dataset("BeIR/quora", "corpus", split="corpus")
    with open(DATA_DIR / "corpus.jsonl", "w") as f:
        for row in corpus:
            json.dump({"_id": row["_id"], "text": row["text"], "title": row["title"]}, f)
            f.write("\n")
    print(f"  → {len(corpus)} документів збережено")

    print("Завантаження queries...")
    queries = load_dataset("BeIR/quora", "queries", split="queries")
    with open(DATA_DIR / "queries.jsonl", "w") as f:
        for row in queries:
            json.dump({"_id": row["_id"], "text": row["text"]}, f)
            f.write("\n")
    print(f"  → {len(queries)} запитів збережено")

    print("Завантаження qrels (test split)...")
    qrels_ds = load_dataset("BeIR/quora-qrels", split="test")
    with open(DATA_DIR / "qrels.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for row in qrels_ds:
            f.write(f"{row['query-id']}\t{row['corpus-id']}\t{row['score']}\n")
    print(f"  → {len(qrels_ds)} qrel записів збережено")
    print("Готово!")


if __name__ == "__main__":
    main()
