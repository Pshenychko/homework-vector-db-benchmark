"""Генерація embeddings для corpus та queries."""
import argparse
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_jsonl(path: Path):
    ids, texts = [], []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            ids.append(obj["_id"])
            text = obj.get("title", "")
            if text and obj.get("text"):
                text += " " + obj["text"]
            elif obj.get("text"):
                text = obj["text"]
            texts.append(text)
    return ids, texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    model = SentenceTransformer(args.model)
    print(f"Model: {args.model}, dim={model.get_sentence_embedding_dimension()}")

    # Corpus embeddings
    corpus_emb_path = DATA_DIR / "corpus_embeddings.npy"
    corpus_ids_path = DATA_DIR / "corpus_ids.json"
    if not corpus_emb_path.exists():
        print("Encoding corpus...")
        ids, texts = load_jsonl(DATA_DIR / "corpus.jsonl")
        embeddings = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True)
        np.save(corpus_emb_path, embeddings.astype(np.float32))
        with open(corpus_ids_path, "w") as f:
            json.dump(ids, f)
        print(f"  → corpus embeddings: {embeddings.shape}")
    else:
        print("Corpus embeddings вже існують, пропускаю.")

    # Query embeddings
    query_emb_path = DATA_DIR / "query_embeddings.npy"
    query_ids_path = DATA_DIR / "query_ids.json"
    if not query_emb_path.exists():
        print("Encoding queries...")
        ids, texts = load_jsonl(DATA_DIR / "queries.jsonl")
        embeddings = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True)
        np.save(query_emb_path, embeddings.astype(np.float32))
        with open(query_ids_path, "w") as f:
            json.dump(ids, f)
        print(f"  → query embeddings: {embeddings.shape}")
    else:
        print("Query embeddings вже існують, пропускаю.")

    print("Готово!")


if __name__ == "__main__":
    main()
