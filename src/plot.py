"""Генерація графіків з результатів бенчмарку."""
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/results.csv")
    parser.add_argument("--output", default="results/")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out = Path(args.output)
    out.mkdir(exist_ok=True)

    # 1. Pareto frontier: Recall@10 vs Latency P50
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["latency_p50_ms"], df["recall_at_10"], s=100, zorder=5)
    for _, row in df.iterrows():
        ax.annotate(row["db_name"], (row["latency_p50_ms"], row["recall_at_10"]),
                    textcoords="offset points", xytext=(10, 5), fontsize=10)
    # Draw pareto frontier
    sorted_df = df.sort_values("latency_p50_ms")
    pareto_points = []
    max_recall = -1
    for _, row in sorted_df.iterrows():
        if row["recall_at_10"] > max_recall:
            pareto_points.append(row)
            max_recall = row["recall_at_10"]
    if pareto_points:
        px = [p["latency_p50_ms"] for p in pareto_points]
        py = [p["recall_at_10"] for p in pareto_points]
        ax.plot(px, py, "r--", alpha=0.7, label="Pareto frontier")
    ax.set_xlabel("Latency P50 (ms)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Pareto Frontier: Recall@10 vs Query Latency (P50)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "pareto_frontier.png", dpi=150)
    plt.close()
    print(f"Saved: {out / 'pareto_frontier.png'}")

    # 2. Latency distribution (p50/p95/p99)
    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(df))
    width = 0.25
    ax.bar([i - width for i in x], df["latency_p50_ms"], width, label="P50", color="steelblue")
    ax.bar(x, df["latency_p95_ms"], width, label="P95", color="orange")
    ax.bar([i + width for i in x], df["latency_p99_ms"], width, label="P99", color="red")
    ax.set_xticks(x)
    ax.set_xticklabels(df["db_name"], rotation=15)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Query Latency Distribution: P50 / P95 / P99")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out / "latency_distribution.png", dpi=150)
    plt.close()
    print(f"Saved: {out / 'latency_distribution.png'}")

    # 3. Disk size chart
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["db_name"], df["disk_mb"], color="teal")
    ax.set_xlabel("Disk Size (MB)")
    ax.set_title("Index Disk Size per Vector DB")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(out / "disk_size_chart.png", dpi=150)
    plt.close()
    print(f"Saved: {out / 'disk_size_chart.png'}")

    # Print results table
    print("\n" + "=" * 60)
    print(df.to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
