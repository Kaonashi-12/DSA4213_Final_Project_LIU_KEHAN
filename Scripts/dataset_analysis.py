"""
Analyze QA dataset: basic statistics and visualizations.

Assumes the following files already exist:

- Data/corpus.pkl               (from preprocess.py)
- Data/corpus_stats.json        (from preprocess.py)
- Data/training_data/queries_full.json      (from generate_QA.py)
- Data/training_data/statistics_full.json   (optional, just for reference)
- Data/training_splits/train.json
- Data/training_splits/val.json
- Data/training_splits/test.json
- Data/training_splits/split_statistics.json
"""

import json
import pickle
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

# 重要：使用非交互式后端，避免 Qt / GUI 相关报错
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# ==== 路径配置：根据你的项目路径修改 BASE_DIR 即可 ====
# 对应 preprocess.py 中的 Config.OUTPUT_DIR / generate_QA.py / process_QA_dataset.py
BASE_DIR = Path(r"E:\Github\DSA4213\Final_Project\Data")

CORPUS_PKL = BASE_DIR / "corpus.pkl"
CORPUS_STATS_JSON = BASE_DIR / "corpus_stats.json"

TRAINING_DATA_DIR = BASE_DIR / "training_data"
QUERIES_FULL_JSON = TRAINING_DATA_DIR / "queries_full.json"
QUERIES_STATS_JSON = TRAINING_DATA_DIR / "statistics_full.json"  # 可选

SPLITS_DIR = BASE_DIR / "training_splits"
TRAIN_JSON = SPLITS_DIR / "train.json"
VAL_JSON = SPLITS_DIR / "val.json"
TEST_JSON = SPLITS_DIR / "test.json"
SPLIT_STATS_JSON = SPLITS_DIR / "split_statistics.json"  # 可选

ANALYSIS_DIR = BASE_DIR / "analysis"
ANALYSIS_DIR.mkdir(exist_ok=True)


def load_json(path, desc=""):
    if not path.exists():
        print(f"[WARN] {desc} file not found: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pickle(path, desc=""):
    if not path.exists():
        print(f"[WARN] {desc} file not found: {path}")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ==== 1. Corpus 统计与可视化 ====
def analyze_corpus():
    corpus_stats = load_json(CORPUS_STATS_JSON, "corpus_stats")
    corpus = load_pickle(CORPUS_PKL, "corpus.pkl")

    print("\n" + "=" * 80)
    print("Corpus statistics")
    print("=" * 80)

    if corpus_stats:
        print(f"Total papers   : {corpus_stats.get('total_papers')}")
        print(f"Total passages : {corpus_stats.get('total_passages')}")
        print(f"Avg passage len: {corpus_stats.get('avg_passage_length'):.1f}")
        print("\nTop sections:")
        sections = corpus_stats.get("sections", {})
        for sec, cnt in sorted(sections.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {sec:20s} {cnt}")
    else:
        print("No corpus_stats.json found, skipping basic corpus stats.")

    if corpus:
        # Passage length distribution (characters)
        lengths = [len(p["text"]) for p in corpus if "text" in p and isinstance(p["text"], str)]

        if len(lengths) > 0:
            print(
                f"\nPassage length: mean={np.mean(lengths):.1f}, "
                f"median={np.median(lengths):.1f}, "
                f"p90={np.percentile(lengths, 90):.1f}, "
                f"max={np.max(lengths)}"
            )

            plt.figure(figsize=(8, 5))
            # 为避免长尾，截断到 99 分位
            max_len = np.percentile(lengths, 99)
            sns.histplot([l for l in lengths if l <= max_len], bins=50, kde=False)
            plt.xlabel("Passage length (characters)")
            plt.ylabel("Count")
            plt.title("Passage length distribution (clipped at 99th percentile)")
            plt.tight_layout()
            out_path = ANALYSIS_DIR / "passage_length_hist.png"
            plt.savefig(out_path, dpi=150)
            plt.close()
            print(f"Saved passage length histogram to {out_path}")
        else:
            print("No passage texts found for length histogram.")

        # Section distribution（从 corpus 直接统计，和 stats 做个 sanity check）
        section_counts = Counter(p.get("section", "unknown") for p in corpus)
        top_sections = section_counts.most_common(10)

        if top_sections:
            labels, counts = zip(*top_sections)
            plt.figure(figsize=(9, 5))
            sns.barplot(x=list(counts), y=list(labels), orient="h")
            plt.xlabel("Number of passages")
            plt.ylabel("Section")
            plt.title("Top 10 sections by passage count")
            plt.tight_layout()
            out_path = ANALYSIS_DIR / "section_distribution_top10.png"
            plt.savefig(out_path, dpi=150)
            plt.close()
            print(f"Saved section distribution barplot to {out_path}")
    else:
        print("No corpus.pkl found, skipping corpus-based plots.")


# ==== 2. 全量 queries 统计与可视化 ====
def analyze_full_queries():
    queries = load_json(QUERIES_FULL_JSON, "queries_full")
    stats_full = load_json(QUERIES_STATS_JSON, "statistics_full (optional)")

    print("\n" + "=" * 80)
    print("Full queries statistics")
    print("=" * 80)

    if not queries:
        print("No queries_full.json found, skipping.")
        return

    print(f"Total QA pairs (queries_full): {len(queries):,}")

    # 每篇 paper 的 QA 数量
    qa_per_paper = defaultdict(int)
    for qa in queries:
        qa_per_paper[qa["paper_id"]] += 1

    counts = list(qa_per_paper.values())
    print(f"Unique papers (in queries_full): {len(qa_per_paper):,}")
    print(
        f"QA per paper: mean={np.mean(counts):.2f}, "
        f"median={np.median(counts):.1f}, "
        f"max={np.max(counts)}, "
        f"p90={np.percentile(counts, 90):.1f}"
    )

    # QA per paper 直方图（稍微压缩长尾）
    plt.figure(figsize=(8, 5))
    max_bin = min(30, max(counts))
    sns.histplot(counts, bins=range(1, max_bin + 2), discrete=True)
    plt.xlabel("Number of QA pairs per paper")
    plt.ylabel("Number of papers")
    plt.title("Distribution of QA pairs per paper")
    plt.tight_layout()
    out_path = ANALYSIS_DIR / "qa_per_paper_hist.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved QA-per-paper histogram to {out_path}")

    # Query 长度分布（字符数）
    q_lengths = [
        len(qa["query"]) for qa in queries if "query" in qa and isinstance(qa["query"], str)
    ]
    if q_lengths:
        print(
            f"\nQuery length (chars): mean={np.mean(q_lengths):.1f}, "
            f"median={np.median(q_lengths):.1f}, "
            f"p90={np.percentile(q_lengths, 90):.1f}, "
            f"max={np.max(q_lengths)}"
        )

        plt.figure(figsize=(8, 5))
        max_len = np.percentile(q_lengths, 99)
        sns.histplot([l for l in q_lengths if l <= max_len], bins=40, kde=False)
        plt.xlabel("Query length (characters)")
        plt.ylabel("Count")
        plt.title("Query length distribution (clipped at 99th percentile)")
        plt.tight_layout()
        out_path = ANALYSIS_DIR / "query_length_hist.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved query length histogram to {out_path}")

    # 如果有 statistics_full.json，就打印一点汇总信息（可选）
    if stats_full:
        print("\n[statistics_full.json summary]")
        res = stats_full.get("results", {})
        print(f"  Successful papers : {res.get('successful')}")
        print(f"  Failed papers     : {res.get('failed')}")
        print(f"  Total QA pairs    : {res.get('total_qa_pairs')}")
        print(f"  Avg QA per paper  : {res.get('avg_qa_per_paper'):.2f}")


# ==== 3. train/val/test split 统计与可视化 ====
def analyze_splits():
    train = load_json(TRAIN_JSON, "train split")
    val = load_json(VAL_JSON, "val split")
    test = load_json(TEST_JSON, "test split")
    split_stats = load_json(SPLIT_STATS_JSON, "split_statistics (optional)")

    print("\n" + "=" * 80)
    print("Train/Val/Test splits statistics")
    print("=" * 80)

    if not train or not val or not test:
        print("One or more split files missing, skipping split analysis.")
        return

    n_train = len(train)
    n_val = len(val)
    n_test = len(test)
    total = n_train + n_val + n_test

    print(f"Train: {n_train:,} QA pairs")
    print(f"Val  : {n_val:,} QA pairs")
    print(f"Test : {n_test:,} QA pairs")
    print(f"Total in splits: {total:,} QA pairs")

    # 比例柱状图
    plt.figure(figsize=(6, 4))
    split_names = ["train", "val", "test"]
    counts = [n_train, n_val, n_test]
    sns.barplot(x=split_names, y=counts)
    plt.ylabel("Number of QA pairs")
    plt.title("Train / Val / Test sizes")
    for i, v in enumerate(counts):
        plt.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out_path = ANALYSIS_DIR / "split_sizes_bar.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved split size barplot to {out_path}")

    # 如果有 split_statistics.json，再打印 paper 数信息（可选）
    if split_stats:
        print("\n[split_statistics.json summary]")
        print(json.dumps(split_stats, indent=2))


def main():
    analyze_corpus()
    analyze_full_queries()
    analyze_splits()
    print("\nAnalysis complete. Plots saved to:", ANALYSIS_DIR)


if __name__ == "__main__":
    main()
