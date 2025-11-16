import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ================================================================
# 路径配置 - 修改为新的输出路径
# ================================================================

# 假设本文件位于 Final_Project/Scripts/visualize.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "output" / "pipeline_evaluation"
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "Data"

# 新的输出路径
FIGURE_DIR = Path(r"E:\Github\DSA4213\Final_Project\Output\figures")
TABLE_DIR = Path(r"E:\Github\DSA4213\Final_Project\Output\tables")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# 常用 K
K_FULL = [1, 3, 5, 10, 20, 50]
TOP_K = 50  # retriever_top_k_for_stage2 / per-query top-K


# ================================================================
# 数据加载（对齐 evaluate.py 的结构）
# ================================================================

def load_data(eval_mode: str = "realistic"):
    """
    加载 evaluate 生成的主结果、per-query 详细数据、分布、timing 和训练日志，
    以及 val.json（用于 query 长度分析；虽然当前不再做该图，但保留以备后用）。
    """
    data = {}

    # 主结果
    s1_file = EVAL_DIR / f"stage1_results_{eval_mode}.json"
    s2_file = EVAL_DIR / f"stage2_results_{eval_mode}.json"

    if s1_file.exists():
        with s1_file.open(encoding="utf-8") as f:
            data["s1_results"] = json.load(f)
    else:
        print(f"[WARN] Missing {s1_file}, Stage 1 曲线将被跳过。")

    if not s2_file.exists():
        print(f"[ERROR] Missing {s2_file}, 无法进行 Stage 2 相关可视化。")
        return None
    with s2_file.open(encoding="utf-8") as f:
        data["s2_results"] = json.load(f)

    # Stage 2 best_step（按 keys 最大值）
    s2_steps = [int(k) for k in data["s2_results"].keys() if str(k).isdigit()]
    if not s2_steps:
        print("[ERROR] Stage2 结果中没有合法的 step。")
        return None
    best_step = max(s2_steps)
    data["best_step"] = best_step
    print(f"[INFO] Stage 2 best_step = {best_step}")

    # per-query / impact / distribution
    per_query_file = (
        EVAL_DIR / f"stage2_per_query_{eval_mode}_top{TOP_K}_step{best_step}.jsonl"
    )
    impact_file = (
        EVAL_DIR
        / f"stage2_reranking_impact_{eval_mode}_top{TOP_K}_step{best_step}.json"
    )
    dist2_file = (
        EVAL_DIR
        / f"stage2_distribution_{eval_mode}_top{TOP_K}_step{best_step}.json"
    )

    if per_query_file.exists():
        data["per_query"] = pd.read_json(per_query_file, lines=True)
    else:
        print(f"[WARN] Missing {per_query_file}, 部分 per-query 可视化将跳过。")

    if impact_file.exists():
        with impact_file.open(encoding="utf-8") as f:
            data["reranking_impact"] = json.load(f)
    else:
        print(f"[WARN] Missing {impact_file}, reranking impact 可视化将跳过。")

    if dist2_file.exists():
        with dist2_file.open(encoding="utf-8") as f:
            data["stage2_dist"] = json.load(f)
    else:
        print(f"[WARN] Missing {dist2_file}, Stage 2 排名分布图将跳过。")

    # Stage 1 分布：扫描现有文件，选 step 最大者
    stage1_dist_files = sorted(
        EVAL_DIR.glob(f"stage1_distribution_{eval_mode}_step*.json")
    )
    if stage1_dist_files:
        # 解析文件名中的 step 数字
        def _extract_step(path: Path) -> int:
            name = path.stem  # e.g. stage1_distribution_realistic_step9600
            parts = name.split("step")
            return int(parts[-1]) if parts[-1].isdigit() else -1

        best_s1_file = max(stage1_dist_files, key=_extract_step)
        with best_s1_file.open(encoding="utf-8") as f:
            data["stage1_dist"] = json.load(f)
        print(f"[INFO] Using Stage 1 distribution file: {best_s1_file.name}")
    else:
        print(
            f"[WARN] No stage1_distribution_{eval_mode}_step*.json found, "
            "Stage 1 排名分布图将跳过。"
        )

    # 训练日志（与 evaluate.load_training_logs 一致）
    retriever_log = MODEL_DIR / "retriever_bert_lora" / "training_log.txt"
    reranker_log = MODEL_DIR / "reranker_bert_lora" / "training_log.txt"
    logs = {}

    if retriever_log.exists():
        logs["retriever"] = []
        with retriever_log.open(encoding="utf-8") as f:
            lines = f.readlines()[1:]
        for line in lines:
            parts = line.strip().split(",")
            if len(parts) >= 4:
                logs["retriever"].append(
                    {
                        "step": int(parts[0]),
                        "train_loss": float(parts[1]) if parts[1] != "N/A" else None,
                        "val_loss": float(parts[2]),
                        "val_acc": float(parts[3]),
                    }
                )
    else:
        print(f"[WARN] Missing {retriever_log}, Stage 1 早停线不会画。")

    if reranker_log.exists():
        logs["reranker"] = []
        with reranker_log.open(encoding="utf-8") as f:
            lines = f.readlines()[1:]
        for line in lines:
            parts = line.strip().split(",")
            if len(parts) >= 5:
                logs["reranker"].append(
                    {
                        "step": int(parts[0]),
                        "train_loss": float(parts[1]) if parts[1] != "N/A" else None,
                        "val_loss": float(parts[2]),
                        "val_acc": float(parts[3]),
                        "val_mrr": float(parts[4]),
                    }
                )
    else:
        print(f"[WARN] Missing {reranker_log}, Stage 2 早停线不会画。")

    data["logs"] = logs

    # val.json：包含 query 文本（保留以备后续分析）
    val_split_file = DATA_DIR / "training_splits" / "val.json"
    if val_split_file.exists():
        with val_split_file.open(encoding="utf-8") as f:
            data["val_split"] = json.load(f)
    else:
        print(f"[WARN] Missing {val_split_file}, 相关可视化将跳过。")

    return data


# ================================================================
# 辅助：兼容 Stage2 结果结构（顶层 / results_by_k）
# ================================================================

def _get_stage2_bucket(step_dict: dict, top_k: int = TOP_K) -> dict:
    """
    兼容两种结构：
    1) 旧版：step_dict['recall_after'], step_dict['mrr_after']
    2) 新版：step_dict['results_by_k'][K]['recall_after'/'mrr_after']
    """
    if "recall_after" in step_dict and "mrr_after" in step_dict:
        return step_dict
    rbk = step_dict.get("results_by_k")
    if not isinstance(rbk, dict):
        return step_dict
    candidates = [f"top{top_k}", f"top-{top_k}", str(top_k), top_k]
    for ck in candidates:
        if ck in rbk:
            return rbk[ck]
    if rbk:
        return next(iter(rbk.values()))
    return step_dict


# ================================================================
# 表格生成函数
# ================================================================

def generate_performance_comparison_table(s1_results: dict, s2_results: dict):
    """生成性能对比表格：Stage 1 vs Stage 2 (top-50)"""
    if not s1_results or not s2_results:
        print("[SKIP] Performance comparison table - missing data")
        return
    
    # 获取最佳 checkpoints
    s1_steps = sorted([int(k) for k in s1_results.keys() if str(k).isdigit()])
    s2_steps = sorted([int(k) for k in s2_results.keys() if str(k).isdigit()])
    
    if not s1_steps or not s2_steps:
        return
    
    best_s1_step = max(s1_steps)
    best_s2_step = max(s2_steps)
    
    s1_metrics = s1_results[str(best_s1_step)]
    s2_bucket = _get_stage2_bucket(s2_results[str(best_s2_step)], TOP_K)
    
    # 构建表格数据
    rows = []
    
    # Recall@K
    for k in [1, 3, 5, 10, 20, 50]:
        s1_recall = s1_metrics['recall'].get(str(k)) or s1_metrics['recall'].get(k)
        s2_recall = s2_bucket['recall_after'].get(str(k)) or s2_bucket['recall_after'].get(k)
        
        if s1_recall is not None and s2_recall is not None:
            improvement = s2_recall - s1_recall
            rows.append({
                'Metric': f'Recall@{k}',
                'Stage 1 (Retriever)': f'{s1_recall:.4f}',
                'Stage 2 (Top-50 Reranked)': f'{s2_recall:.4f}',
                'Δ Improvement': f'{improvement:+.4f}',
                'Δ %': f'{improvement/s1_recall*100:+.2f}%' if s1_recall > 0 else 'N/A'
            })
    
    # MRR
    s1_mrr = s1_metrics['mrr']
    s2_mrr = s2_bucket['mrr_after']
    mrr_improvement = s2_mrr - s1_mrr
    rows.append({
        'Metric': 'MRR',
        'Stage 1 (Retriever)': f'{s1_mrr:.4f}',
        'Stage 2 (Top-50 Reranked)': f'{s2_mrr:.4f}',
        'Δ Improvement': f'{mrr_improvement:+.4f}',
        'Δ %': f'{mrr_improvement/s1_mrr*100:+.2f}%' if s1_mrr > 0 else 'N/A'
    })
    
    # Average Rank
    s1_avg_rank = s1_metrics.get('avg_rank', 0)
    if s1_avg_rank > 0:
        rows.append({
            'Metric': 'Avg Rank',
            'Stage 1 (Retriever)': f'{s1_avg_rank:.2f}',
            'Stage 2 (Top-50 Reranked)': 'N/A',
            'Δ Improvement': 'N/A',
            'Δ %': 'N/A'
        })
    
    df = pd.DataFrame(rows)
    
    # 保存为 CSV
    output_file = TABLE_DIR / "performance_comparison.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    # 也保存为格式化的 Markdown
    md_file = TABLE_DIR / "performance_comparison.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Pipeline Performance Comparison\n\n")
        f.write(f"**Stage 1 Checkpoint:** Step {best_s1_step}\n\n")
        f.write(f"**Stage 2 Checkpoint:** Step {best_s2_step}\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_failure_analysis_table(per_query: pd.DataFrame, s2_bucket: dict):
    """生成失败分析表格（基于 Top-5 标准）"""
    if per_query is None or per_query.empty:
        print("[SKIP] Failure analysis table - missing per_query data")
        return
    
    total = len(per_query)
    
    # 基于 per_query 数据重新计算（Top-5 标准）
    success_count = sum(1 for _, row in per_query.iterrows() if row['final_rank'] <= 5)
    retriever_miss = sum(1 for _, row in per_query.iterrows() if row['initial_rank'] > 50)
    reranker_fail = sum(1 for _, row in per_query.iterrows() 
                       if row['initial_rank'] <= 50 and row['final_rank'] > 5)
    regression = sum(1 for _, row in per_query.iterrows() 
                    if row['initial_rank'] <= 5 and row['final_rank'] > 5)
    
    # 构建表格
    rows = []
    
    # Success (Top-5)
    rows.append({
        'Category': 'Success (Top-5)',
        'Count': success_count,
        'Percentage': f'{success_count/total*100:.2f}%',
        'Description': 'Correct answer in top-5 after reranking'
    })
    
    # Retriever Miss
    rows.append({
        'Category': 'Retriever Miss (>50)',
        'Count': retriever_miss,
        'Percentage': f'{retriever_miss/total*100:.2f}%',
        'Description': 'Correct answer not in top-50 retrieved passages'
    })
    
    # Reranker Failed
    rows.append({
        'Category': 'Reranker Failed',
        'Count': reranker_fail,
        'Percentage': f'{reranker_fail/total*100:.2f}%',
        'Description': f'In top-50 but not in top-5 after reranking (includes {regression} regressions)'
    })
    
    # Regression detail
    rows.append({
        'Category': '  └─ Regression',
        'Count': regression,
        'Percentage': f'{regression/total*100:.2f}%',
        'Description': 'Was in top-5 initially, fell out after reranking'
    })
    
    df = pd.DataFrame(rows)
    
    # 保存
    output_file = TABLE_DIR / "failure_analysis.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "failure_analysis.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Query Outcome Analysis (Top-5 Standard)\n\n")
        f.write(f"**Total Queries:** {total}\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_improvement_by_rank_table(per_query: pd.DataFrame):
    """生成按初始排名分层的改进效果表（基于 Top-5 标准）"""
    if per_query is None or per_query.empty:
        print("[SKIP] Improvement by rank table - missing per_query data")
        return
    
    # 定义区间（细分版）
    rank_bins = [
        (1, 1, '1'),
        (2, 5, '2-5'),
        (6, 10, '6-10'),
        (11, 20, '11-20'),
        (21, 50, '21-50')
    ]
    
    rows = []
    
    for low, high, label in rank_bins:
        # 筛选该区间的 queries
        mask = (per_query['initial_rank'] >= low) & (per_query['initial_rank'] <= high)
        subset = per_query[mask]
        
        if len(subset) == 0:
            continue
        
        count = len(subset)
        avg_initial = subset['initial_rank'].mean()
        avg_final = subset['final_rank'].mean()
        avg_improvement = subset['rank_improvement'].mean()
        success_at_5 = (subset['final_rank'] <= 5).mean()
        
        rows.append({
            'Initial Rank Range': label,
            'Query Count': count,
            'Avg Initial Rank': f"{avg_initial:.2f}",
            'Avg Final Rank': f"{avg_final:.2f}",
            'Avg Improvement': f"{avg_improvement:+.2f}",
            'Success@5 After': f"{success_at_5:.2%}"
        })
    
    df = pd.DataFrame(rows)
    
    # 保存
    output_file = TABLE_DIR / "improvement_by_initial_rank.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "improvement_by_initial_rank.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Reranking Improvement by Initial Rank (Top-5 Standard)\n\n")
        f.write(f"**Overall Avg Improvement:** {per_query['rank_improvement'].mean():+.2f} positions\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_score_statistics_table(per_query: pd.DataFrame):
    """生成分数统计表"""
    if per_query is None or per_query.empty:
        print("[SKIP] Score statistics table - missing per_query data")
        return
    
    required = {'retriever_scores', 'reranker_scores', 'ground_truth_id', 
                'topk_passage_ids', 'reranked_passage_ids'}
    if not required.issubset(per_query.columns):
        print("[SKIP] Score statistics table - missing required columns")
        return
    
    # 收集所有分数
    retriever_correct = []
    retriever_incorrect = []
    reranker_correct = []
    reranker_incorrect = []
    
    for _, row in per_query.iterrows():
        gt_id = row['ground_truth_id']
        
        # Retriever scores
        for pid, score in zip(row['topk_passage_ids'], row['retriever_scores']):
            if pid == gt_id:
                retriever_correct.append(score)
            else:
                retriever_incorrect.append(score)
        
        # Reranker scores
        for pid, score in zip(row['reranked_passage_ids'], row['reranker_scores']):
            if pid == gt_id:
                reranker_correct.append(score)
            else:
                reranker_incorrect.append(score)
    
    # 计算统计
    def compute_stats(scores):
        if not scores:
            return {}
        arr = np.array(scores)
        return {
            'Mean': f'{arr.mean():.4f}',
            'Median': f'{np.median(arr):.4f}',
            'Std': f'{arr.std():.4f}',
            'Min': f'{arr.min():.4f}',
            '25%': f'{np.percentile(arr, 25):.4f}',
            '75%': f'{np.percentile(arr, 75):.4f}',
            'Max': f'{arr.max():.4f}'
        }
    
    rows = [
        {'Category': 'Retriever (Correct)', **compute_stats(retriever_correct)},
        {'Category': 'Retriever (Incorrect)', **compute_stats(retriever_incorrect)},
        {'Category': 'Reranker (Correct)', **compute_stats(reranker_correct)},
        {'Category': 'Reranker (Incorrect)', **compute_stats(reranker_incorrect)}
    ]
    
    df = pd.DataFrame(rows)
    
    # 保存
    output_file = TABLE_DIR / "score_statistics.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "score_statistics.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Score Statistics Comparison\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def compute_ndcg_at_k(ranks, k_values=[1, 3, 5, 10, 20, 50]):
    """
    计算 NDCG@K
    ranks: list of integers (1-indexed)
    """
    ndcg_scores = {}
    
    for k in k_values:
        dcg = 0
        idcg = 1.0  # 理想情况下正确答案在rank 1
        
        valid_ranks = [r for r in ranks if r <= k]
        
        if not valid_ranks:
            ndcg_scores[k] = 0.0
            continue
        
        # DCG: 只有一个相关文档（正确答案）
        # rel = 1 (相关), 0 (不相关)
        for rank in valid_ranks:
            dcg += 1.0 / np.log2(rank + 1)
        
        # IDCG: 正确答案在位置1
        # idcg = 1.0 / log2(2) = 1.0
        
        ndcg_scores[k] = dcg / idcg
    
    return ndcg_scores


def generate_ndcg_table(s1_results: dict, per_query: pd.DataFrame):
    """生成 NDCG@K 对比表（表格形式）"""
    if not s1_results or per_query is None or per_query.empty:
        print("[SKIP] NDCG table - missing data")
        return
    
    # Stage 1: 从最佳 checkpoint 计算
    s1_steps = sorted([int(k) for k in s1_results.keys() if str(k).isdigit()])
    if not s1_steps:
        return
    
    best_s1_step = max(s1_steps)
    
    # 从 per_query 获取 ranks
    initial_ranks = per_query['initial_rank'].tolist()
    final_ranks = per_query['final_rank'].tolist()
    
    # 计算 NDCG
    k_values = [1, 3, 5, 10, 20, 50]
    
    # Stage 1
    s1_ndcg_list = []
    for rank in initial_ranks:
        ndcg = compute_ndcg_at_k([rank], k_values)
        s1_ndcg_list.append(ndcg)
    
    s1_avg_ndcg = {k: np.mean([d[k] for d in s1_ndcg_list]) for k in k_values}
    
    # Stage 2
    s2_ndcg_list = []
    for rank in final_ranks:
        ndcg = compute_ndcg_at_k([rank], k_values)
        s2_ndcg_list.append(ndcg)
    
    s2_avg_ndcg = {k: np.mean([d[k] for d in s2_ndcg_list]) for k in k_values}
    
    # 构建表格
    rows = []
    for k in k_values:
        s1_val = s1_avg_ndcg[k]
        s2_val = s2_avg_ndcg[k]
        improvement = s2_val - s1_val
        
        rows.append({
            'Metric': f'NDCG@{k}',
            'Stage 1': f'{s1_val:.4f}',
            'Stage 2': f'{s2_val:.4f}',
            'Δ': f'{improvement:+.4f}',
            'Δ %': f'{improvement/s1_val*100:+.2f}%' if s1_val > 0 else 'N/A'
        })
    
    df = pd.DataFrame(rows)
    
    output_file = TABLE_DIR / "ndcg_comparison.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "ndcg_comparison.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# NDCG@K Comparison\n\n")
        f.write("NDCG (Normalized Discounted Cumulative Gain) considers ranking position quality.\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_rank_percentile_table(per_query: pd.DataFrame):
    """生成排名百分位数表（表格形式）"""
    if per_query is None or per_query.empty:
        print("[SKIP] Rank percentile table - missing data")
        return
    
    initial_ranks = per_query['initial_rank'].tolist()
    final_ranks = per_query['final_rank'].tolist()
    
    percentiles = [25, 50, 75, 90, 95, 99]
    
    rows = []
    for p in percentiles:
        s1_val = np.percentile(initial_ranks, p)
        s2_val = np.percentile(final_ranks, p)
        improvement = s1_val - s2_val  # 注意：rank越小越好
        
        rows.append({
            'Percentile': f'P{p}',
            'Stage 1 (Retriever)': f'{s1_val:.1f}',
            'Stage 2 (Reranked)': f'{s2_val:.1f}',
            'Improvement': f'{improvement:+.1f}',
            'Description': f'{p}% of queries have rank ≤ this value'
        })
    
    df = pd.DataFrame(rows)
    
    output_file = TABLE_DIR / "rank_percentiles.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "rank_percentiles.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Rank Percentile Analysis\n\n")
        f.write("Shows the rank distribution at different percentiles (lower is better).\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_latency_breakdown_table(s1_results: dict, s2_results: dict):
    """生成延迟分解表（表格形式）"""
    # 从 results 中获取 timing 信息
    if not s1_results or not s2_results:
        print("[SKIP] Latency breakdown table - missing results")
        return
    
    s1_steps = sorted([int(k) for k in s1_results.keys() if str(k).isdigit()])
    s2_steps = sorted([int(k) for k in s2_results.keys() if str(k).isdigit()])
    
    if not s1_steps or not s2_steps:
        return
    
    best_s1_step = max(s1_steps)
    best_s2_step = max(s2_steps)
    
    s1_timing = s1_results[str(best_s1_step)].get('timing', {})
    s2_bucket = _get_stage2_bucket(s2_results[str(best_s2_step)], TOP_K)
    s2_timing = s2_bucket.get('timing', {})
    
    if not s1_timing or not s2_timing:
        print("[SKIP] Latency breakdown table - no timing data")
        return
    
    rows = []
    
    # Stage 1
    rows.append({
        'Stage': 'Stage 1',
        'Operation': 'Query Encoding',
        'Time (s)': f"{s1_timing.get('encoding', 0):.2f}",
        'Percentage': 'N/A'
    })
    rows.append({
        'Stage': 'Stage 1',
        'Operation': 'Similarity Computation',
        'Time (s)': f"{s1_timing.get('similarity', 0):.2f}",
        'Percentage': 'N/A'
    })
    rows.append({
        'Stage': 'Stage 1',
        'Operation': 'Total',
        'Time (s)': f"{s1_timing.get('total', 0):.2f}",
        'Percentage': '100%'
    })
    
    # Stage 2
    s2_total = s2_timing.get('total', 0)
    s2_retrieval = s2_timing.get('stage1_retrieval', 0)
    s2_reranking = s2_timing.get('stage2_reranking', 0)
    
    rows.append({
        'Stage': 'Stage 2',
        'Operation': 'Retrieval (Top-50)',
        'Time (s)': f"{s2_retrieval:.2f}",
        'Percentage': f"{s2_retrieval/s2_total*100:.1f}%" if s2_total > 0 else 'N/A'
    })
    rows.append({
        'Stage': 'Stage 2',
        'Operation': 'Reranking',
        'Time (s)': f"{s2_reranking:.2f}",
        'Percentage': f"{s2_reranking/s2_total*100:.1f}%" if s2_total > 0 else 'N/A'
    })
    rows.append({
        'Stage': 'Stage 2',
        'Operation': 'Total',
        'Time (s)': f"{s2_total:.2f}",
        'Percentage': '100%'
    })
    
    df = pd.DataFrame(rows)
    
    output_file = TABLE_DIR / "latency_breakdown.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "latency_breakdown.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Latency Breakdown Analysis\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_promotion_demotion_table(per_query: pd.DataFrame):
    """生成提升/降级分析表（表格形式）"""
    if per_query is None or per_query.empty:
        print("[SKIP] Promotion/Demotion table - missing data")
        return
    
    # 定义区间 - 与图表一致
    thresholds = [1, 3, 5, 10, 20]
    
    rows = []
    
    for threshold in thresholds:
        # Promotion: initial > threshold, final <= threshold
        promoted = sum(1 for _, row in per_query.iterrows() 
                      if row['initial_rank'] > threshold and row['final_rank'] <= threshold)
        
        # Demotion: initial <= threshold, final > threshold
        demoted = sum(1 for _, row in per_query.iterrows() 
                     if row['initial_rank'] <= threshold and row['final_rank'] > threshold)
        
        # Net change
        net = promoted - demoted
        
        rows.append({
            'Threshold': f'Top-{threshold}',
            'Promoted (↑)': promoted,
            'Demoted (↓)': demoted,
            'Net Change': f'{net:+d}',
            'Description': f'Into/out of top-{threshold}'
        })
    
    df = pd.DataFrame(rows)
    
    output_file = TABLE_DIR / "promotion_demotion.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "promotion_demotion.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Promotion/Demotion Analysis\n\n")
        f.write("Shows how many queries moved into/out of different top-K ranges.\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_recall_improvement_table(s1_results: dict, s2_results: dict):
    """生成 Recall@K 逐K改进表（表格形式）"""
    if not s1_results or not s2_results:
        print("[SKIP] Recall improvement table - missing results")
        return
    
    s1_steps = sorted([int(k) for k in s1_results.keys() if str(k).isdigit()])
    s2_steps = sorted([int(k) for k in s2_results.keys() if str(k).isdigit()])
    
    if not s1_steps or not s2_steps:
        return
    
    best_s1_step = max(s1_steps)
    best_s2_step = max(s2_steps)
    
    s1_metrics = s1_results[str(best_s1_step)]
    s2_bucket = _get_stage2_bucket(s2_results[str(best_s2_step)], TOP_K)
    
    k_values = [1, 3, 5, 10, 20, 50]
    
    rows = []
    for k in k_values:
        s1_recall = s1_metrics['recall'].get(str(k)) or s1_metrics['recall'].get(k)
        s2_recall = s2_bucket['recall_after'].get(str(k)) or s2_bucket['recall_after'].get(k)
        
        if s1_recall is not None and s2_recall is not None:
            abs_improvement = s2_recall - s1_recall
            rel_improvement = abs_improvement / s1_recall * 100 if s1_recall > 0 else 0
            
            rows.append({
                'K': k,
                'Stage 1': f'{s1_recall:.4f}',
                'Stage 2': f'{s2_recall:.4f}',
                'Absolute Δ': f'{abs_improvement:+.4f}',
                'Relative Δ': f'{rel_improvement:+.2f}%'
            })
    
    df = pd.DataFrame(rows)
    
    output_file = TABLE_DIR / "recall_improvement_by_k.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "recall_improvement_by_k.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Recall@K Improvement by K\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


def generate_calibration_error_table(per_query: pd.DataFrame):
    """生成期望校准误差表（表格形式）"""
    if per_query is None or per_query.empty:
        print("[SKIP] Calibration error table - missing data")
        return
    
    required = {'reranked_passage_ids', 'reranker_scores', 'ground_truth_id'}
    if not required.issubset(per_query.columns):
        print("[SKIP] Calibration error table - missing required columns")
        return
    
    # 收集 top-1 预测
    preds = []
    for _, row in per_query.iterrows():
        reranked_ids = row['reranked_passage_ids']
        rerank_scores = row['reranker_scores']
        if not reranked_ids or not rerank_scores:
            continue
        score = float(rerank_scores[0])
        correct = int(reranked_ids[0] == row['ground_truth_id'])
        preds.append((score, correct))
    
    if not preds:
        return
    
    scores = np.array([p[0] for p in preds])
    labels = np.array([p[1] for p in preds])
    
    # 分桶计算 ECE
    bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.digitize(scores, bins) - 1
    
    rows = []
    total_ece = 0
    total_count = 0
    
    for b in range(len(bins) - 1):
        mask = bin_ids == b
        count = np.sum(mask)
        
        if count == 0:
            continue
        
        bin_center = (bins[b] + bins[b + 1]) / 2
        bin_acc = labels[mask].mean()
        bin_conf = scores[mask].mean()
        
        calibration_error = abs(bin_conf - bin_acc)
        total_ece += calibration_error * count
        total_count += count
        
        rows.append({
            'Score Bin': f'{bins[b]:.1f}-{bins[b+1]:.1f}',
            'Count': int(count),
            'Avg Confidence': f'{bin_conf:.4f}',
            'Actual Accuracy': f'{bin_acc:.4f}',
            'Calibration Error': f'{calibration_error:.4f}'
        })
    
    # 计算总 ECE
    ece = total_ece / total_count if total_count > 0 else 0
    
    df = pd.DataFrame(rows)
    
    output_file = TABLE_DIR / "calibration_error.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {output_file.name}")
    
    md_file = TABLE_DIR / "calibration_error.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Expected Calibration Error (ECE)\n\n")
        f.write(f"**Overall ECE:** {ece:.4f}\n\n")
        f.write("Lower ECE indicates better calibration between predicted confidence and actual accuracy.\n\n")
        f.write(df.to_markdown(index=False))
    print(f"[SAVED] {md_file.name}")


# ================================================================
# 修复后的可视化函数
# ================================================================

def plot_stage1_curves(results: dict, logs: dict):
    """Stage 1 training curves（含 Recall@50）。"""
    if not results:
        return
    steps = sorted(int(k) for k in results.keys() if str(k).isdigit())
    recall_curves = {k: [] for k in K_FULL}
    mrr_values = []

    for step in steps:
        metrics = results[str(step)]
        for k in K_FULL:
            val = metrics["recall"].get(str(k)) or metrics["recall"].get(k)
            recall_curves[k].append(val if val is not None else np.nan)
        mrr_values.append(metrics["mrr"])

    early_stop_step = None
    if logs and "retriever" in logs:
        log_steps = [e["step"] for e in logs["retriever"]]
        if log_steps and log_steps[-1] < max(steps):
            early_stop_step = log_steps[-1]

    # Recall@K
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, values in recall_curves.items():
        ax.plot(steps, values, marker="o", label=f"Recall@{k}", linewidth=2)
    if early_stop_step is not None:
        ax.axvline(early_stop_step, color="red", linestyle="--", label="Early Stop")
    ax.set_xlabel("Training Steps", fontsize=12)
    ax.set_ylabel("Recall@K", fontsize=12)
    ax.set_title("Stage 1: Retriever Training Progress", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "stage1_recall_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # MRR
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(steps, mrr_values, marker="o", color="purple", linewidth=2)
    if early_stop_step is not None:
        ax.axvline(early_stop_step, color="red", linestyle="--", label="Early Stop")
    ax.set_xlabel("Training Steps", fontsize=12)
    ax.set_ylabel("MRR", fontsize=12)
    ax.set_title("Stage 1: MRR Progress", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "stage1_mrr_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_stage2_curves(results: dict, logs: dict, top_k: int = TOP_K):
    """Stage 2 curves."""
    if not results:
        return
    
    steps = sorted(int(k) for k in results.keys() if str(k).isdigit())
    recall_curves = {k: [] for k in K_FULL if k <= top_k}
    mrr_values = []

    for step in steps:
        bucket = _get_stage2_bucket(results[str(step)], top_k)
        for k in K_FULL:
            if k > top_k:
                continue
            val = bucket["recall_after"].get(str(k)) or bucket["recall_after"].get(k)
            recall_curves[k].append(val if val is not None else np.nan)
        mrr_values.append(bucket["mrr_after"])

    early_stop_step = None
    if logs and "reranker" in logs:
        log_steps = [e["step"] for e in logs["reranker"]]
        if log_steps and log_steps[-1] < max(steps):
            early_stop_step = log_steps[-1]

    # Recall@K
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, values in recall_curves.items():
        ax.plot(steps, values, marker="o", label=f"Recall@{k}", linewidth=2)
    if early_stop_step is not None:
        ax.axvline(early_stop_step, color="red", linestyle="--", label="Early Stop")
    ax.set_xlabel("Training Steps", fontsize=12)
    ax.set_ylabel("Recall@K", fontsize=12)
    ax.set_title(f"Stage 2: Reranker Training Progress (Top-{top_k})", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "stage2_recall_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # MRR
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(steps, mrr_values, marker="o", color="green", linewidth=2)
    if early_stop_step is not None:
        ax.axvline(early_stop_step, color="red", linestyle="--", label="Early Stop")
    ax.set_xlabel("Training Steps", fontsize=12)
    ax.set_ylabel("MRR", fontsize=12)
    ax.set_title("Stage 2: MRR Progress", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "stage2_mrr_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_combined_recall_curves(s1_results: dict, s2_results: dict, logs: dict, top_k: int = TOP_K):
    """
    合并 Stage 1 和 Stage 2 的 Recall 曲线到一张图中（左右子图）
    Stage 2 的 step0 使用 Stage 1 的最后一步数据
    """
    if not s1_results or not s2_results:
        return
    
    # ===== Stage 1 数据 =====
    s1_steps = sorted(int(k) for k in s1_results.keys() if str(k).isdigit())
    s1_recall_curves = {k: [] for k in K_FULL}

    for step in s1_steps:
        metrics = s1_results[str(step)]
        for k in K_FULL:
            val = metrics["recall"].get(str(k)) or metrics["recall"].get(k)
            s1_recall_curves[k].append(val if val is not None else np.nan)

    # 获取 Stage 1 最后一步的数据
    s1_last_step = max(s1_steps)
    s1_last_metrics = s1_results[str(s1_last_step)]
    s1_last_recall = {k: s1_last_metrics["recall"].get(str(k)) or s1_last_metrics["recall"].get(k) 
                      for k in K_FULL}

    # Stage 1 early stop
    s1_early_stop = None
    if logs and "retriever" in logs:
        log_steps = [e["step"] for e in logs["retriever"]]
        if log_steps and log_steps[-1] < max(s1_steps):
            s1_early_stop = log_steps[-1]

    # ===== Stage 2 数据 =====
    s2_steps = sorted(int(k) for k in s2_results.keys() if str(k).isdigit())
    s2_recall_curves = {k: [] for k in K_FULL if k <= top_k}

    for step in s2_steps:
        bucket = _get_stage2_bucket(s2_results[str(step)], top_k)
        
        # 如果是 step0，使用 Stage 1 的最后一步数据
        if step == 0:
            for k in K_FULL:
                if k > top_k:
                    continue
                s2_recall_curves[k].append(s1_last_recall.get(k, np.nan))
        else:
            for k in K_FULL:
                if k > top_k:
                    continue
                val = bucket["recall_after"].get(str(k)) or bucket["recall_after"].get(k)
                s2_recall_curves[k].append(val if val is not None else np.nan)

    # Stage 2 early stop
    s2_early_stop = None
    if logs and "reranker" in logs:
        log_steps = [e["step"] for e in logs["reranker"]]
        if log_steps and log_steps[-1] < max(s2_steps):
            s2_early_stop = log_steps[-1]

    # ===== 计算共享的 y 轴范围 =====
    all_values = []
    for values in s1_recall_curves.values():
        all_values.extend([v for v in values if not np.isnan(v)])
    for values in s2_recall_curves.values():
        all_values.extend([v for v in values if not np.isnan(v)])
    
    if all_values:
        y_min = min(all_values) - 0.02
        y_max = max(all_values) + 0.02
    else:
        y_min, y_max = 0, 1

    # ===== 创建合并图表 =====
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))

    # 左图：Stage 1
    for k, values in s1_recall_curves.items():
        ax1.plot(s1_steps, values, marker="o", label=f"Recall@{k}", linewidth=2)
    if s1_early_stop is not None:
        ax1.axvline(s1_early_stop, color="red", linestyle="--", label="Early Stop")
    ax1.set_xlabel("Training Steps", fontsize=12)
    ax1.set_ylabel("Recall@K", fontsize=12)
    ax1.set_title("Stage 1: Retriever Training Progress", fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(y_min, y_max)

    # 右图：Stage 2
    for k, values in s2_recall_curves.items():
        ax2.plot(s2_steps, values, marker="o", label=f"Recall@{k}", linewidth=2)
    if s2_early_stop is not None:
        ax2.axvline(s2_early_stop, color="red", linestyle="--", label="Early Stop")
    ax2.set_xlabel("Training Steps", fontsize=12)
    ax2.set_ylabel("Recall@K", fontsize=12)
    ax2.set_title(f"Stage 2: Reranker Training Progress (Top-{top_k})", fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(y_min, y_max)

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "combined_recall_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_loss_curves_from_logs(logs: dict):
    """验证 loss 曲线（仅 Val Loss，分开两张图）"""
    if not logs:
        return
    
    # Retriever Loss
    if "retriever" in logs:
        steps = [e["step"] for e in logs["retriever"]]
        val_loss = [e["val_loss"] for e in logs["retriever"]]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(steps, val_loss, linewidth=2)
        ax.set_xlabel("Steps", fontsize=12)
        ax.set_ylabel("Validation Loss", fontsize=12)
        ax.set_title("Stage 1: Retriever Validation Loss", fontsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            FIGURE_DIR / "stage1_val_loss.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    
    # Reranker Loss
    if "reranker" in logs:
        steps = [e["step"] for e in logs["reranker"]]
        val_loss = [e["val_loss"] for e in logs["reranker"]]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(steps, val_loss, linewidth=2)
        ax.set_xlabel("Steps", fontsize=12)
        ax.set_ylabel("Validation Loss", fontsize=12)
        ax.set_title("Stage 2: Reranker Validation Loss", fontsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            FIGURE_DIR / "stage2_val_loss.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


def plot_rank_distribution(stage1_dist: dict, stage2_dist: dict):
    """
    排名分布图（仅保留 1 到 50 的范围）
    """
    if not stage1_dist or not stage2_dist:
        return
    
    # 定义正确的顺序 - 只保留到 rank_21-50
    rank_order = [
        ('rank_1', 1),
        ('rank_2-5', 2),
        ('rank_6-10', 3),
        ('rank_11-20', 4),
        ('rank_21-50', 5)
    ]
    
    # 准备数据，确保按 order 排序
    data = []
    
    for key, order in rank_order:
        s1_count = stage1_dist.get(key, 0)
        s2_count = stage2_dist.get(key, 0)
        
        # 显示标签（美化）
        label = key.replace('rank_', '').replace('-', '–')
        
        # Stage 1 和 Stage 2 都显示这些范围
        if s1_count > 0:
            data.append({
                'rank_range': label,
                'count': s1_count,
                'stage': 'Stage 1 (Before)',
                'order': order
            })
        
        if s2_count > 0:
            data.append({
                'rank_range': label,
                'count': s2_count,
                'stage': 'Stage 2 Top-50 (After)',
                'order': order
            })
    
    df = pd.DataFrame(data)
    
    if df.empty:
        return
    
    # 按 order 排序
    df = df.sort_values('order')
    
    # 获取正确的 x 轴顺序
    unique_ranges = df.sort_values('order')['rank_range'].unique()
    
    # 绘图
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # 使用 order 确保排序
    sns.barplot(
        data=df,
        x='rank_range',
        y='count',
        hue='stage',
        order=unique_ranges,
        palette=['#1f77b4', '#ff7f0e'],
        ax=ax
    )
    
    # 添加数值标签
    for container in ax.containers:
        ax.bar_label(container, fontsize=10)
    
    ax.set_xlabel('Rank Range', fontsize=12)
    ax.set_ylabel('Number of Queries', fontsize=12)
    ax.set_title('Correct Answer Rank Distribution (Top-50)', fontsize=14)
    ax.legend(title='', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "rank_distribution_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_score_analysis(per_query: pd.DataFrame):
    """Retriever vs Reranker 分数散点 + 正确 passage 分数分布。"""
    if per_query is None or per_query.empty:
        return
    required = {
        "topk_passage_ids",
        "retriever_scores",
        "reranked_passage_ids",
        "reranker_scores",
        "ground_truth_id",
    }
    if not required.issubset(per_query.columns):
        return

    rows = []
    for _, row in per_query.iterrows():
        top_ids = row["topk_passage_ids"]
        retr_scores = row["retriever_scores"]
        reranked_ids = row["reranked_passage_ids"]
        rerank_scores = row["reranker_scores"]
        gt = row["ground_truth_id"]
        score_map = {pid: sc for pid, sc in zip(top_ids, retr_scores)}
        for pid, rs in zip(reranked_ids, rerank_scores):
            rows.append(
                {
                    "retriever_score": score_map.get(pid, 0.0),
                    "reranker_score": rs,
                    "is_correct": 1 if pid == gt else 0,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return

    correct = df[df["is_correct"] == 1]
    incorrect = df[df["is_correct"] == 0]

    # 为避免过密，对错误样本做轻度抽样
    if not correct.empty and len(incorrect) > len(correct) * 5:
        incorrect = incorrect.sample(len(correct) * 5, random_state=42)

    fig, ax = plt.subplots(figsize=(10, 8))
    # 错误样本：蓝色小点，半透明
    ax.scatter(
        incorrect["retriever_score"],
        incorrect["reranker_score"],
        label="Incorrect",
        alpha=0.25,
        color="#1f77b4",
        s=8,
    )
    # 正确样本：红色小点，稍大，半透明
    ax.scatter(
        correct["retriever_score"],
        correct["reranker_score"],
        label="Correct",
        alpha=0.7,
        color="#d62728",
        s=12,
        edgecolors="none",
    )
    ax.set_xlabel("Retriever Score")
    ax.set_ylabel("Reranker Score")
    ax.set_title("Retriever vs Reranker Scores (Reranked Passages)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "scores_scatter.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 正确 passage 分布
    if not correct.empty:
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.kdeplot(
            correct["retriever_score"],
            ax=ax,
            label="Retriever (correct)",
            fill=True,
            bw_adjust=0.5,
        )
        sns.kdeplot(
            correct["reranker_score"],
            ax=ax,
            label="Reranker (correct)",
            fill=True,
            bw_adjust=0.5,
        )
        ax.set_title("Score Distribution for Correct Passages")
        ax.set_xlabel("Score")
        ax.legend()
        plt.tight_layout()
        plt.savefig(
            FIGURE_DIR / "correct_passage_score_dist.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


def plot_calibration_and_coverage(per_query: pd.DataFrame):
    """校准曲线 + accuracy–coverage 曲线。"""
    if per_query is None or per_query.empty:
        return
    required = {"reranked_passage_ids", "reranker_scores", "ground_truth_id"}
    if not required.issubset(per_query.columns):
        return

    preds = []
    for _, row in per_query.iterrows():
        reranked_ids = row["reranked_passage_ids"]
        rerank_scores = row["reranker_scores"]
        if not reranked_ids or not rerank_scores:
            continue
        score = float(rerank_scores[0])
        correct = int(reranked_ids[0] == row["ground_truth_id"])
        preds.append((score, correct))
    if not preds:
        return

    scores = np.array([p[0] for p in preds])
    labels = np.array([p[1] for p in preds])

    # 校准曲线：分桶
    bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.digitize(scores, bins) - 1
    bin_centers = []
    bin_acc = []
    for b in range(len(bins) - 1):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        bin_centers.append((bins[b] + bins[b + 1]) / 2)
        bin_acc.append(labels[mask].mean())

    if bin_centers:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        ax.plot(bin_centers, bin_acc, marker="o", label="Reranker")
        ax.set_xlabel("Predicted Probability (Top-1 score)")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title("Calibration Curve")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(
            FIGURE_DIR / "calibration_curve.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    # accuracy–coverage 曲线
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    cum_correct = np.cumsum(sorted_labels)
    n = len(sorted_labels)
    coverage = np.arange(1, n + 1) / n
    accuracy = cum_correct / np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(coverage, accuracy, marker=".")
    ax.set_xlabel("Coverage (fraction of answered queries)")
    ax.set_ylabel("Accuracy (Top-1)")
    ax.set_title("Accuracy–Coverage Curve")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "accuracy_coverage.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


# ================================================================
# 新增可视化
# ================================================================

def plot_promotion_demotion_flow(per_query: pd.DataFrame):
    """
    提升/降级流向图（堆叠柱状图）
    展示不同阈值下的提升和降级数量
    """
    if per_query is None or per_query.empty:
        return
    
    thresholds = [1, 3, 5, 10, 20]  # 使用所有 K 值（除了50）
    
    promotions = []
    demotions = []
    
    for threshold in thresholds:
        # Promotion: initial > threshold, final <= threshold
        promoted = sum(1 for _, row in per_query.iterrows() 
                      if row['initial_rank'] > threshold and row['final_rank'] <= threshold)
        
        # Demotion: initial <= threshold, final > threshold
        demoted = sum(1 for _, row in per_query.iterrows() 
                     if row['initial_rank'] <= threshold and row['final_rank'] > threshold)
        
        promotions.append(promoted)
        demotions.append(demoted)
    
    # 绘图
    x = np.arange(len(thresholds))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, promotions, width, label='Promoted (↑ into top-K)', 
                   color='#2ca02c', alpha=0.8)
    bars2 = ax.bar(x + width/2, [-d for d in demotions], width, label='Demoted (↓ out of top-K)', 
                   color='#d62728', alpha=0.8)
    
    ax.set_xlabel('Threshold (Top-K)', fontsize=12)
    ax.set_ylabel('Number of Queries', fontsize=12)
    ax.set_title('Promotion/Demotion Analysis by Threshold', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'Top-{t}' for t in thresholds])
    ax.legend()
    ax.axhline(0, color='black', linewidth=0.8)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{abs(int(height))}',
                   ha='center', va='bottom' if height > 0 else 'top', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "promotion_demotion_flow.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


# ================================================================
# main
# ================================================================

def main():
    eval_mode = "realistic"
    print(f"--- visualize.py (mode = {eval_mode}) ---")
    print(f"Output paths:")
    print(f"  Figures: {FIGURE_DIR}")
    print(f"  Tables: {TABLE_DIR}")
    
    data = load_data(eval_mode)
    if data is None:
        return

    s1_results = data.get("s1_results")
    s2_results = data.get("s2_results")
    logs = data.get("logs", {})
    per_query = data.get("per_query")
    impact = data.get("reranking_impact")
    stage1_dist = data.get("stage1_dist")
    stage2_dist = data.get("stage2_dist")
    val_split = data.get("val_split")
    best_step = data.get("best_step")

    # 获取 Stage 2 best checkpoint 的数据（用于表格）
    s2_bucket = None
    if s2_results and best_step:
        s2_bucket = _get_stage2_bucket(s2_results[str(best_step)], TOP_K)

    print("\n[STEP 1] Generating Core Tables")
    print("="*60)
    generate_performance_comparison_table(s1_results, s2_results)
    if per_query is not None and s2_bucket:
        generate_failure_analysis_table(per_query, s2_bucket)
    if per_query is not None:
        generate_improvement_by_rank_table(per_query)
        generate_score_statistics_table(per_query)

    print("\n[STEP 2] Generating RAG-Specific Tables")
    print("="*60)
    if s1_results and per_query is not None:
        generate_ndcg_table(s1_results, per_query)
    if per_query is not None:
        generate_rank_percentile_table(per_query)
        generate_promotion_demotion_table(per_query)
        generate_calibration_error_table(per_query)
    if s1_results and s2_results:
        generate_latency_breakdown_table(s1_results, s2_results)
        generate_recall_improvement_table(s1_results, s2_results)

    print("\n[STEP 3] Generating Training Curves")
    print("="*60)
    if s1_results:
        plot_stage1_curves(s1_results, logs)
    plot_stage2_curves(s2_results, logs)
    plot_loss_curves_from_logs(logs)
    
    # 生成合并的 Recall 曲线图
    if s1_results and s2_results:
        plot_combined_recall_curves(s1_results, s2_results, logs)

    print("\n[STEP 4] Generating Analysis Plots")
    print("="*60)
    if stage1_dist is not None and stage2_dist is not None:
        plot_rank_distribution(stage1_dist, stage2_dist)
    if per_query is not None:
        plot_score_analysis(per_query)
        plot_calibration_and_coverage(per_query)

    print("\n[STEP 5] Generating Advanced Visualizations")
    print("="*60)
    if per_query is not None:
        plot_promotion_demotion_flow(per_query)

    print(f"\n{'='*60}")
    print("[DONE] All outputs generated:")
    print(f"  Figures: {FIGURE_DIR}")
    print(f"  Tables: {TABLE_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()