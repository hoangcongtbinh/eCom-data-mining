"""
Script: eval_step5_ablation.py
Mục đích:
  Đánh giá Ablation Study cho Step 5 (Association Rules + Sequential Patterns)
  trên tập Validation (8,000 users) và Test (8,000 users) thật:
    - Baseline (Without Step 5 Rules): Xếp hạng theo độ phổ biến (Popularity).
    - Full Pipeline (With Step 5 Rules): Kết hợp Popularity + rule_boost_score từ src/rule_scorer.py.

  Tính Precision@10, Recall@10, NDCG@10, HitRate@10 trên:
    - Toàn bộ tập val / test
    - Phân rã theo 4 cụm khách hàng
    - Phân rã theo nhóm user activity (cold_start_few_shot, low, medium, high)

  Xuất kết quả ra: report/task3_Hoang/step5_ablation_metrics.json
"""

from __future__ import annotations

import gc
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.rule_scorer import RuleScorer


def compute_metrics_at_k(ranked_items: list[int], ground_truth: set[int], k: int = 10) -> tuple[float, float, float, float]:
    """Tính Precision@K, Recall@K, NDCG@K, HitRate@K cho 1 user."""
    if not ground_truth:
        return 0.0, 0.0, 0.0, 0.0

    top_k = ranked_items[:k]
    hits = [1 if item in ground_truth else 0 for item in top_k]
    num_hits = sum(hits)

    precision = num_hits / k
    recall = num_hits / len(ground_truth)
    hit_rate = 1.0 if num_hits > 0 else 0.0

    dcg = sum(h / math.log2(idx + 2) for idx, h in enumerate(hits))
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return precision, recall, ndcg, hit_rate


def get_activity_group(n_obs: int) -> str:
    if n_obs <= 2:
        return "cold_start_few_shot"
    elif n_obs <= 5:
        return "low_activity"
    elif n_obs <= 15:
        return "medium_activity"
    return "high_activity"


def evaluate_split(
    split_name: str,
    inter_path: Path,
    clusters_df: pl.DataFrame,
    top_candidates: list[int],
    pop_scores: dict[int, float],
    scorer: RuleScorer,
    alpha: float = 0.5,
    k: int = 10,
) -> dict:
    """Đánh giá Baseline vs Full Pipeline trên 1 tập (val hoặc test)."""
    print(f"\n[*] Đang đánh giá tập '{split_name}'...")
    split_df = (
        pl.scan_parquet(inter_path)
        .filter(pl.col("split") == split_name)
        .select(["user_id", "product_id", "split_part"])
        .collect()
    )

    obs_df = (
        split_df.filter(pl.col("split_part") == "observed_history")
        .group_by("user_id")
        .agg(pl.col("product_id").alias("observed_items"))
    )
    tgt_df = (
        split_df.filter(pl.col("split_part") == "target_future")
        .group_by("user_id")
        .agg(pl.col("product_id").alias("target_items"))
    )

    split_clusters = (
        clusters_df.filter(pl.col("split") == split_name)
        if "split" in clusters_df.columns
        else clusters_df
    )
    users_df = (
        tgt_df.join(obs_df, on="user_id", how="left")
        .join(split_clusters, on="user_id", how="inner")
    )

    del split_df, obs_df, tgt_df
    gc.collect()

    # Lưu trữ kết quả theo nhóm
    metrics_agg = {
        "overall": {"baseline": [], "full": []},
        "by_cluster": defaultdict(lambda: {"baseline": [], "full": []}),
        "by_activity": defaultdict(lambda: {"baseline": [], "full": []}),
    }

    for row in users_df.iter_rows(named=True):
        obs_items = row["observed_items"] if row["observed_items"] is not None else []
        gt_set = set(row["target_items"])
        cname = row["cluster_name"]
        cid = int(row["cluster_id"])
        act_group = get_activity_group(len(obs_items))

        # Baseline: xếp hạng theo popularity
        base_ranked = top_candidates  # đã sắp xếp giảm dần theo popularity
        base_m = compute_metrics_at_k(base_ranked, gt_set, k=k)

        # Full Pipeline: kết hợp Popularity + Rule Boost
        rule_scores = scorer.score(obs_items, top_candidates, cid)
        full_ranked = sorted(
            top_candidates,
            key=lambda pid: pop_scores[pid] + alpha * rule_scores.get(pid, 0.0),
            reverse=True,
        )
        full_m = compute_metrics_at_k(full_ranked, gt_set, k=k)

        metrics_agg["overall"]["baseline"].append(base_m)
        metrics_agg["overall"]["full"].append(full_m)
        metrics_agg["by_cluster"][cname]["baseline"].append(base_m)
        metrics_agg["by_cluster"][cname]["full"].append(full_m)
        metrics_agg["by_activity"][act_group]["baseline"].append(base_m)
        metrics_agg["by_activity"][act_group]["full"].append(full_m)

    def summarize(tuples_list: list[tuple[float, float, float, float]]) -> dict[str, float]:
        if not tuples_list:
            return {"Precision@10": 0.0, "Recall@10": 0.0, "NDCG@10": 0.0, "HitRate@10": 0.0, "n_users": 0}
        arr = np.array(tuples_list)
        return {
            "Precision@10": round(float(arr[:, 0].mean()), 6),
            "Recall@10": round(float(arr[:, 1].mean()), 6),
            "NDCG@10": round(float(arr[:, 2].mean()), 6),
            "HitRate@10": round(float(arr[:, 3].mean()), 6),
            "n_users": int(len(tuples_list)),
        }

    result = {
        "overall": {
            "baseline": summarize(metrics_agg["overall"]["baseline"]),
            "full_with_step5": summarize(metrics_agg["overall"]["full"]),
        },
        "by_cluster": {
            cname: {
                "baseline": summarize(vals["baseline"]),
                "full_with_step5": summarize(vals["full"]),
            }
            for cname, vals in sorted(metrics_agg["by_cluster"].items())
        },
        "by_activity": {
            agroup: {
                "baseline": summarize(vals["baseline"]),
                "full_with_step5": summarize(vals["full"]),
            }
            for agroup, vals in sorted(metrics_agg["by_activity"].items())
        },
    }

    del users_df, metrics_agg
    gc.collect()
    return result


def main() -> None:
    inter_path = BASE_DIR / "data" / "processed" / "interactions_split.parquet"
    meta_path = BASE_DIR / "data" / "processed" / "products_meta.parquet"
    clusters_path = BASE_DIR / "data" / "clustering" / "user_clusters.parquet"
    out_path = BASE_DIR / "report" / "task3_Hoang" / "step5_ablation_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Lấy Top-100 sản phẩm phổ biến nhất trong train làm tập ứng viên
    top_prod_df = (
        pl.scan_parquet(meta_path)
        .filter(pl.col("eligible_for_training") == True)
        .sort("train_interactions", descending=True)
        .head(100)
        .select(["product_id", "train_interactions"])
        .collect()
    )
    top_candidates = top_prod_df["product_id"].to_list()
    max_inter = float(top_prod_df["train_interactions"].max())
    pop_scores = {
        int(r["product_id"]): float(r["train_interactions"]) / max_inter
        for r in top_prod_df.iter_rows(named=True)
    }

    clusters_df = pl.read_parquet(clusters_path).select(
        ["user_id", "split", "cluster_id", "cluster_name"]
    )
    scorer = RuleScorer(
        rules_path=BASE_DIR / "data" / "rules" / "rules_by_cluster.parquet",
        seq_path=BASE_DIR / "data" / "rules" / "seq_patterns_by_cluster.parquet",
    )

    val_res = evaluate_split("val", inter_path, clusters_df, top_candidates, pop_scores, scorer)
    test_res = evaluate_split("test", inter_path, clusters_df, top_candidates, pop_scores, scorer)

    final_output = {"val": val_res, "test": test_res}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Đã lưu kết quả Ablation Study tại: {out_path}")
    print("\n--- TÓM TẮT KẾT QUẢ TEST SET ---")
    print("Baseline:", final_output["test"]["overall"]["baseline"])
    print("Full (+Step 5):", final_output["test"]["overall"]["full_with_step5"])


if __name__ == "__main__":
    main()
