"""
Evaluation framework (Precision@K, Recall@K, NDCG@K, HitRate@K) and
Popularity Baseline for Step 6.

Conforms to docs/DATA_CONTRACT.md:
  - Reads:  data/processed/interactions_split.parquet
  - Writes: data/recs/recs_output.parquet
            data/recs/eval_metrics.parquet

Usage:
    python -m src.evaluate
    python src/evaluate.py --split test --top-k 20
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import polars as pl


DEFAULT_KS: tuple[int, ...] = (5, 10, 20)


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of top-K recommended items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant items that appear in the top-K recommendations."""
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K with binary relevance."""
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    dcg = sum(
        1.0 / math.log2(idx + 2)
        for idx, item in enumerate(top_k)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K, else 0.0."""
    if not relevant or k <= 0:
        return 0.0
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0


def evaluate_recommendations(
    recs_df: pl.DataFrame,
    interactions_df: pl.DataFrame,
    split: str = "test",
    ks: tuple[int, ...] = DEFAULT_KS,
    cold_start_threshold: int = 3,
) -> pl.DataFrame:
    """
    Evaluate Top-K recommendations against target_future ground truth.

    Args:
        recs_df: DataFrame matching recs_output.parquet schema
                 (user_id, model_name, rank, product_id, ...).
        interactions_df: DataFrame matching interactions_split.parquet schema.
        split: Target evaluation split ('val' or 'test').
        ks: Cutoff values K to evaluate.
        cold_start_threshold: Max observed event_counts for 'cold_start' group.

    Returns:
        DataFrame matching eval_metrics.parquet schema:
        (model_name, metric, user_group, score).
    """
    split_df = interactions_df.filter(pl.col("split") == split)

    # Ground truth: target_future items per user
    gt_df = (
        split_df.filter(pl.col("split_part") == "target_future")
        .group_by("user_id")
        .agg(pl.col("product_id").alias("relevant_items"))
    )
    gt_map: dict[int, set[int]] = {
        row["user_id"]: set(row["relevant_items"])
        for row in gt_df.iter_rows(named=True)
    }

    # User activity segmentation based strictly on observed_history
    obs_counts_df = (
        split_df.filter(pl.col("split_part") == "observed_history")
        .group_by("user_id")
        .agg(pl.col("event_counts").sum().alias("obs_events"))
    )
    obs_map: dict[int, int] = {
        row["user_id"]: int(row["obs_events"])
        for row in obs_counts_df.iter_rows(named=True)
    }

    # Ordered recommendations per (model_name, user_id)
    ordered_recs = (
        recs_df.sort(["model_name", "user_id", "rank"])
        .group_by(["model_name", "user_id"], maintain_order=True)
        .agg(pl.col("product_id").alias("rec_items"))
    )

    models = ordered_recs.select("model_name").unique().sort("model_name")["model_name"].to_list()
    metric_rows: list[dict] = []

    for model_name in models:
        model_recs = ordered_recs.filter(pl.col("model_name") == model_name)
        user_recs_map: dict[int, list[int]] = {
            row["user_id"]: row["rec_items"]
            for row in model_recs.iter_rows(named=True)
        }

        eval_users = [uid for uid, rel in gt_map.items() if rel]
        groups: dict[str, list[int]] = {
            "all": eval_users,
            "warm_users": [uid for uid in eval_users if obs_map.get(uid, 0) > 0],
            "zero_history": [uid for uid in eval_users if obs_map.get(uid, 0) == 0],
            "cold_start": [uid for uid in eval_users if obs_map.get(uid, 0) <= cold_start_threshold],
            "active_users": [uid for uid in eval_users if obs_map.get(uid, 0) > cold_start_threshold],
        }

        for group_name, uids in groups.items():
            if not uids:
                continue
            for k in ks:
                p_scores = []
                r_scores = []
                n_scores = []
                h_scores = []
                for uid in uids:
                    recs = user_recs_map.get(uid, [])
                    rel = gt_map[uid]
                    p_scores.append(precision_at_k(recs, rel, k))
                    r_scores.append(recall_at_k(recs, rel, k))
                    n_scores.append(ndcg_at_k(recs, rel, k))
                    h_scores.append(hit_rate_at_k(recs, rel, k))

                n_u = len(uids)
                for metric_label, vals in (
                    (f"Precision@{k}", p_scores),
                    (f"Recall@{k}", r_scores),
                    (f"NDCG@{k}", n_scores),
                    (f"HitRate@{k}", h_scores),
                ):
                    metric_rows.append(
                        {
                            "model_name": model_name,
                            "metric": metric_label,
                            "user_group": group_name,
                            "score": round(sum(vals) / n_u, 6),
                        }
                    )

    return pl.DataFrame(
        metric_rows,
        schema={
            "model_name": pl.String,
            "metric": pl.String,
            "user_group": pl.String,
            "score": pl.Float64,
        },
    )


def run_popularity_baseline(
    interactions_df: pl.DataFrame,
    split: str = "test",
    top_k: int = 20,
    exclude_seen: bool = True,
) -> pl.DataFrame:
    """
    Global Popularity Baseline trained strictly on split == 'train'.
    Recommends top-K popular items (optionally excluding observed_history items).
    """
    # Compute popularity from train split only (zero data leakage)
    pop_df = (
        interactions_df.filter(pl.col("split") == "train")
        .group_by("product_id")
        .agg(
            [
                pl.col("interaction_score").sum().alias("pop_score"),
                pl.col("event_counts").sum().alias("pop_events"),
            ]
        )
        .sort(["pop_score", "pop_events", "product_id"], descending=[True, True, False])
    )
    ranked_items = list(zip(pop_df["product_id"].to_list(), pop_df["pop_score"].to_list()))

    split_df = interactions_df.filter(pl.col("split") == split)
    target_users = (
        split_df.select("user_id").unique().sort("user_id")["user_id"].to_list()
    )

    # Observed items per user (to filter out already-seen items if exclude_seen=True)
    obs_df = (
        split_df.filter(pl.col("split_part") == "observed_history")
        .group_by("user_id")
        .agg(pl.col("product_id").alias("obs_items"))
    )
    obs_map = {r["user_id"]: set(r["obs_items"]) for r in obs_df.iter_rows(named=True)}

    # Ground truth for is_hit flag
    gt_df = (
        split_df.filter(pl.col("split_part") == "target_future")
        .group_by("user_id")
        .agg(pl.col("product_id").alias("gt_items"))
    )
    gt_map = {r["user_id"]: set(r["gt_items"]) for r in gt_df.iter_rows(named=True)}

    rows: list[dict] = []
    for uid in target_users:
        seen = obs_map.get(uid, set()) if exclude_seen else set()
        gt = gt_map.get(uid, set())
        rank = 0
        for pid, score in ranked_items:
            if pid in seen:
                continue
            rank += 1
            rows.append(
                {
                    "user_id": uid,
                    "model_name": "popularity",
                    "rank": rank,
                    "product_id": pid,
                    "final_score": round(float(score), 4),
                    "is_hit": pid in gt,
                    "explanation": "Top san pham pho bien toan san (Train)",
                }
            )
            if rank >= top_k:
                break

    return pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int64,
            "model_name": pl.String,
            "rank": pl.Int32,
            "product_id": pl.Int64,
            "final_score": pl.Float64,
            "is_hit": pl.Boolean,
            "explanation": pl.String,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Popularity Baseline & Evaluation Framework")
    parser.add_argument(
        "--interactions",
        type=str,
        default="data/processed/interactions_split.parquet",
        help="Path to interactions_split.parquet",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--recs-input",
        type=str,
        default=None,
        help="Existing recs_output.parquet to evaluate all models instead of running only Popularity Baseline",
    )
    parser.add_argument("--out-recs", type=str, default="data/recs/recs_output.parquet")
    parser.add_argument("--out-metrics", type=str, default="data/recs/eval_metrics.parquet")
    args = parser.parse_args()

    interactions_df = pl.read_parquet(args.interactions)

    if args.recs_input:
        recs_df = pl.read_parquet(args.recs_input)
        models = sorted(recs_df["model_name"].unique().to_list())
        print(f"[*] Loaded {recs_df.height:,} rows from {args.recs_input} (models={models})")
    else:
        print(f"[*] Running Popularity Baseline on split='{args.split}' (top_k={args.top_k})...")
        recs_df = run_popularity_baseline(interactions_df, split=args.split, top_k=args.top_k)

        out_recs_path = Path(args.out_recs)
        out_recs_path.parent.mkdir(parents=True, exist_ok=True)
        recs_df.write_parquet(out_recs_path, compression="snappy")
        print(f"[OK] Saved: {out_recs_path} ({recs_df.height:,} rows)")

    print("[*] Evaluating recommendations across K=(5, 10, 20)...")
    metrics_df = evaluate_recommendations(recs_df, interactions_df, split=args.split, ks=DEFAULT_KS)

    out_metrics_path = Path(args.out_metrics)
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.write_parquet(out_metrics_path, compression="snappy")

    print(f"[OK] Saved: {out_metrics_path} ({metrics_df.height:,} rows)")
    for grp in ("all", "warm_users", "zero_history", "active_users"):
        sub = metrics_df.filter(
            (pl.col("user_group") == grp) & (pl.col("metric").str.ends_with("@10"))
        )
        if not sub.is_empty():
            print(f"\n=== Benchmark Summary @10 (user_group == '{grp}') ===")
            print(sub.pivot(on="metric", index="model_name", values="score").sort("model_name"))


if __name__ == "__main__":
    main()
