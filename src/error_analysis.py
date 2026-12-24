"""
Week 14 — Error & Cold-Start Analysis (Step 6).
Compares model performance across user activity levels (cold-start vs active),
identifies best showcase hit cases for Live Demo/Slides, and diagnoses error modes.

Usage:
    python -m src.error_analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

from src.evaluate import hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k


MODEL_PRIORITY: dict[str, int] = {
    "lightgbm": 0,
    "hybrid": 1,
    "als": 2,
    "item_cf": 3,
    "popularity": 4,
}


def assign_activity_bucket(obs_events: int, cold_start_threshold: int = 3) -> str:
    if obs_events == 0:
        return "0. Zero-history (0)"
    if obs_events <= cold_start_threshold:
        return f"1. Few-shot (1-{cold_start_threshold})"
    if obs_events <= 15:
        return f"2. Medium ({cold_start_threshold + 1}-15)"
    if obs_events <= 30:
        return "3. High (16-30)"
    return "4. Power (>30)"


def run_error_analysis(
    interactions_path: str = "data/processed/interactions_split.parquet",
    products_path: str = "data/processed/products_meta.parquet",
    recs_path: str = "data/recs/recs_output.parquet",
    out_summary_path: str = "data/recs/error_analysis_summary.parquet",
    out_cases_path: str = "data/recs/showcase_cases.parquet",
    fig_path: str = "report/figures/05_error_coldstart_analysis.png",
    k: int = 10,
    cold_start_threshold: int = 3,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    interactions = pl.read_parquet(interactions_path)
    products = pl.read_parquet(products_path)
    recs = pl.read_parquet(recs_path)

    test_inter = interactions.filter(pl.col("split") == "test")

    obs_stats = (
        test_inter.filter(pl.col("split_part") == "observed_history")
        .group_by("user_id")
        .agg(
            [
                pl.col("event_counts").sum().alias("obs_events"),
                pl.col("product_id").n_unique().alias("obs_unique_items"),
            ]
        )
    )
    obs_map = {
        r["user_id"]: (int(r["obs_events"]), int(r["obs_unique_items"]))
        for r in obs_stats.iter_rows(named=True)
    }

    gt_df = (
        test_inter.filter(pl.col("split_part") == "target_future")
        .group_by("user_id")
        .agg(pl.col("product_id").alias("gt_items"))
    )
    gt_map = {r["user_id"]: set(r["gt_items"]) for r in gt_df.iter_rows(named=True)}

    # Category shift check: observed categories vs target_future categories
    inter_with_cat = test_inter.join(
        products.select(["product_id", "category_code"]), on="product_id", how="left"
    )
    obs_cats_df = (
        inter_with_cat.filter(pl.col("split_part") == "observed_history")
        .group_by("user_id")
        .agg(pl.col("category_code").unique().alias("obs_cats"))
    )
    gt_cats_df = (
        inter_with_cat.filter(pl.col("split_part") == "target_future")
        .group_by("user_id")
        .agg(pl.col("category_code").unique().alias("gt_cats"))
    )
    obs_cats_map = {r["user_id"]: set(r["obs_cats"]) for r in obs_cats_df.iter_rows(named=True)}
    gt_cats_map = {r["user_id"]: set(r["gt_cats"]) for r in gt_cats_df.iter_rows(named=True)}

    ordered_recs = (
        recs.sort(["model_name", "user_id", "rank"])
        .group_by(["model_name", "user_id"], maintain_order=True)
        .agg(pl.col("product_id").alias("rec_items"))
    )

    user_rows: list[dict] = []
    for row in ordered_recs.iter_rows(named=True):
        uid = row["user_id"]
        model_name = row["model_name"]
        rec_items = row["rec_items"]
        rel = gt_map.get(uid, set())
        if not rel:
            continue

        obs_events, obs_unique = obs_map.get(uid, (0, 0))
        bucket = assign_activity_bucket(obs_events, cold_start_threshold=cold_start_threshold)
        p_k = precision_at_k(rec_items, rel, k)
        r_k = recall_at_k(rec_items, rel, k)
        n_k = ndcg_at_k(rec_items, rel, k)
        h_k = hit_rate_at_k(rec_items, rel, k)

        obs_c = obs_cats_map.get(uid, set())
        gt_c = gt_cats_map.get(uid, set())
        cat_overlap = len(obs_c & gt_c) / max(len(gt_c), 1)

        user_rows.append(
            {
                "model_name": model_name,
                "user_id": uid,
                "obs_events": obs_events,
                "obs_unique_items": obs_unique,
                "activity_bucket": bucket,
                "gt_items_count": len(rel),
                "hits_at_k": sum(1 for item in rec_items[:k] if item in rel),
                "precision_at_k": round(p_k, 6),
                "recall_at_k": round(r_k, 6),
                "ndcg_at_k": round(n_k, 6),
                "hit_rate_at_k": round(h_k, 6),
                "category_overlap_ratio": round(cat_overlap, 4),
            }
        )

    user_eval_df = pl.DataFrame(user_rows)

    summary_df = (
        user_eval_df.group_by(["model_name", "activity_bucket"])
        .agg(
            [
                pl.len().alias("num_users"),
                pl.col("precision_at_k").mean().round(4).alias(f"Precision@{k}"),
                pl.col("recall_at_k").mean().round(4).alias(f"Recall@{k}"),
                pl.col("ndcg_at_k").mean().round(4).alias(f"NDCG@{k}"),
                pl.col("hit_rate_at_k").mean().round(4).alias(f"HitRate@{k}"),
                pl.col("category_overlap_ratio").mean().round(4).alias("avg_cat_overlap"),
            ]
        )
        .sort(["model_name", "activity_bucket"])
    )

    # Top showcase hit cases + failure cases with unique user_ids across models
    ranked_eval_df = user_eval_df.with_columns(
        pl.col("model_name")
        .replace_strict(MODEL_PRIORITY, default=99)
        .cast(pl.Int32)
        .alias("_model_prio")
    )
    top_hits = (
        ranked_eval_df.filter(pl.col("hits_at_k") > 0)
        .sort(
            ["ndcg_at_k", "hits_at_k", "_model_prio", "obs_events", "user_id"],
            descending=[True, True, False, True, False],
        )
        .unique(subset=["user_id"], keep="first", maintain_order=True)
        .head(10)
        .drop("_model_prio")
        .with_columns(pl.lit("showcase_hit").alias("case_type"))
    )
    top_hit_uids = top_hits["user_id"].to_list()
    miss_cases = (
        ranked_eval_df.filter(
            (pl.col("hits_at_k") == 0) & (~pl.col("user_id").is_in(top_hit_uids))
        )
        .sort(
            ["_model_prio", "obs_events", "category_overlap_ratio", "user_id"],
            descending=[False, False, False, False],
        )
        .unique(subset=["user_id"], keep="first", maintain_order=True)
        .head(10)
        .drop("_model_prio")
        .with_columns(pl.lit("error_miss").alias("case_type"))
    )
    cases_df = pl.concat([top_hits, miss_cases])

    Path(out_summary_path).parent.mkdir(parents=True, exist_ok=True)
    summary_df.write_parquet(out_summary_path, compression="snappy")
    cases_df.write_parquet(out_cases_path, compression="snappy")

    # Plot Error & Cold-Start chart
    plot_df = summary_df.to_pandas()
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sns.barplot(
        data=plot_df,
        x="activity_bucket",
        y=f"HitRate@{k}",
        hue="model_name",
        ax=axes[0],
    )
    axes[0].set_title(f"HitRate@{k} theo nhóm mức độ tương tác (Cold-start vs Active)", fontweight="bold")
    axes[0].set_xlabel("Nhóm User (theo số sự kiện observed_history)")
    axes[0].set_ylabel(f"HitRate@{k}")
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(
        data=plot_df,
        x="activity_bucket",
        y=f"NDCG@{k}",
        hue="model_name",
        ax=axes[1],
    )
    axes[1].set_title(f"NDCG@{k} theo nhóm mức độ tương tác", fontweight="bold")
    axes[1].set_xlabel("Nhóm User (theo số sự kiện observed_history)")
    axes[1].set_ylabel(f"NDCG@{k}")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved summary : {out_summary_path} ({summary_df.height} rows)")
    print(f"[OK] Saved cases   : {out_cases_path} ({cases_df.height} rows)")
    print(f"[OK] Saved figure  : {fig_path}")
    print("\n=== Error & Cold-Start Analysis Summary ===")
    print(summary_df)
    print("\n=== Top Showcase Hit Users (for Slide / Tab 4 Live Demo) ===")
    print(top_hits.select(["model_name", "user_id", "activity_bucket", "hits_at_k", "ndcg_at_k"]).head(5))

    return summary_df, cases_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Error & Cold-Start Analysis")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cold-start-threshold", type=int, default=3)
    args = parser.parse_args()
    run_error_analysis(k=args.k, cold_start_threshold=args.cold_start_threshold)


if __name__ == "__main__":
    main()
