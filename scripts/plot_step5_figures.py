"""
Script: plot_step5_figures.py
Mục đích:
  Xuất 3 biểu đồ PNG chất lượng cao (300 DPI) cho Báo cáo & Slide Step 5:
    1. rules_distribution_by_cluster.png
    2. top_rules_lift_confidence.png
    3. ablation_ndcg_hitrate_comparison.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.enable_last_resort"] = False
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "report" / "task3_Hoang" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_rules_distribution(rules_df: pl.DataFrame, seq_df: pl.DataFrame, clusters_df: pl.DataFrame) -> None:
    cluster_names = (
        clusters_df.select(["cluster_id", "cluster_name"])
        .unique()
        .sort("cluster_id")
    )
    cids = cluster_names["cluster_id"].to_list()
    cnames = [f"C{cid}: {name}" for cid, name in zip(cids, cluster_names["cluster_name"].to_list())]

    cat_counts = [
        rules_df.filter((pl.col("cluster_id") == cid) & (pl.col("rule_level") == "category")).height
        for cid in cids
    ]
    item_counts = [
        rules_df.filter((pl.col("cluster_id") == cid) & (pl.col("rule_level") == "item")).height
        for cid in cids
    ]
    seq_counts = [
        seq_df.filter(pl.col("cluster_id") == cid).height
        for cid in cids
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(cids))
    w = 0.35

    b1 = ax1.bar(x - w / 2, cat_counts, width=w, label="Category Rules", color="#4C72B0")
    b2 = ax1.bar(x + w / 2, item_counts, width=w, label="Item Rules", color="#DD8452")
    ax1.set_title("Association Rules (FP-Growth) by Cluster", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cnames, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Number of Rules")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", va="bottom", fontsize=8)

    b3 = ax2.bar(x, seq_counts, width=0.5, color="#55A868")
    ax2.set_title("Sequential Patterns (A -> B, count >= 5) by Cluster", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cnames, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("Number of Transitions")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 100, f"{int(h):,}", ha="center", va="bottom", fontsize=8)

    fig.savefig(FIG_DIR / "rules_distribution_by_cluster.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_top_rules(rules_df: pl.DataFrame, meta_df: pl.DataFrame) -> None:
    meta_map = {
        str(r["product_id"]): f"{r['category_code'] or 'unknown'} ({r['brand'] or 'n/a'})"
        for r in meta_df.iter_rows(named=True)
    }

    top10 = rules_df.sort("lift", descending=True).head(10)
    labels = []
    lifts = []
    confs = []
    for r in top10.iter_rows(named=True):
        ant = r["antecedents"].split(",")[0]
        con = r["consequents"].split(",")[0]
        if r["rule_level"] == "item":
            ant_lbl = meta_map.get(ant, ant).split(".")[-1]
            con_lbl = meta_map.get(con, con).split(".")[-1]
        else:
            ant_lbl = ant.split(".")[-1]
            con_lbl = con.split(".")[-1]
        labels.append(f"C{r['cluster_id']}: {ant_lbl} -> {con_lbl}")
        lifts.append(r["lift"])
        confs.append(r["confidence"])

    labels = labels[::-1]
    lifts = lifts[::-1]
    confs = confs[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(labels))
    bars = ax.barh(y, lifts, color="#4C72B0", height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Lift")
    ax.set_title("Top 10 Association Rules by Lift (with Confidence)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, conf in zip(bars, confs):
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2, f"Lift={w:.1f} | Conf={conf:.2f}", va="center", fontsize=8)

    fig.savefig(FIG_DIR / "top_rules_lift_confidence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(metrics_path: Path) -> None:
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    by_cluster = data["test"]["by_cluster"]
    clusters = list(by_cluster.keys())
    base_ndcg = [by_cluster[c]["baseline"]["NDCG@10"] for c in clusters]
    full_ndcg = [by_cluster[c]["full_with_step5"]["NDCG@10"] for c in clusters]
    base_hr = [by_cluster[c]["baseline"]["HitRate@10"] for c in clusters]
    full_hr = [by_cluster[c]["full_with_step5"]["HitRate@10"] for c in clusters]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(clusters))
    w = 0.35

    ax1.bar(x - w / 2, base_ndcg, width=w, label="Baseline (No Rules)", color="#8C8C8C")
    ax1.bar(x + w / 2, full_ndcg, width=w, label="Full (+Step 5 Rules)", color="#4C72B0")
    ax1.set_title("Test Set NDCG@10 by Cluster", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(clusters, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("NDCG@10")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(x - w / 2, base_hr, width=w, label="Baseline (No Rules)", color="#8C8C8C")
    ax2.bar(x + w / 2, full_hr, width=w, label="Full (+Step 5 Rules)", color="#55A868")
    ax2.set_title("Test Set HitRate@10 by Cluster", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(clusters, rotation=15, ha="right", fontsize=8)
    ax2.set_ylabel("HitRate@10")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.savefig(FIG_DIR / "ablation_ndcg_hitrate_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rules_df = pl.read_parquet(BASE_DIR / "data" / "rules" / "rules_by_cluster.parquet")
    seq_df = pl.read_parquet(BASE_DIR / "data" / "rules" / "seq_patterns_by_cluster.parquet")
    clusters_df = pl.read_parquet(BASE_DIR / "data" / "clustering" / "user_clusters.parquet")
    if "split" in clusters_df.columns:
        clusters_df = clusters_df.filter(pl.col("split") == "train")
    meta_df = pl.read_parquet(BASE_DIR / "data" / "processed" / "products_meta.parquet").select([
        "product_id", "category_code", "brand"
    ])
    metrics_path = BASE_DIR / "report" / "task3_Hoang" / "step5_ablation_metrics.json"

    plot_rules_distribution(rules_df, seq_df, clusters_df)
    plot_top_rules(rules_df, meta_df)
    plot_ablation(metrics_path)
    print(f"[OK] Đã xuất 3 biểu đồ 300 DPI tại: {FIG_DIR}")


if __name__ == "__main__":
    main()
