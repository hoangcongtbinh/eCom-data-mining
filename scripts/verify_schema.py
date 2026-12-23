"""
Verify Parquet deliverables against docs/DATA_CONTRACT.md.

The processed-stage schema below is intentionally aligned with the revised
leakage-aware TV1 Step 1-3 contract, including item-status and history-scope
columns. Extra columns are allowed for forward-compatible downstream files;
all listed columns and their exact Polars types are required.

Usage:
    python scripts/verify_schema.py
    python scripts/verify_schema.py --stage processed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl


SCHEMAS: dict[str, tuple[str, dict[str, pl.DataType]]] = {
    "products_meta": (
        "data/processed/products_meta.parquet",
        {
            "product_id": pl.Int64,
            "category_id": pl.Int64,
            "category_code": pl.String,
            "brand": pl.String,
            "price": pl.Float64,
            "total_views": pl.Int64,
            "total_carts": pl.Int64,
            "total_purchases": pl.Int64,
            "train_interactions": pl.Int64,
            "train_unique_users": pl.Int64,
            "item_status": pl.String,
            "eligible_for_training": pl.Boolean,
        },
    ),
    "users_features": (
        "data/processed/users_features.parquet",
        {
            "user_id": pl.Int64,
            "split": pl.String,
            "is_active_user": pl.Boolean,
            "activity_group": pl.String,
            "has_observed_history": pl.Boolean,
            "recency_days": pl.Float64,
            "frequency_sessions": pl.Int64,
            "total_sessions": pl.Int64,
            "monetary_total": pl.Float64,
            "total_events": pl.Int64,
            "view_count": pl.Int64,
            "cart_count": pl.Int64,
            "purchase_count": pl.Int64,
            "cart_abandonment_rate": pl.Float64,
            "avg_session_duration_mins": pl.Float64,
            "unique_items_count": pl.Int64,
            "unique_products": pl.Int64,
            "unique_categories": pl.Int64,
            "top_category": pl.String,
        },
    ),
    "sessions_baskets": (
        "data/processed/sessions_baskets.parquet",
        {
            "session_id": pl.String,
            "user_id": pl.Int64,
            "split": pl.String,
            "history_scope": pl.String,
            "session_start": pl.Datetime("us", "UTC"),
            "session_end": pl.Datetime("us", "UTC"),
            "duration_seconds": pl.Float64,
            "items_basket": pl.List(pl.Int64),
            "categories_basket": pl.List(pl.String),
            "item_sequence": pl.List(pl.Int64),
            "has_purchase": pl.Boolean,
        },
    ),
    "interactions_split": (
        "data/processed/interactions_split.parquet",
        {
            "user_id": pl.Int64,
            "product_id": pl.Int64,
            "split": pl.String,
            "split_part": pl.String,
            "interaction_score": pl.Float64,
            "event_counts": pl.Int32,
            "last_event_time": pl.Datetime("us", "UTC"),
            "item_status": pl.String,
            "eligible_for_training": pl.Boolean,
        },
    ),
}

CLUSTERING_SCHEMAS: dict[str, tuple[str, dict[str, pl.DataType]]] = {
    "user_clusters": (
        "data/clustering/user_clusters.parquet",
        {
            "user_id": pl.Int64,
            "split": pl.String,
            "cluster_id": pl.Int32,
            "cluster_name": pl.String,
            "distance_to_center": pl.Float64,
        },
    ),
}

RULES_SCHEMAS: dict[str, tuple[str, dict[str, pl.DataType]]] = {
    "rules_by_cluster": (
        "data/rules/rules_by_cluster.parquet",
        {
            "rule_id": pl.String,
            "cluster_id": pl.Int32,
            "antecedents": pl.String,
            "consequents": pl.String,
            "support": pl.Float64,
            "confidence": pl.Float64,
            "lift": pl.Float64,
            "rule_level": pl.String,
        },
    ),
    "seq_patterns_by_cluster": (
        "data/rules/seq_patterns_by_cluster.parquet",
        {
            "cluster_id": pl.Int32,
            "source_item": pl.Int64,
            "target_item": pl.Int64,
            "transition_prob": pl.Float64,
            "count": pl.Int64,
        },
    ),
}

RECS_SCHEMAS: dict[str, tuple[str, dict[str, pl.DataType]]] = {
    "candidates_val_test": (
        "data/recs/candidates_val_test.parquet",
        {
            "user_id": pl.Int64,
            "product_id": pl.Int64,
            "split": pl.String,
            "retrieval_rank": pl.Int32,
            "item_cf_score": pl.Float64,
            "als_score": pl.Float64,
            "rule_boost_score": pl.Float64,
            "hybrid_score": pl.Float64,
        },
    ),
    "recs_lgbm": (
        "data/recs/recs_lgbm.parquet",
        {
            "user_id": pl.Int64,
            "model_name": pl.String,
            "rank": pl.Int32,
            "product_id": pl.Int64,
            "final_score": pl.Float64,
            "is_hit": pl.Boolean,
            "explanation": pl.String,
        },
    ),
    "recs_output": (
        "data/recs/recs_output.parquet",
        {
            "user_id": pl.Int64,
            "model_name": pl.String,
            "rank": pl.Int32,
            "product_id": pl.Int64,
            "final_score": pl.Float64,
            "is_hit": pl.Boolean,
            "explanation": pl.String,
        },
    ),
    "eval_metrics": (
        "data/recs/eval_metrics.parquet",
        {
            "model_name": pl.String,
            "metric": pl.String,
            "user_group": pl.String,
            "score": pl.Float64,
        },
    ),
}


def verify_file(filepath: str, required_cols: dict[str, pl.DataType]) -> bool:
    print(f"[*] Kiem tra: {filepath}")
    if not Path(filepath).exists():
        print(f"[ERROR] Khong tim thay file: {filepath}")
        return False
    try:
        df = pl.scan_parquet(filepath)
        schema = df.collect_schema()
    except Exception as exc:
        print(f"[ERROR] Khong the doc file {filepath}: {exc}")
        return False

    missing_cols = [col for col in required_cols if col not in schema]
    type_mismatches = [
        f"{col} (mong doi: {expected}, thuc te: {schema[col]})"
        for col, expected in required_cols.items()
        if col in schema and schema[col] != expected
    ]

    if missing_cols:
        print(f"[ERROR] Thieu cac cot: {missing_cols}")
    if type_mismatches:
        print(f"[ERROR] Sai kieu du lieu: {type_mismatches}")

    if not missing_cols and not type_mismatches:
        row_count = df.select(pl.len()).collect().item()
        print(f"[OK] HOP LE! {filepath} ({row_count:,} dong) dung 100% Data Contract.")
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Parquet files against DATA_CONTRACT.md")
    parser.add_argument("--stage", choices=["processed", "clustering", "rules", "recs", "all"], default="processed")
    args = parser.parse_args()

    target_schemas: dict[str, tuple[str, dict[str, pl.DataType]]] = {}
    if args.stage in ("processed", "all"):
        target_schemas.update(SCHEMAS)
    if args.stage in ("clustering", "all"):
        target_schemas.update(CLUSTERING_SCHEMAS)
    if args.stage in ("rules", "all"):
        target_schemas.update(RULES_SCHEMAS)
    if args.stage in ("recs", "all"):
        target_schemas.update(RECS_SCHEMAS)

    all_ok = True
    for _, (path, cols) in target_schemas.items():
        if not verify_file(path, cols):
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
