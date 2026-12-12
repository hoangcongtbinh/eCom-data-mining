"""Build the TV1 Step 1-3 datasets from normalized REES46 events.

The pipeline intentionally separates three concerns:

1. ``events_normalized.parquet`` contains every valid event plus Bot/Crawler
   audit flags. Low-activity users and rare/unseen products are not deleted
   here; flagged bot users are excluded from modeling outputs.
2. User splitting happens before activity labels and item eligibility are
   calculated.  Validation and test activity is based only on observed
   history.
3. The four contract outputs are derived from the split-aware event table.

The script is designed for the normalized Parquet produced by
``scripts/normalize_raw.py``.  It uses Polars so it can run in the project
virtual environment even when DuckDB's native extension is unavailable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import polars as pl


REQUIRED_EVENT_COLUMNS = {
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
    "is_bot",
}
EVENT_TYPES = {"view", "cart", "purchase", "remove_from_cart"}
SCORED_EVENT_TYPES = {"view", "cart", "purchase"}
SPLITS = ("train", "val", "test")
SESSION_GAP_SECONDS = 30 * 60
ACTIVE_EVENT_THRESHOLD = 5


def _absolute(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    """Collect with streaming enabled where supported by the Polars version."""

    return lf.collect(engine="streaming")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def load_events(path: Path) -> pl.LazyFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Normalized events file not found: {path}")

    lf = pl.scan_parquet(path)
    schema = set(lf.collect_schema().names())
    missing = sorted(REQUIRED_EVENT_COLUMNS - schema)
    if missing:
        raise ValueError(f"Missing normalized event columns: {missing}")

    # Bot flags are created during normalization from valid full-period
    # behavior. Keep the audit rows in normalized Parquet, but do not allow
    # flagged users into Step 1-3 modeling outputs.
    return lf.filter(~pl.col("is_bot").fill_null(False)).select(
        sorted(REQUIRED_EVENT_COLUMNS - {"is_bot"})
    )


def assign_users(
    events: pl.LazyFrame,
    *,
    max_users: int,
    seed: int,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Create a behavior-independent deterministic User split.

    User IDs are ranked by a deterministic hash before sampling/splitting.  No
    event count, item count, or target-future information is used here.
    """

    users = _collect(events.select("user_id").unique())
    if users.is_empty():
        raise ValueError("No valid users found in normalized events")

    users = (
        users.with_columns(pl.col("user_id").hash(seed=seed).alias("__rank"))
        .sort("__rank")
        .drop("__rank")
    )
    all_user_count = users.height
    if max_users > 0 and all_user_count > max_users:
        users = users.head(max_users)

    selected_count = users.height
    train_end = math.floor(selected_count * 0.8)
    val_end = train_end + math.floor(selected_count * 0.1)
    if selected_count >= 3:
        train_end = max(1, train_end)
        val_end = max(train_end + 1, val_end)
        val_end = min(val_end, selected_count - 1)

    assignments = (
        users.with_row_index("__split_index")
        .with_columns(
            pl.when(pl.col("__split_index") < train_end)
            .then(pl.lit("train"))
            .when(pl.col("__split_index") < val_end)
            .then(pl.lit("val"))
            .otherwise(pl.lit("test"))
            .alias("split")
        )
        .drop("__split_index")
    )

    counts = {
        split: assignments.filter(pl.col("split") == split).height
        for split in SPLITS
    }
    return assignments, {
        "all_valid_users_before_sampling": all_user_count,
        "selected_users": selected_count,
        "sample_limit": max_users,
        "seed": seed,
        "split_user_counts": counts,
        "sampling_note": (
            "Sampling and splitting use only user_id hash order; event counts "
            "are not used, so future behavior cannot affect membership."
        ),
    }


def add_split_and_sessions(
    events: pl.LazyFrame,
    assignments: pl.DataFrame,
) -> pl.DataFrame:
    """Attach split, temporal role, and full-history session IDs."""

    split_lf = assignments.lazy()
    event_type_order = (
        pl.when(pl.col("event_type") == "view")
        .then(0)
        .when(pl.col("event_type") == "cart")
        .then(1)
        .when(pl.col("event_type") == "purchase")
        .then(2)
        .otherwise(3)
        .alias("__event_type_order")
    )

    ordered = (
        events.join(split_lf, on="user_id", how="inner")
        .with_columns(event_type_order)
        .sort(
            [
                "user_id",
                "event_time",
                "__event_type_order",
                "product_id",
                "category_id",
                "user_session",
            ],
            nulls_last=True,
        )
        .with_columns(
            [
                pl.col("event_time")
                .cum_count()
                .over("user_id")
                .sub(1)
                .cast(pl.Int64)
                .alias("__event_pos"),
                pl.len().over("user_id").cast(pl.Int64).alias("__user_event_count"),
                pl.col("event_time").shift(1).over("user_id").alias("__prev_event_time"),
            ]
        )
        .with_columns(
            (
                (pl.col("event_time") - pl.col("__prev_event_time"))
                .dt.total_seconds()
                .fill_null(float("inf"))
                > SESSION_GAP_SECONDS
            ).alias("__session_break")
        )
        .with_columns(
            pl.col("__session_break")
            .cast(pl.Int64)
            .cum_sum()
            .over("user_id")
            .sub(1)
            .cast(pl.Int64)
            .alias("__session_index")
        )
        .with_columns(
            pl.concat_str(
                [pl.col("user_id"), pl.col("__session_index")], separator="_"
            ).alias("session_id")
        )
        .with_columns(
            pl.when(pl.col("split") == "train")
            .then(pl.col("__user_event_count"))
            .when(pl.col("__user_event_count") <= 1)
            .then(pl.lit(0))
            .otherwise(
                (pl.col("__user_event_count") * 0.7)
                .floor()
                .cast(pl.Int64)
            )
            .alias("__observed_count")
        )
        .with_columns(
            pl.when(pl.col("split") == "train")
            .then(pl.lit("full"))
            .when(pl.col("__event_pos") < pl.col("__observed_count"))
            .then(pl.lit("observed_history"))
            .otherwise(pl.lit("target_future"))
            .alias("split_part")
        )
        .with_columns(
            pl.when(pl.col("split") == "train")
            .then(pl.lit("full"))
            .when(pl.col("split_part") == "observed_history")
            .then(pl.lit("observed_history"))
            .otherwise(pl.lit("target_future"))
            .alias("history_scope")
        )
    )

    return _collect(ordered).drop(
        [
            "__event_type_order",
            "__prev_event_time",
            "__session_break",
            "__session_index",
            "__observed_count",
        ]
    )


def _allowed_events(events: pl.DataFrame) -> pl.DataFrame:
    return events.filter(
        (pl.col("split") == "train")
        | ((pl.col("split").is_in(["val", "test"])) & (pl.col("split_part") == "observed_history"))
    )


def build_sessions(events: pl.DataFrame) -> pl.DataFrame:
    """Build full Train sessions and observed-only Val/Test sessions."""

    allowed = _allowed_events(events)
    return (
        allowed.group_by(
            ["session_id", "user_id", "split", "history_scope"],
            maintain_order=True,
        )
        .agg(
            [
                pl.col("event_time").min().alias("session_start"),
                pl.col("event_time").max().alias("session_end"),
                (
                    (pl.col("event_time").max() - pl.col("event_time").min())
                    .dt.total_seconds()
                    .cast(pl.Float64)
                ).alias("duration_seconds"),
                pl.col("product_id").unique(maintain_order=True).alias("items_basket"),
                pl.col("category_code")
                .unique(maintain_order=True)
                .alias("categories_basket"),
                pl.col("product_id").alias("item_sequence"),
                (pl.col("event_type") == "purchase").any().alias("has_purchase"),
            ]
        )
        .sort(["user_id", "session_start", "session_id"])
    )


def _activity_group() -> pl.Expr:
    total = pl.col("total_events")
    return (
        pl.when(total == 0)
        .then(pl.lit("zero_history"))
        .when(total <= 4)
        .then(pl.lit("cold_start_few_shot"))
        .when(total <= 9)
        .then(pl.lit("low_activity"))
        .when(total <= 29)
        .then(pl.lit("medium_activity"))
        .otherwise(pl.lit("high_activity"))
        .alias("activity_group")
    )


def build_user_features(
    events: pl.DataFrame,
    sessions: pl.DataFrame,
    assignments: pl.DataFrame,
) -> pl.DataFrame:
    allowed = _allowed_events(events)
    split_end = allowed.group_by("split").agg(
        pl.col("event_time").max().alias("__observation_end")
    )

    if allowed.is_empty():
        aggregates = pl.DataFrame(
            schema={"user_id": pl.Int64, "split": pl.String}
        )
    else:
        aggregates = (
            allowed.group_by(["user_id", "split"], maintain_order=True)
            .agg(
                [
                    pl.col("event_time").max().alias("__last_event_time"),
                    pl.len().cast(pl.Int64).alias("total_events"),
                    (pl.col("event_type") == "view")
                    .sum()
                    .cast(pl.Int64)
                    .alias("view_count"),
                    (pl.col("event_type") == "cart")
                    .sum()
                    .cast(pl.Int64)
                    .alias("cart_count"),
                    (pl.col("event_type") == "purchase")
                    .sum()
                    .cast(pl.Int64)
                    .alias("purchase_count"),
                    pl.when(pl.col("event_type") == "purchase")
                    .then(pl.col("price"))
                    .otherwise(0.0)
                    .sum()
                    .cast(pl.Float64)
                    .alias("monetary_total"),
                    pl.col("product_id").n_unique().cast(pl.Int64).alias("unique_items_count"),
                    pl.col("product_id").n_unique().cast(pl.Int64).alias("unique_products"),
                    pl.col("category_code")
                    .n_unique()
                    .cast(pl.Int64)
                    .alias("unique_categories"),
                    pl.col("category_code").mode().first().alias("top_category"),
                ]
            )
            .join(split_end, on="split", how="left")
            .with_columns(
                (
                    (pl.col("__observation_end") - pl.col("__last_event_time"))
                    .dt.total_seconds()
                    / 86400.0
                )
                .cast(pl.Float64)
                .alias("recency_days")
            )
            .drop(["__last_event_time", "__observation_end"])
        )

    session_features = (
        sessions.group_by("user_id")
        .agg(
            [
                pl.col("session_id").n_unique().cast(pl.Int64).alias("frequency_sessions"),
                pl.col("session_id").n_unique().cast(pl.Int64).alias("total_sessions"),
                pl.col("duration_seconds")
                .mean()
                .fill_null(0.0)
                .truediv(60.0)
                .cast(pl.Float64)
                .alias("avg_session_duration_mins"),
            ]
        )
        if not sessions.is_empty()
        else pl.DataFrame(
            schema={
                "user_id": pl.Int64,
                "frequency_sessions": pl.Int64,
                "total_sessions": pl.Int64,
                "avg_session_duration_mins": pl.Float64,
            }
        )
    )

    features = assignments.join(aggregates, on=["user_id", "split"], how="left")
    features = features.join(session_features, on="user_id", how="left")

    integer_columns = [
        "total_events",
        "view_count",
        "cart_count",
        "purchase_count",
        "unique_items_count",
        "unique_products",
        "unique_categories",
        "frequency_sessions",
        "total_sessions",
    ]
    for column in integer_columns:
        features = features.with_columns(
            pl.col(column).fill_null(0).cast(pl.Int64).alias(column)
        )

    features = features.with_columns(
        [
            pl.col("monetary_total").fill_null(0.0).cast(pl.Float64),
            pl.col("recency_days").fill_null(0.0).clip(0.0).cast(pl.Float64),
            pl.col("avg_session_duration_mins")
            .fill_null(0.0)
            .clip(0.0)
            .cast(pl.Float64),
            pl.col("top_category").fill_null("unknown").cast(pl.String),
        ]
    ).with_columns(
        [
            (
                (
                    pl.col("cart_count") - pl.col("purchase_count")
                ).clip(0, None)
                / pl.max_horizontal(pl.col("cart_count"), pl.lit(1))
            )
            .clip(0.0, 1.0)
            .cast(pl.Float64)
            .alias("cart_abandonment_rate"),
            (pl.col("total_events") >= ACTIVE_EVENT_THRESHOLD).alias("is_active_user"),
            (pl.col("total_events") > 0).alias("has_observed_history"),
            _activity_group(),
        ]
    )

    return features.select(
        [
            "user_id",
            "split",
            "is_active_user",
            "activity_group",
            "has_observed_history",
            "total_events",
            "recency_days",
            "frequency_sessions",
            "total_sessions",
            "monetary_total",
            "view_count",
            "cart_count",
            "purchase_count",
            "cart_abandonment_rate",
            "avg_session_duration_mins",
            "unique_items_count",
            "unique_products",
            "unique_categories",
            "top_category",
        ]
    ).sort(["split", "user_id"])


def build_products(events: pl.DataFrame) -> pl.DataFrame:
    interaction_events = events.filter(pl.col("event_type").is_in(SCORED_EVENT_TYPES))
    train_events = interaction_events.filter(
        (pl.col("split") == "train") & (pl.col("split_part") == "full")
    )

    catalog = events.group_by("product_id", maintain_order=True).agg(
        [
            pl.col("category_id").first().cast(pl.Int64).alias("category_id"),
            pl.col("category_code").mode().first().fill_null("unknown").alias("category_code"),
            pl.col("brand").mode().first().fill_null("unknown").alias("brand"),
            pl.col("price").median().cast(pl.Float64).alias("price"),
        ]
    )

    train_stats = (
        train_events.group_by("product_id")
        .agg(
            [
                pl.len().cast(pl.Int64).alias("train_interactions"),
                pl.col("user_id").n_unique().cast(pl.Int64).alias("train_unique_users"),
                (pl.col("event_type") == "view")
                .sum()
                .cast(pl.Int64)
                .alias("total_views"),
                (pl.col("event_type") == "cart")
                .sum()
                .cast(pl.Int64)
                .alias("total_carts"),
                (pl.col("event_type") == "purchase")
                .sum()
                .cast(pl.Int64)
                .alias("total_purchases"),
            ]
        )
    )

    result = catalog.join(train_stats, on="product_id", how="left")
    for column in [
        "train_interactions",
        "train_unique_users",
        "total_views",
        "total_carts",
        "total_purchases",
    ]:
        result = result.with_columns(
            pl.col(column).fill_null(0).cast(pl.Int64).alias(column)
        )

    return (
        result.with_columns(
            [
                pl.when(pl.col("train_interactions") == 0)
                .then(pl.lit("Unseen Item"))
                .when(pl.col("train_interactions") < 10)
                .then(pl.lit("Rare Item"))
                .otherwise(pl.lit("Frequent Item"))
                .alias("item_status"),
                (pl.col("train_interactions") >= 10).alias("eligible_for_training"),
            ]
        )
        .select(
            [
                "product_id",
                "category_id",
                "category_code",
                "brand",
                "price",
                "total_views",
                "total_carts",
                "total_purchases",
                "train_interactions",
                "train_unique_users",
                "item_status",
                "eligible_for_training",
            ]
        )
        .sort("product_id")
    )


def build_interactions(events: pl.DataFrame, products: pl.DataFrame) -> pl.DataFrame:
    scored = events.filter(pl.col("event_type").is_in(SCORED_EVENT_TYPES)).with_columns(
        pl.when(pl.col("event_type") == "view")
        .then(pl.lit(1.0))
        .when(pl.col("event_type") == "cart")
        .then(pl.lit(2.5))
        .when(pl.col("event_type") == "purchase")
        .then(pl.lit(5.0))
        .otherwise(pl.lit(0.0))
        .alias("__event_score")
    )
    interactions = (
        scored.group_by(
            ["user_id", "product_id", "split", "split_part"],
            maintain_order=True,
        )
        .agg(
            [
                pl.col("__event_score").sum().clip(0.0, 10.0).cast(pl.Float64).alias("interaction_score"),
                pl.len().cast(pl.Int32).alias("event_counts"),
                pl.col("event_time").max().alias("last_event_time"),
            ]
        )
        .join(
            products.select(
                ["product_id", "item_status", "eligible_for_training"]
            ),
            on="product_id",
            how="left",
        )
        .sort(["split", "user_id", "split_part", "product_id"])
    )
    return interactions


def _write_parquet(df: pl.DataFrame, path: Path, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {path}; use --overwrite to replace it")
    df.write_parquet(path, compression="zstd")


def build_pipeline(
    normalized_path: Path,
    output_dir: Path,
    report_dir: Path,
    *,
    max_users: int,
    seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    normalized_audit = pl.scan_parquet(normalized_path)
    normalized_schema = set(normalized_audit.collect_schema().names())
    if "is_bot" not in normalized_schema:
        raise ValueError(
            "Normalized events must contain is_bot. Re-run scripts/normalize_raw.py first."
        )
    bot_audit = _collect(
        normalized_audit.select(
            [
                pl.len().alias("normalized_rows"),
                pl.col("is_bot").cast(pl.Int64).sum().alias("bot_event_rows"),
                pl.col("user_id").n_unique().alias("normalized_users"),
            ]
        )
    ).row(0, named=True)

    events_lf = load_events(normalized_path)
    assignments, split_summary = assign_users(
        events_lf, max_users=max_users, seed=seed
    )
    events = add_split_and_sessions(events_lf, assignments)
    sessions = build_sessions(events)
    users = build_user_features(events, sessions, assignments)
    products = build_products(events)
    interactions = build_interactions(events, products)

    output_paths = {
        "products_meta": output_dir / "products_meta.parquet",
        "users_features": output_dir / "users_features.parquet",
        "sessions_baskets": output_dir / "sessions_baskets.parquet",
        "interactions_split": output_dir / "interactions_split.parquet",
    }
    _write_parquet(products, output_paths["products_meta"], overwrite)
    _write_parquet(users, output_paths["users_features"], overwrite)
    _write_parquet(sessions, output_paths["sessions_baskets"], overwrite)
    _write_parquet(interactions, output_paths["interactions_split"], overwrite)

    split_counts = {
        split: users.filter(pl.col("split") == split).height for split in SPLITS
    }
    activity_counts = {
        split: {
            group: users.filter(
                (pl.col("split") == split) & (pl.col("activity_group") == group)
            ).height
            for group in [
                "zero_history",
                "cold_start_few_shot",
                "low_activity",
                "medium_activity",
                "high_activity",
            ]
        }
        for split in SPLITS
    }
    item_counts = {
        status: products.filter(pl.col("item_status") == status).height
        for status in ["Unseen Item", "Rare Item", "Frequent Item"]
    }
    target_item_counts = {
        status: interactions.filter(
            (pl.col("split_part") == "target_future")
            & (pl.col("item_status") == status)
        ).height
        for status in ["Unseen Item", "Rare Item", "Frequent Item"]
    }

    summary = {
        "pipeline": "TV1 Step 1-3 revised leakage-aware pipeline",
        "normalized_input": str(normalized_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "policy": {
            "invalid_rows_only_at_normalization": True,
            "bot_filter_applied": True,
            "bot_filter_scope": "exclude users flagged in normalized audit table",
            "bot_flags_retained_in_normalized_input": True,
            "low_activity_users_retained": True,
            "rare_and_unseen_items_retained": True,
            "active_user_threshold": ACTIVE_EVENT_THRESHOLD,
            "active_user_scope": "full train history; observed history for val/test",
            "item_status_scope": "train only",
            "target_future_preserved": True,
            "target_definition": "all scored valid interactions (view/cart/purchase)",
            "session_gap_seconds": SESSION_GAP_SECONDS,
            "val_test_single_event_policy": "zero observed history; event remains target_future",
            "same_timestamp_tie_break": "event_time, event_type order, product_id, category_id, user_session",
            "temporal_evaluation_note": (
                "Primary split is user-disjoint offline evaluation; a global temporal split is an optional extension."
            ),
        },
        "split": split_summary,
        "row_counts": {
            "normalized_rows_before_bot_filter": int(bot_audit["normalized_rows"]),
            "bot_event_rows_excluded": int(bot_audit["bot_event_rows"]),
            "normalized_users_before_bot_filter": int(bot_audit["normalized_users"]),
            "events_after_user_selection": events.height,
            "products_meta": products.height,
            "users_features": users.height,
            "sessions_baskets": sessions.height,
            "interactions_split": interactions.height,
        },
        "split_user_counts": split_counts,
        "activity_group_counts": activity_counts,
        "item_status_counts": item_counts,
        "target_future_item_status_rows": target_item_counts,
        "outputs": {name: str(path.resolve()) for name, path in output_paths.items()},
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = report_dir / "step1_3_pipeline_summary.json"
    summary_path.write_text(
        json.dumps(_jsonable(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/events_normalized.parquet"),
        help="Normalized event Parquet produced by normalize_raw.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("report/task1_Hanh"),
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=80_000,
        help="Behavior-independent sample size; use 0 to keep all valid users",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = build_pipeline(
        args.input,
        args.output_dir,
        args.report_dir,
        max_users=args.max_users,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
