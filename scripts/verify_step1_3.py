"""Validate the revised TV1 Step 1-3 Parquet contract and leakage invariants."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import polars as pl


SPLITS = {"train", "val", "test"}
DEFAULT_TRAIN_END = "2019-10-18"
DEFAULT_VAL_END = "2019-10-25"


def parse_utc_cutoff(value: str) -> datetime:
    cleaned = value.strip()
    if len(cleaned) == 10:
        dt = datetime.fromisoformat(f"{cleaned}T00:00:00")
    else:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
REQUIRED_FILES = {
    "products_meta": "products_meta.parquet",
    "users_features": "users_features.parquet",
    "sessions_baskets": "sessions_baskets.parquet",
    "interactions_split": "interactions_split.parquet",
}
REQUIRED_COLUMNS = {
    "products_meta": {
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
    },
    "users_features": {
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
    },
    "sessions_baskets": {
        "session_id",
        "user_id",
        "split",
        "history_scope",
        "session_start",
        "session_end",
        "duration_seconds",
        "items_basket",
        "categories_basket",
        "item_sequence",
        "has_purchase",
    },
    "interactions_split": {
        "user_id",
        "product_id",
        "split",
        "split_part",
        "interaction_score",
        "event_counts",
        "last_event_time",
        "item_status",
        "eligible_for_training",
    },
}


def _fail(errors: list[str], message: str) -> None:
    errors.append(message)


def validate(
    data_dir: Path,
    normalized_path: Path | None = Path("data/processed/events_normalized.parquet"),
    train_end: datetime | None = None,
    val_end: datetime | None = None,
) -> dict[str, Any]:
    t_train_end = train_end or parse_utc_cutoff(DEFAULT_TRAIN_END)
    t_val_end = val_end or parse_utc_cutoff(DEFAULT_VAL_END)
    errors: list[str] = []
    frames: dict[str, pl.DataFrame] = {}
    for name, filename in REQUIRED_FILES.items():
        path = data_dir / filename
        if not path.is_file():
            _fail(errors, f"Missing file: {path}")
            continue
        frame = pl.read_parquet(path)
        frames[name] = frame
        missing = sorted(REQUIRED_COLUMNS[name] - set(frame.columns))
        if missing:
            _fail(errors, f"{name}: missing columns {missing}")

    if len(frames) != len(REQUIRED_FILES):
        return {"ok": False, "errors": errors}

    products = frames["products_meta"]
    users = frames["users_features"]
    sessions = frames["sessions_baskets"]
    interactions = frames["interactions_split"]

    # The normalized audit table is optional for callers validating a copied
    # four-file release, but when present it must prove that flagged bot users
    # did not enter the modeling outputs.
    if normalized_path is not None and normalized_path.is_file():
        normalized_schema = set(pl.scan_parquet(normalized_path).collect_schema().names())
        if "is_bot" not in normalized_schema:
            _fail(errors, "normalized events are missing required is_bot audit column")
        else:
            bot_users = set(
                pl.read_parquet(normalized_path)
                .filter(pl.col("is_bot"))
                .get_column("user_id")
                .unique()
                .to_list()
            )
            output_users = set(users["user_id"].to_list())
            leaked_bot_users = output_users & bot_users
            if leaked_bot_users:
                _fail(
                    errors,
                    f"users_features contains {len(leaked_bot_users)} user(s) flagged as bot",
                )

    if products["product_id"].n_unique() != products.height:
        _fail(errors, "products_meta.product_id is not unique")
    if users.select(["user_id", "split"]).is_duplicated().any():
        _fail(errors, "users_features.(user_id, split) is not unique")
    if sessions["session_id"].n_unique() != sessions.height:
        _fail(errors, "sessions_baskets.session_id is not unique")
    if interactions.select(["user_id", "product_id", "split", "split_part"]).is_duplicated().any():
        _fail(errors, "interactions_split has duplicate User-Item-split-split_part keys")

    for frame_name, frame in frames.items():
        null_columns = [column for column in frame.columns if frame[column].null_count()]
        if null_columns:
            _fail(errors, f"{frame_name}: nulls remain in {null_columns}")

    if not set(users["split"].unique().to_list()) <= SPLITS:
        _fail(errors, "users_features contains an invalid split")
    if not set(interactions["split"].unique().to_list()) <= SPLITS:
        _fail(errors, "interactions_split contains an invalid split")
    if not set(interactions["split_part"].unique().to_list()) <= {
        "full",
        "observed_history",
        "target_future",
    }:
        _fail(errors, "interactions_split contains an invalid split_part")

    train_parts = interactions.filter(pl.col("split") == "train")["split_part"].unique().to_list()
    if set(train_parts) != {"full"}:
        _fail(errors, f"Train interactions must use only split_part=full, got {train_parts}")
    val_test_parts = interactions.filter(pl.col("split").is_in(["val", "test"]))[
        "split_part"
    ].unique().to_list()
    if not set(val_test_parts) <= {"observed_history", "target_future"}:
        _fail(errors, f"Val/Test interactions contain invalid parts: {val_test_parts}")

    if users.filter(pl.col("total_events") < 0).height:
        _fail(errors, "users_features.total_events contains negative values")
    if users.filter(~pl.col("cart_abandonment_rate").is_between(0.0, 1.0)).height:
        _fail(errors, "cart_abandonment_rate is outside [0, 1]")
    if users.filter(pl.col("recency_days") < 0).height:
        _fail(errors, "recency_days contains negative values")
    if users.filter(
        pl.col("is_active_user") != (pl.col("total_events") >= 5)
    ).height:
        _fail(errors, "is_active_user does not match the observed/full event threshold")
    if products.filter(pl.col("price") <= 0).height:
        _fail(errors, "products_meta.price contains non-positive values")
    if products.filter(pl.col("train_interactions") < 0).height:
        _fail(errors, "products_meta.train_interactions contains negative values")
    if products.filter(
        pl.col("eligible_for_training")
        != (pl.col("train_interactions") >= 10)
    ).height:
        _fail(errors, "eligible_for_training does not match train_interactions >= 10")
    if sessions.filter(
        (pl.col("session_end") < pl.col("session_start"))
        | (pl.col("duration_seconds") < 0)
    ).height:
        _fail(errors, "sessions_baskets contains invalid session times/durations")
    if interactions.filter(
        (pl.col("interaction_score") <= 0) | (pl.col("event_counts") <= 0)
    ).height:
        _fail(errors, "interactions_split contains non-positive interactions")

    user_split_keys = users.select(["user_id", "split"])
    product_ids = set(products["product_id"].to_list())
    if interactions.select(["user_id", "split"]).unique().join(
        user_split_keys, on=["user_id", "split"], how="anti"
    ).height:
        _fail(errors, "interactions_split contains (user_id, split) absent from users_features")
    if not set(interactions["product_id"].to_list()) <= product_ids:
        _fail(errors, "interactions_split contains products absent from products_meta")
    if sessions.select(["user_id", "split"]).unique().join(
        user_split_keys, on=["user_id", "split"], how="anti"
    ).height:
        _fail(errors, "sessions_baskets contains (user_id, split) absent from users_features")

    # Global temporal leakage & zero-mid-session-cut invariants (17/7/7 split)
    if interactions.filter(
        (pl.col("split") == "train") & (pl.col("last_event_time") >= t_train_end)
    ).height:
        _fail(errors, f"train interactions contain event_time >= {t_train_end.isoformat()}")
    if interactions.filter(
        (pl.col("split") == "val")
        & (pl.col("split_part") == "observed_history")
        & (pl.col("last_event_time") >= t_train_end)
    ).height:
        _fail(errors, f"val observed_history contains event_time >= {t_train_end.isoformat()}")
    if interactions.filter(
        (pl.col("split") == "val")
        & (pl.col("split_part") == "target_future")
        & ((pl.col("last_event_time") < t_train_end) | (pl.col("last_event_time") >= t_val_end))
    ).height:
        _fail(
            errors,
            f"val target_future contains event_time outside [{t_train_end.isoformat()}, {t_val_end.isoformat()})",
        )
    if interactions.filter(
        (pl.col("split") == "test")
        & (pl.col("split_part") == "observed_history")
        & (pl.col("last_event_time") >= t_val_end)
    ).height:
        _fail(errors, f"test observed_history contains event_time >= {t_val_end.isoformat()}")
    if interactions.filter(
        (pl.col("split") == "test")
        & (pl.col("split_part") == "target_future")
        & (pl.col("last_event_time") < t_val_end)
    ).height:
        _fail(errors, f"test target_future contains event_time < {t_val_end.isoformat()}")

    # Sessions must never straddle or exceed their split cutoff
    if sessions.filter(
        (pl.col("split").is_in(["train", "val"])) & (pl.col("session_end") >= t_train_end)
    ).height:
        _fail(errors, f"train/val sessions_baskets contains session_end >= {t_train_end.isoformat()}")
    if sessions.filter(
        (pl.col("split") == "test") & (pl.col("session_end") >= t_val_end)
    ).height:
        _fail(errors, f"test sessions_baskets contains session_end >= {t_val_end.isoformat()}")

    # Recompute allowed event counts from interactions.  For Train this is the
    # full history; for Val/Test it is observed history only.  Target rows are
    # deliberately excluded from this check.
    allowed_interactions = interactions.filter(
        (pl.col("split") == "train")
        | (pl.col("split_part") == "observed_history")
    )
    allowed_counts = allowed_interactions.group_by(["user_id", "split"]).agg(
        pl.col("event_counts").sum().cast(pl.Int64).alias("__allowed_events")
    )
    count_check = users.join(allowed_counts, on=["user_id", "split"], how="left").with_columns(
        pl.col("__allowed_events").fill_null(0)
    )
    if count_check.filter(
        pl.col("total_events") != pl.col("__allowed_events")
    ).height:
        _fail(errors, "users_features.total_events includes disallowed target-future events")

    train_product_counts = (
        interactions.filter(pl.col("split") == "train")
        .group_by("product_id")
        .agg(pl.col("event_counts").sum().cast(pl.Int64).alias("__train_count"))
    )
    item_check = products.join(train_product_counts, on="product_id", how="left").with_columns(
        pl.col("__train_count").fill_null(0)
    )
    if item_check.filter(
        pl.col("train_interactions") != pl.col("__train_count")
    ).height:
        _fail(errors, "products_meta.train_interactions does not match Train interactions")

    # Sessions for Val/Test are observed-only by construction.  A target event
    # is never represented in sessions_baskets for these splits.
    if sessions.filter(
        (pl.col("split").is_in(["val", "test"]))
        & (pl.col("history_scope") != "observed_history")
    ).height:
        _fail(errors, "Val/Test sessions_baskets contains non-observed history")

    summary = {
        "ok": not errors,
        "errors": errors,
        "row_counts": {name: frame.height for name, frame in frames.items()},
        "user_split_counts": {
            split: users.filter(pl.col("split") == split).height
            for split in sorted(SPLITS)
        },
        "activity_groups": users.group_by(["split", "activity_group"])
        .len()
        .sort(["split", "activity_group"])
        .to_dicts(),
        "item_status_counts": products.group_by("item_status")
        .len()
        .sort("item_status")
        .to_dicts(),
        "target_future_item_status_counts": interactions.filter(
            pl.col("split_part") == "target_future"
        )
        .group_by("item_status")
        .len()
        .sort("item_status")
        .to_dicts(),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--normalized",
        type=Path,
        default=Path("data/processed/events_normalized.parquet"),
        help="Normalized audit Parquet used to verify bot exclusion; pass an empty path to skip.",
    )
    parser.add_argument(
        "--train-end",
        type=str,
        default=DEFAULT_TRAIN_END,
        help="UTC cutoff separating Train and Val (default: 2019-10-18)",
    )
    parser.add_argument(
        "--val-end",
        type=str,
        default=DEFAULT_VAL_END,
        help="UTC cutoff separating Val and Test (default: 2019-10-25)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("report/task1_Hanh/step1_3_validation.json"),
    )
    args = parser.parse_args()
    result = validate(
        args.data_dir,
        args.normalized,
        train_end=parse_utc_cutoff(args.train_end),
        val_end=parse_utc_cutoff(args.val_end),
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
