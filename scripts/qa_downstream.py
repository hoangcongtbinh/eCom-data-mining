"""Run downstream data-leakage QA for the TV1 Step 1-3 handoff.

The script validates the processed contract and, when Step 4/6 artifacts are
available, checks that LightGBM features are unchanged when target_future is
provided. This proves that target_future is used only to create labels and not
as a feature source.

Usage:
    python scripts/qa_downstream.py
    python scripts/qa_downstream.py --require-downstream
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl


# Allow both invocation styles from the repository root:
# ``python scripts/qa_downstream.py`` and ``python -m scripts.qa_downstream``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


REQUIRED_CANDIDATE_COLUMNS = {
    "user_id",
    "product_id",
    "split",
    "retrieval_rank",
    "item_cf_score",
    "als_score",
    "rule_boost_score",
    "hybrid_score",
}
REQUIRED_CLUSTER_COLUMNS = {
    "user_id",
    "split",
    "cluster_id",
    "cluster_name",
    "distance_to_center",
}
TARGET_NAMES = {
    "is_hit",
    "target_future",
    "target_event_count",
    "future_event_count",
    "future_purchase_count",
}


def add_error(errors: list[str], message: str) -> None:
    errors.append(message)


def add_warning(warnings: list[str], message: str) -> None:
    warnings.append(message)


def check_columns(
    frame: pl.DataFrame,
    required: set[str],
    name: str,
    errors: list[str],
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        add_error(errors, f"{name}: missing columns {missing}")


def check_candidates(
    candidates: pl.DataFrame,
    users: pl.DataFrame,
    errors: list[str],
) -> None:
    check_columns(candidates, REQUIRED_CANDIDATE_COLUMNS, "candidates", errors)
    if not REQUIRED_CANDIDATE_COLUMNS <= set(candidates.columns):
        return

    if candidates.filter(~pl.col("split").is_in(["val", "test"])).height:
        add_error(errors, "candidates contains a split other than val/test")
    if candidates.select(["user_id", "product_id", "split"]).is_duplicated().any():
        add_error(errors, "candidates contains duplicate user-item-split rows")
    target_user_splits = users.filter(pl.col("split").is_in(["val", "test"])).select(
        ["user_id", "split"]
    )
    if candidates.select(["user_id", "split"]).unique().join(
        target_user_splits, on=["user_id", "split"], how="anti"
    ).height:
        add_error(errors, "candidates contains (user_id, split) absent from Val/Test users_features")
    leaked_columns = sorted(TARGET_NAMES & set(candidates.columns))
    if leaked_columns:
        add_error(errors, f"candidates contains target-like columns: {leaked_columns}")


def check_clusters(
    clusters: pl.DataFrame,
    users: pl.DataFrame,
    errors: list[str],
) -> None:
    check_columns(clusters, REQUIRED_CLUSTER_COLUMNS, "clusters", errors)
    if not REQUIRED_CLUSTER_COLUMNS <= set(clusters.columns):
        return
    if clusters.select(["user_id", "split"]).is_duplicated().any():
        add_error(errors, "user_clusters contains duplicate (user_id, split) rows")
    user_map = users.select(["user_id", "split"]).with_columns(pl.lit(True).alias("__in_users"))
    joined = clusters.join(user_map, on=["user_id", "split"], how="left")
    if joined.filter(pl.col("__in_users").is_null()).height:
        add_error(errors, "user_clusters contains (user_id, split) absent from users_features")
    if clusters.height != users.height:
        add_error(
            errors,
            f"user_clusters row count ({clusters.height}) does not match users_features ({users.height})",
        )


def check_feature_target_independence(
    candidates_path: Path,
    users_path: Path,
    clusters_path: Path,
    products_path: Path,
    interactions_path: Path,
    errors: list[str],
) -> dict[str, Any]:
    from src.reranker_lgbm import FEATURE_COLS, build_reranker_features

    candidates = pl.read_parquet(candidates_path).to_pandas()
    users = pl.read_parquet(users_path).to_pandas()
    clusters = pl.read_parquet(clusters_path).to_pandas()
    products = pl.read_parquet(products_path).to_pandas()
    interactions = pl.read_parquet(interactions_path).to_pandas()

    observed = interactions[
        interactions["split"].isin(["val", "test"])
        & (interactions["split_part"] == "observed_history")
    ].copy()
    target = interactions[
        interactions["split"].isin(["val", "test"])
        & (interactions["split_part"] == "target_future")
    ].copy()

    if not observed.empty and observed["split_part"].nunique() != 1:
        add_error(errors, "observed_interactions contains non-observed split_part")
    if not target.empty and target["split_part"].nunique() != 1:
        add_error(errors, "target_future contains non-target split_part")

    without_target = build_reranker_features(
        candidates_df=candidates,
        users_df=users,
        clusters_df=clusters,
        products_df=products,
        observed_interactions_df=observed,
        target_future_df=None,
    )
    with_target = build_reranker_features(
        candidates_df=candidates,
        users_df=users,
        clusters_df=clusters,
        products_df=products,
        observed_interactions_df=observed,
        target_future_df=target,
    )

    missing_features = sorted(set(FEATURE_COLS) - set(with_target.columns))
    if missing_features:
        add_error(errors, f"LightGBM feature columns missing: {missing_features}")
    if "is_hit" not in with_target.columns:
        add_error(errors, "target_future did not produce the expected is_hit label")
    if "is_hit" in without_target.columns:
        add_error(errors, "is_hit exists before target_future labels are attached")

    comparable = sorted(set(FEATURE_COLS) & set(without_target.columns) & set(with_target.columns))
    changed_features: list[str] = []
    for column in comparable:
        left = without_target[column].fillna(0)
        right = with_target[column].fillna(0)
        if not np.allclose(left.to_numpy(), right.to_numpy(), equal_nan=True):
            changed_features.append(column)
    if changed_features:
        add_error(
            errors,
            "Feature values changed after target_future was supplied: "
            + repr(changed_features),
        )

    target_triples = set(
        zip(
            target["user_id"].astype(int),
            target["product_id"].astype(int),
            target["split"].astype(str),
        )
    )
    expected_hits = [
        (int(u), int(p), str(s)) in target_triples
        for u, p, s in zip(with_target["user_id"], with_target["product_id"], with_target["split"])
    ]
    if with_target["is_hit"].astype(bool).tolist() != expected_hits:
        add_error(errors, "is_hit does not match target_future (user_id, product_id, split) triples")

    return {
        "feature_count": len(FEATURE_COLS),
        "candidate_rows": len(candidates),
        "observed_rows": len(observed),
        "target_future_rows": len(target),
        "feature_target_independence": not changed_features,
        "changed_features": changed_features,
    }


def run_qa(
    root: Path,
    *,
    require_downstream: bool,
) -> dict[str, Any]:
    data_dir = root / "data" / "processed"
    normalized = data_dir / "events_normalized.parquet"
    users_path = data_dir / "users_features.parquet"
    products_path = data_dir / "products_meta.parquet"
    interactions_path = data_dir / "interactions_split.parquet"
    clusters_path = root / "data" / "clustering" / "user_clusters.parquet"
    candidates_path = root / "data" / "recs" / "candidates_val_test.parquet"

    errors: list[str] = []
    warnings: list[str] = []
    result: dict[str, Any] = {"ok": False, "errors": errors, "warnings": warnings}

    if not users_path.is_file() or not products_path.is_file() or not interactions_path.is_file():
        add_error(errors, "Required Step 1-3 Parquet files are missing")
        return result

    users = pl.read_parquet(users_path)
    products = pl.read_parquet(products_path)
    interactions = pl.read_parquet(interactions_path)
    result["processed_rows"] = {
        "users_features": users.height,
        "products_meta": products.height,
        "interactions_split": interactions.height,
    }

    if normalized.is_file():
        normalized_schema = set(pl.scan_parquet(normalized).collect_schema().names())
        if not {"user_id", "is_bot", "bot_reason"} <= normalized_schema:
            add_error(errors, "normalized audit table lacks user_id/is_bot/bot_reason")
    else:
        add_warning(warnings, f"Missing normalized audit file: {normalized}")

    if clusters_path.is_file():
        clusters = pl.read_parquet(clusters_path)
        check_clusters(clusters, users, errors)
        result["clusters"] = {"rows": clusters.height, "status": "checked"}
    else:
        add_warning(warnings, f"Step 4 artifact not available: {clusters_path}")
        result["clusters"] = {"status": "not_available"}

    if candidates_path.is_file():
        candidates = pl.read_parquet(candidates_path)
        check_candidates(candidates, users, errors)
        result["candidates"] = {"rows": candidates.height, "status": "checked"}
    else:
        add_warning(warnings, f"Step 6 candidate artifact not available: {candidates_path}")
        result["candidates"] = {"status": "not_available"}

    if clusters_path.is_file() and candidates_path.is_file():
        result["lightgbm_features"] = check_feature_target_independence(
            candidates_path,
            users_path,
            clusters_path,
            products_path,
            interactions_path,
            errors,
        )
    else:
        add_warning(warnings, "LightGBM feature-independence check is pending Step 4/6 artifacts")
        result["lightgbm_features"] = {"status": "not_available"}

    if require_downstream and (
        not clusters_path.is_file() or not candidates_path.is_file()
    ):
        add_error(errors, "--require-downstream was set but Step 4/6 artifacts are missing")

    result["ok"] = not errors
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--require-downstream", action="store_true")
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("report/task1_Hanh/downstream_qa.json"),
    )
    args = parser.parse_args()
    result = run_qa(args.root.resolve(), require_downstream=args.require_downstream)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
