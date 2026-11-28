"""Inspect the raw REES46 e-commerce event file without loading it into memory.

The script intentionally keeps the raw CSV untouched and uses DuckDB's streaming
CSV reader for exact aggregate metrics over the full file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb


EXPECTED_EVENTS = {"view", "cart", "purchase", "remove_from_cart"}

CSV_COLUMNS = {
    "event_time": "TIMESTAMP",
    "event_type": "VARCHAR",
    "product_id": "BIGINT",
    "category_id": "BIGINT",
    "category_code": "VARCHAR",
    "brand": "VARCHAR",
    "price": "DOUBLE",
    "user_id": "BIGINT",
    "user_session": "VARCHAR",
}


def csv_relation(path: Path) -> str:
    # The explicit schema avoids a second full-file pass for type inference.
    columns_sql = "{" + ", ".join(
        f"'{name}': '{dtype}'" for name, dtype in CSV_COLUMNS.items()
    ) + "}"
    escaped_path = str(path.resolve()).replace("'", "''")
    return (
        f"read_csv('{escaped_path}', header=true, auto_detect=false, "
        f"columns={columns_sql}, nullstr='')"
    )


def inspect(path: Path) -> dict:
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA enable_progress_bar=false")
    relation = csv_relation(path)

    schema = [
        {"column": name, "dtype": dtype}
        for name, dtype in CSV_COLUMNS.items()
    ]

    metrics = con.execute(
        f"""
        SELECT
            COUNT(*) AS row_count,
            MIN(event_time) AS min_event_time,
            MAX(event_time) AS max_event_time,
            COUNT(DISTINCT user_id) AS unique_users,
            COUNT(DISTINCT product_id) AS unique_products,
            MIN(product_id) AS min_product_id,
            MAX(product_id) AS max_product_id,
            SUM(CASE WHEN product_id <= 0 THEN 1 ELSE 0 END) AS non_positive_product_id,
            MIN(category_id) AS min_category_id,
            MAX(category_id) AS max_category_id,
            SUM(CASE WHEN category_id <= 0 THEN 1 ELSE 0 END) AS non_positive_category_id,
            MIN(price) AS min_price,
            MAX(price) AS max_price,
            SUM(CASE WHEN price <= 0 THEN 1 ELSE 0 END) AS non_positive_price,
            MIN(user_id) AS min_user_id,
            MAX(user_id) AS max_user_id,
            SUM(CASE WHEN user_id <= 0 THEN 1 ELSE 0 END) AS non_positive_user_id,
            COUNT(*) - COUNT(event_time) AS null_event_time,
            COUNT(*) - COUNT(event_type) AS null_event_type,
            COUNT(*) - COUNT(product_id) AS null_product_id,
            COUNT(*) - COUNT(category_id) AS null_category_id,
            COUNT(*) - COUNT(category_code) AS null_category_code,
            COUNT(*) - COUNT(brand) AS null_brand,
            COUNT(*) - COUNT(price) AS null_price,
            COUNT(*) - COUNT(user_id) AS null_user_id,
            COUNT(*) - COUNT(user_session) AS null_user_session
        FROM {relation}
        """
    ).fetchone()
    metric_names = [item[0] for item in con.description]
    metric_values = dict(zip(metric_names, metrics, strict=True))

    event_rows = con.execute(
        f"""
        SELECT event_type, COUNT(*) AS row_count
        FROM {relation}
        GROUP BY event_type
        ORDER BY row_count DESC, event_type
        """
    ).fetchall()

    row_count = int(metric_values["row_count"])
    nulls = {}
    for column in CSV_COLUMNS:
        null_count = int(metric_values[f"null_{column}"])
        nulls[column] = {
            "null_count": null_count,
            "null_ratio": null_count / row_count if row_count else None,
        }

    event_distribution = [
        {
            "event_type": event_type,
            "row_count": int(event_count),
            "ratio": int(event_count) / row_count if row_count else None,
            "is_expected": event_type in EXPECTED_EVENTS,
        }
        for event_type, event_count in event_rows
    ]
    observed_events = {
        item["event_type"] for item in event_distribution if item["event_type"] is not None
    }

    result = {
        "source": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "schema": schema,
        "metrics": {
            "row_count": row_count,
            "min_event_time": str(metric_values["min_event_time"]),
            "max_event_time": str(metric_values["max_event_time"]),
            "unique_users": int(metric_values["unique_users"]),
            "unique_products": int(metric_values["unique_products"]),
        },
        "nulls": nulls,
        "event_distribution": event_distribution,
        "expected_event_types": sorted(EXPECTED_EVENTS),
        "unexpected_event_types": sorted(observed_events - EXPECTED_EVENTS),
        "missing_expected_event_types": sorted(EXPECTED_EVENTS - observed_events),
    }
    con.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("data/raw/2019-Oct.csv"),
        help="Path to the raw CSV file",
    )
    parser.add_argument(
        "--json",
        type=Path,
        help="Optional path to save the JSON result",
    )
    args = parser.parse_args()

    if not args.path.is_file():
        raise SystemExit(f"Input file not found: {args.path}")

    result = inspect(args.path)
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    print(payload)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
