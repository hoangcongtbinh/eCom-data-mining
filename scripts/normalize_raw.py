"""Normalize the raw REES46 event CSV into a typed Parquet table.

This is the implementation of step 2.2. The raw CSV is read as text first so
that invalid values can be counted and classified instead of aborting the
whole conversion. The raw file is never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb


ALLOWED_EVENT_TYPES = ("view", "cart", "purchase", "remove_from_cart")

RAW_COLUMNS = {
    "event_time": "VARCHAR",
    "event_type": "VARCHAR",
    "product_id": "VARCHAR",
    "category_id": "VARCHAR",
    "category_code": "VARCHAR",
    "brand": "VARCHAR",
    "price": "VARCHAR",
    "user_id": "VARCHAR",
    "user_session": "VARCHAR",
}


def csv_relation(path: Path) -> str:
    columns_sql = "{" + ", ".join(
        f"'{name}': '{dtype}'" for name, dtype in RAW_COLUMNS.items()
    ) + "}"
    escaped_path = str(path.resolve()).replace("'", "''")
    return (
        f"read_csv('{escaped_path}', header=true, auto_detect=false, "
        f"columns={columns_sql}, nullstr='', ignore_errors=false)"
    )


def build_parsed_relation(raw_relation: str) -> str:
    allowed_sql = ", ".join(f"'{event}'" for event in ALLOWED_EVENT_TYPES)
    return f"""
        WITH raw AS (
            SELECT * FROM {raw_relation}
        ), parsed AS (
            SELECT
                TRY_CAST(NULLIF(TRIM(event_time), '') AS TIMESTAMPTZ) AS event_time_utc,
                LOWER(NULLIF(TRIM(event_type), '')) AS event_type_norm,
                TRY_CAST(NULLIF(TRIM(product_id), '') AS BIGINT) AS product_id_i64,
                TRY_CAST(NULLIF(TRIM(category_id), '') AS BIGINT) AS category_id_i64,
                NULLIF(TRIM(category_code), '') AS category_code_text,
                NULLIF(TRIM(brand), '') AS brand_text,
                TRY_CAST(NULLIF(TRIM(price), '') AS DOUBLE) AS price_f64,
                TRY_CAST(NULLIF(TRIM(user_id), '') AS BIGINT) AS user_id_i64,
                NULLIF(TRIM(user_session), '') AS user_session_text
            FROM raw
        )
        SELECT
            *,
            CASE
                WHEN event_time_utc IS NULL THEN 'invalid_event_time'
                WHEN user_id_i64 IS NULL THEN 'invalid_user_id'
                WHEN product_id_i64 IS NULL THEN 'invalid_product_id'
                WHEN category_id_i64 IS NULL THEN 'invalid_category_id'
                WHEN event_type_norm IS NULL OR event_type_norm NOT IN ({allowed_sql})
                    THEN 'invalid_event_type'
                WHEN price_f64 IS NULL THEN 'invalid_price'
                WHEN price_f64 <= 0 THEN 'non_positive_price'
                ELSE 'kept'
            END AS disposition
        FROM parsed
    """


def normalize(input_path: Path, output_path: Path) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}. Remove it or choose another path."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA enable_progress_bar=false")
    # Keep summaries and timestamp rendering explicitly in UTC. The stored
    # Parquet column remains TIMESTAMP WITH TIME ZONE.
    con.execute("SET TimeZone='UTC'")
    raw_relation = csv_relation(input_path)
    parsed_relation = build_parsed_relation(raw_relation)

    summary_row = con.execute(
        f"""
        WITH classified AS ({parsed_relation})
        SELECT
            COUNT(*) AS total_rows,
            COUNT_IF(disposition = 'kept') AS kept_rows,
            COUNT_IF(disposition <> 'kept') AS rejected_rows,
            COUNT_IF(event_time_utc IS NULL) AS invalid_event_time_rows,
            COUNT_IF(user_id_i64 IS NULL) AS invalid_user_id_rows,
            COUNT_IF(product_id_i64 IS NULL) AS invalid_product_id_rows,
            COUNT_IF(category_id_i64 IS NULL) AS invalid_category_id_rows,
            COUNT_IF(event_type_norm IS NULL OR event_type_norm NOT IN ({', '.join(repr(e) for e in ALLOWED_EVENT_TYPES)})) AS invalid_event_type_rows,
            COUNT_IF(price_f64 IS NULL) AS invalid_price_rows,
            COUNT_IF(price_f64 <= 0) AS non_positive_price_rows,
            COUNT_IF(user_session_text IS NULL) AS missing_user_session_rows,
            MIN(event_time_utc) AS min_event_time_utc,
            MAX(event_time_utc) AS max_event_time_utc,
            MIN(price_f64) FILTER (WHERE disposition = 'kept') AS min_kept_price,
            MAX(price_f64) FILTER (WHERE disposition = 'kept') AS max_kept_price
        FROM classified
        """
    ).fetchone()
    summary_names = [item[0] for item in con.description]
    summary = dict(zip(summary_names, summary_row, strict=True))

    con.execute(
        f"""
        COPY (
            WITH classified AS ({parsed_relation})
            SELECT
                event_time_utc AS event_time,
                event_type_norm AS event_type,
                product_id_i64 AS product_id,
                category_id_i64 AS category_id,
                COALESCE(category_code_text, 'unknown') AS category_code,
                COALESCE(brand_text, 'unknown') AS brand,
                price_f64 AS price,
                user_id_i64 AS user_id,
                user_session_text AS user_session
            FROM classified
            WHERE disposition = 'kept'
        ) TO '{str(output_path.resolve()).replace("'", "''")}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    event_rows = con.execute(
        f"""
        WITH classified AS ({parsed_relation})
        SELECT event_type_norm AS event_type, COUNT(*) AS row_count
        FROM classified
        WHERE disposition = 'kept'
        GROUP BY event_type_norm
        ORDER BY row_count DESC, event_type
        """
    ).fetchall()

    output_schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{str(output_path.resolve()).replace("'", "''")}')"
    ).fetchall()
    con.close()

    def json_value(value):
        if hasattr(value, "isoformat"):
            return value.isoformat()
        return value

    result = {
        "source": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "summary": {key: json_value(value) for key, value in summary.items()},
        "kept_event_distribution": [
            {"event_type": event_type, "row_count": int(row_count)}
            for event_type, row_count in event_rows
        ],
        "output_schema": [
            {"column": row[0], "dtype": row[1], "nullable": row[2]}
            for row in output_schema
        ],
        "user_session_policy": "Keep null user_session values; derive session_id during sessionization.",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("data/raw/2019-Oct.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/events_normalized.parquet"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("report/raw_normalization_summary.json"),
    )
    args = parser.parse_args()

    result = normalize(args.input, args.output)
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    print(payload)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
