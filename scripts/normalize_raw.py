"""Normalize the raw REES46 event CSV into a typed Parquet table.

This is the implementation of step 2.2. The raw CSV is read as text first so
that invalid values can be counted and classified instead of aborting the
whole conversion. The raw file is never modified.

The source dataset has no User-Agent or IP column, so Bot/Crawler detection is
behavioral and intentionally conservative. A user is flagged when the valid
events contain at least 100 rows and average at least 50 events per original
``user_session``. The flag is retained in the normalized audit table; the
Step 1-3 builder excludes flagged users from modeling outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb


ALLOWED_EVENT_TYPES = ("view", "cart", "purchase", "remove_from_cart")

# The raw REES46 export has no User-Agent/IP information. Keep this rule
# explicit and versioned so the filter is reproducible and reviewable.
BOT_MIN_EVENTS = 100
BOT_MIN_EVENTS_PER_ORIGINAL_SESSION = 50.0
BOT_REASON = "high_events_per_original_session"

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
        ), classified AS (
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
        ), valid_user_stats AS (
            SELECT
                user_id_i64,
                COUNT(*) AS valid_event_count,
                COUNT(DISTINCT user_session_text) AS original_session_count,
                COUNT(*) / GREATEST(COUNT(DISTINCT user_session_text), 1)
                    AS events_per_original_session
            FROM classified
            WHERE disposition = 'kept'
            GROUP BY user_id_i64
        )
        SELECT
            c.*,
            COALESCE(
                s.valid_event_count >= {BOT_MIN_EVENTS}
                AND s.events_per_original_session >= {BOT_MIN_EVENTS_PER_ORIGINAL_SESSION},
                FALSE
            ) AS is_bot,
            CASE
                WHEN s.valid_event_count >= {BOT_MIN_EVENTS}
                    AND s.events_per_original_session >= {BOT_MIN_EVENTS_PER_ORIGINAL_SESSION}
                    THEN '{BOT_REASON}'
                ELSE NULL
            END AS bot_reason
        FROM classified c
        LEFT JOIN valid_user_stats s ON s.user_id_i64 = c.user_id_i64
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
            COUNT_IF(disposition = 'kept' AND is_bot) AS bot_event_rows,
            COUNT(DISTINCT user_id_i64) FILTER (WHERE disposition = 'kept') AS valid_users_before_bot,
            COUNT(DISTINCT user_id_i64) FILTER (WHERE disposition = 'kept' AND is_bot) AS bot_users,
            COUNT_IF(disposition = 'kept' AND NOT is_bot) AS rows_after_bot_filter,
            COUNT(DISTINCT user_id_i64) FILTER (WHERE disposition = 'kept' AND NOT is_bot) AS users_after_bot_filter,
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
                user_session_text AS user_session,
                is_bot,
                bot_reason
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

    bot_reason_rows = con.execute(
        f"""
        WITH classified AS ({parsed_relation})
        SELECT bot_reason, COUNT(*) AS row_count
        FROM classified
        WHERE disposition = 'kept' AND is_bot
        GROUP BY bot_reason
        ORDER BY row_count DESC, bot_reason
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
        "bot_rule": {
            "min_valid_events_per_user": BOT_MIN_EVENTS,
            "min_events_per_original_session": BOT_MIN_EVENTS_PER_ORIGINAL_SESSION,
            "reason": BOT_REASON,
            "scope": "valid user behavior over the full normalized period",
            "raw_data_preserved": True,
        },
        "bot_reason_distribution": [
            {"bot_reason": reason, "row_count": int(row_count)}
            for reason, row_count in bot_reason_rows
        ],
        "output_schema": [
            {"column": row[0], "dtype": row[1], "nullable": row[2]}
            for row in output_schema
        ],
        "user_session_policy": "Keep null user_session values; derive session_id during sessionization.",
    }
    return result


def write_bot_summary_markdown(result: dict, path: Path) -> None:
    summary = result["summary"]
    before_rows = int(summary["kept_rows"])
    bot_rows = int(summary["bot_event_rows"])
    after_rows = int(summary["rows_after_bot_filter"])
    before_users = int(summary["valid_users_before_bot"])
    bot_users = int(summary["bot_users"])
    after_users = int(summary["users_after_bot_filter"])

    def pct(numerator: int, denominator: int) -> str:
        return f"{(numerator / denominator):.4%}" if denominator else "0.0000%"

    lines = [
        "# Thống kê lọc Bot/Crawler",
        "",
        "Dữ liệu raw không bị sửa hoặc xóa. Rule hiện tại là heuristic bảo thủ vì dataset không có User-Agent/IP:",
        "",
        f"- `valid_event_count >= {BOT_MIN_EVENTS}` mỗi User.",
        f"- `events_per_original_session >= {BOT_MIN_EVENTS_PER_ORIGINAL_SESSION:g}`.",
        f"- Lý do: `{BOT_REASON}`.",
        "- Các dòng bị cờ vẫn được giữ trong `events_normalized.parquet` để audit; Step 1–3 loại chúng khỏi dữ liệu mô hình.",
        "",
        "## Trước và sau lọc",
        "",
        "| Chỉ tiêu | Trước lọc | Bị cờ | Sau lọc | Tỷ lệ loại |",
        "|---|---:|---:|---:|---:|",
        f"| Event hợp lệ | {before_rows:,} | {bot_rows:,} | {after_rows:,} | {pct(bot_rows, before_rows)} |",
        f"| User hợp lệ | {before_users:,} | {bot_users:,} | {after_users:,} | {pct(bot_users, before_users)} |",
        "",
        "## Quy tắc sử dụng",
        "",
        "`is_bot` và `bot_reason` là cột audit của bảng normalized. Không dùng chúng làm feature mô hình ở Step 3–6.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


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
    parser.add_argument(
        "--bot-summary-md",
        type=Path,
        default=Path("report/task1_Hanh/bot_filter_summary.md"),
    )
    args = parser.parse_args()

    result = normalize(args.input, args.output)
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    print(payload)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(payload + "\n", encoding="utf-8")
    write_bot_summary_markdown(result, args.bot_summary_md)


if __name__ == "__main__":
    main()
