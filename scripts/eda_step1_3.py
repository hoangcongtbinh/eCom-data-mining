"""Generate Hoàng Công's EDA evidence for the TV1 Step 1-3 pipeline.

The analysis is intentionally run on the selected, normalized users used by
the processed outputs.  It creates reproducible PNG charts under
``report/figures`` and a JSON/Markdown summary under ``report/step1_3_eda``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl


EXPECTED_FUNNEL = ["view", "cart", "purchase"]
WEEKDAY_NAMES = {
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
    7: "Sun",
}


def collect(lf: pl.LazyFrame) -> pl.DataFrame:
    return lf.collect(engine="streaming")


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def save_bar(
    labels: list[str],
    values: list[float],
    path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    rotate: int = 0,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(labels, values, color="#2563eb")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=rotate)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_hist(
    values: list[float],
    path: Path,
    *,
    title: str,
    xlabel: str,
    bins: int = 30,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(values, bins=bins, color="#0f766e", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Số lượng")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def numeric_summary(frame: pl.DataFrame, column: str) -> dict[str, float | int | None]:
    if frame.is_empty():
        return {"count": 0, "mean": None, "median": None, "p25": None, "p75": None, "max": None}
    series = frame.get_column(column).cast(pl.Float64)
    return {
        "count": frame.height,
        "mean": float(series.mean()),
        "median": float(series.median()),
        "p25": float(series.quantile(0.25)),
        "p75": float(series.quantile(0.75)),
        "max": float(series.max()),
    }


def session_summary(frame: pl.DataFrame) -> dict[str, Any]:
    if frame.is_empty():
        return {
            "session_count": 0,
            "purchase_session_count": 0,
            "purchase_session_rate": None,
            "one_event_session_count": 0,
            "one_event_session_rate": None,
        }
    return {
        "session_count": frame.height,
        "purchase_session_count": int(frame.filter(pl.col("has_purchase")).height),
        "purchase_session_rate": float(frame["has_purchase"].mean()),
        "one_event_session_count": int(frame.filter(pl.col("event_count") == 1).height),
        "one_event_session_rate": float((frame["event_count"] == 1).mean()),
        "duration_seconds": numeric_summary(frame, "duration_seconds"),
        "events_per_session": numeric_summary(frame, "event_count"),
    }


def generate(
    normalized_path: Path,
    processed_dir: Path,
    output_dir: Path,
    fig_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("report/figures") if fig_dir is None else fig_dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    users = pl.read_parquet(processed_dir / "users_features.parquet")
    sessions = pl.read_parquet(processed_dir / "sessions_baskets.parquet")
    selected_users = users.select("user_id").unique()

    events = collect(
        pl.scan_parquet(normalized_path)
        .join(selected_users.lazy(), on="user_id", how="inner")
        .select(
            [
                "event_time",
                "event_type",
                "product_id",
                "category_code",
                "brand",
                "user_id",
                "user_session",
            ]
        )
    )
    train_sessions = sessions.filter(pl.col("split") == "train")
    train_end_max = train_sessions["session_end"].max()
    train_user_ids = users.filter(pl.col("split") == "train").select("user_id").unique()
    train_events = events.join(train_user_ids, on="user_id", how="inner")
    if train_end_max is not None:
        train_events = train_events.filter(pl.col("event_time") <= train_end_max)

    # Event distribution and conversion funnel.
    event_distribution = (
        events.group_by("event_type")
        .agg(
            [
                pl.len().alias("event_count"),
                pl.col("user_id").n_unique().alias("unique_users"),
            ]
        )
        .sort("event_count", descending=True)
    )
    funnel = (
        event_distribution.filter(pl.col("event_type").is_in(EXPECTED_FUNNEL))
        .with_columns(
            pl.col("event_type").replace({name: i for i, name in enumerate(EXPECTED_FUNNEL)}).alias("__order")
        )
        .sort("__order")
        .drop("__order")
    )
    funnel_users = {
        row["event_type"]: int(row["unique_users"])
        for row in funnel.to_dicts()
    }
    conversion_rates = {
        "cart_users_over_view_users": (
            funnel_users.get("cart", 0) / funnel_users["view"]
            if funnel_users.get("view", 0)
            else None
        ),
        "purchase_users_over_cart_users": (
            funnel_users.get("purchase", 0) / funnel_users["cart"]
            if funnel_users.get("cart", 0)
            else None
        ),
        "purchase_users_over_view_users": (
            funnel_users.get("purchase", 0) / funnel_users["view"]
            if funnel_users.get("view", 0)
            else None
        ),
    }
    save_bar(
        funnel["event_type"].to_list(),
        funnel["event_count"].cast(pl.Float64).to_list(),
        fig_dir / "01_event_funnel.png",
        title="Event funnel trong nhóm User được chọn",
        xlabel="Event type",
        ylabel="Số event",
    )

    # Hour and weekday distributions.
    time_distribution = events.with_columns(
        [
            pl.col("event_time").dt.hour().alias("hour"),
            pl.col("event_time").dt.weekday().alias("weekday"),
        ]
    )
    by_hour = time_distribution.group_by("hour").len().sort("hour")
    save_bar(
        [str(x) for x in by_hour["hour"].to_list()],
        by_hour["len"].cast(pl.Float64).to_list(),
        fig_dir / "02_events_by_hour.png",
        title="Phân bố event theo giờ UTC",
        xlabel="Giờ",
        ylabel="Số event",
    )
    by_weekday = time_distribution.group_by("weekday").len().sort("weekday")
    weekday_labels = [WEEKDAY_NAMES.get(int(x), str(x)) for x in by_weekday["weekday"].to_list()]
    save_bar(
        weekday_labels,
        by_weekday["len"].cast(pl.Float64).to_list(),
        fig_dir / "03_events_by_weekday.png",
        title="Phân bố event theo ngày trong tuần",
        xlabel="Ngày",
        ylabel="Số event",
    )

    # Top categories and brands, excluding normalized unknown values.
    categories = (
        events.filter(pl.col("category_code") != "unknown")
        .group_by("category_code")
        .len()
        .sort("len", descending=True)
        .head(15)
    )
    save_bar(
        categories["category_code"].to_list()[::-1],
        categories["len"].cast(pl.Float64).to_list()[::-1],
        fig_dir / "04_top_categories.png",
        title="Top 15 ngành hàng theo số event",
        xlabel="Category",
        ylabel="Số event",
        rotate=35,
    )
    brands = (
        events.filter(pl.col("brand") != "unknown")
        .group_by("brand")
        .len()
        .sort("len", descending=True)
        .head(15)
    )
    save_bar(
        brands["brand"].to_list()[::-1],
        brands["len"].cast(pl.Float64).to_list()[::-1],
        fig_dir / "05_top_brands.png",
        title="Top 15 thương hiệu theo số event",
        xlabel="Brand",
        ylabel="Số event",
        rotate=35,
    )

    # Original-vs-new session comparison is made on Train, where both sides
    # represent the complete observed history and no target masking is needed.
    old_events = train_events.filter(pl.col("user_session").is_not_null())
    old_sessions = (
        old_events.group_by(["user_id", "user_session"])
        .agg(
            [
                pl.len().alias("event_count"),
                pl.col("event_time").min().alias("session_start"),
                pl.col("event_time").max().alias("session_end"),
                (pl.col("event_type") == "purchase").any().alias("has_purchase"),
            ]
        )
        .with_columns(
            ((pl.col("session_end") - pl.col("session_start")).dt.total_seconds())
            .cast(pl.Float64)
            .alias("duration_seconds")
        )
    )
    new_sessions = (
        sessions.filter(pl.col("split") == "train")
        .with_columns(pl.col("item_sequence").list.len().cast(pl.Int64).alias("event_count"))
    )

    comparison_labels = ["Original user_session", "TV1 session (>30 phút)"]
    comparison_counts = [old_sessions.height, new_sessions.height]
    save_bar(
        comparison_labels,
        [float(x) for x in comparison_counts],
        fig_dir / "06_session_count_comparison.png",
        title="So sánh số lượng session trên Train",
        xlabel="Cách tạo session",
        ylabel="Số session",
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.boxplot(
        [old_sessions["duration_seconds"].to_list(), new_sessions["duration_seconds"].to_list()],
        tick_labels=["Original", "TV1 >30 phút"],
        showfliers=False,
    )
    ax.set_title("So sánh thời lượng session trên Train")
    ax.set_ylabel("Thời lượng (giây)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "07_session_duration_comparison.png", dpi=160)
    plt.close(fig)

    old_summary = session_summary(old_sessions)
    new_summary = session_summary(new_sessions)

    summary: dict[str, Any] = {
        "scope": {
            "normalized_input": str(normalized_path.resolve()),
            "selected_users": users.height,
            "train_users": train_user_ids.height,
            "note": "Session comparison uses Train only so original and new sessions cover the same complete history.",
        },
        "event_distribution": event_distribution.to_dicts(),
        "funnel": funnel.to_dicts(),
        "funnel_conversion_rates": conversion_rates,
        "time_distribution": {
            "by_hour": by_hour.to_dicts(),
            "by_weekday": by_weekday.to_dicts(),
        },
        "top_categories": categories.to_dicts(),
        "top_brands": brands.to_dicts(),
        "session_comparison": {
            "original_user_session": old_summary,
            "tv1_sessionization": new_summary,
        },
        "outputs": [
            "01_event_funnel.png",
            "02_events_by_hour.png",
            "03_events_by_weekday.png",
            "04_top_categories.png",
            "05_top_brands.png",
            "06_session_count_comparison.png",
            "07_session_duration_comparison.png",
        ],
    }
    (output_dir / "eda_summary.json").write_text(
        json.dumps(jsonable(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def write_report(
    summary: dict[str, Any],
    output_dir: Path,
    report_path: Path,
    fig_dir: Path | None = None,
) -> None:
    fig_dir = Path("report/figures") if fig_dir is None else fig_dir
    fig_rel = Path(os.path.relpath(fig_dir, report_path.parent)).as_posix()
    event_rows = summary["event_distribution"]
    funnel_rows = summary["funnel"]
    old = summary["session_comparison"]["original_user_session"]
    new = summary["session_comparison"]["tv1_sessionization"]
    rates = summary["funnel_conversion_rates"]
    lines = [
        "# EDA trực quan hỗ trợ TV1 — Step 1–3",
        "",
        "## Phạm vi",
        "",
        "Phân tích được chạy trên nhóm User đã chọn trong pipeline TV1. So sánh session được thực hiện trên Train để hai phương án cùng nhìn thấy toàn bộ lịch sử và không đưa target future vào phân tích.",
        "",
        f"- Số User được phân tích: **{summary['scope']['selected_users']:,}**",
        f"- Số Train User: **{summary['scope']['train_users']:,}**",
        "",
        "## Phân bố event và funnel",
        "",
        "| Event | Số dòng | User khác nhau |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| `{row['event_type']}` | {row['event_count']:,} | {row['unique_users']:,} |"
        for row in event_rows
    )
    lines.extend(
        [
            "",
            f"![Event funnel]({fig_rel}/01_event_funnel.png)",
            "",
            "| Chỉ số chuyển đổi theo User | Tỷ lệ |",
            "|---|---:|",
            f"| Cart / View | {rates['cart_users_over_view_users']:.2%} |",
            f"| Purchase / Cart | {rates['purchase_users_over_cart_users']:.2%} |",
            f"| Purchase / View | {rates['purchase_users_over_view_users']:.2%} |",
            "",
            "Các tỷ lệ trên là tỷ lệ bao phủ User theo từng event type, không phải xác suất chuyển tiếp tuần tự. Vì một User có thể purchase mà không có event cart trong tập quan sát, Purchase/Cart có thể lớn hơn 100%.",
            "",
            "## Thời gian và ngành hàng",
            "",
            f"![Events by hour]({fig_rel}/02_events_by_hour.png)",
            "",
            f"![Events by weekday]({fig_rel}/03_events_by_weekday.png)",
            "",
            f"![Top categories]({fig_rel}/04_top_categories.png)",
            "",
            f"![Top brands]({fig_rel}/05_top_brands.png)",
            "",
            "## So sánh session gốc và session mới",
            "",
            "| Chỉ tiêu | Original `user_session` | TV1 >30 phút |",
            "|---|---:|---:|",
            f"| Số session | {old['session_count']:,} | {new['session_count']:,} |",
            f"| Tỷ lệ session có purchase | {old['purchase_session_rate']:.4f} | {new['purchase_session_rate']:.4f} |",
            f"| Session chỉ có 1 event | {old['one_event_session_count']:,} | {new['one_event_session_count']:,} |",
            f"| Tỷ lệ session chỉ có 1 event | {old['one_event_session_rate']:.4f} | {new['one_event_session_rate']:.4f} |",
            f"| Event/session trung bình | {old['events_per_session']['mean']:.2f} | {new['events_per_session']['mean']:.2f} |",
            f"| Duration trung bình (giây) | {old['duration_seconds']['mean']:.2f} | {new['duration_seconds']['mean']:.2f} |",
            f"| Duration P25 (giây) | {old['duration_seconds']['p25']:.2f} | {new['duration_seconds']['p25']:.2f} |",
            f"| Duration median (P50, giây) | {old['duration_seconds']['median']:.2f} | {new['duration_seconds']['median']:.2f} |",
            f"| Duration P75 (giây) | {old['duration_seconds']['p75']:.2f} | {new['duration_seconds']['p75']:.2f} |",
            "",
            f"![Session count comparison]({fig_rel}/06_session_count_comparison.png)",
            "",
            f"![Session duration comparison]({fig_rel}/07_session_duration_comparison.png)",
            "",
            "## Kết luận sử dụng cho báo cáo",
            "",
            "1. Event distribution được dùng để mô tả funnel và mức độ lệch về `view`.",
            "2. Biểu đồ giờ/ngày giúp xác định thời điểm hoạt động cao của User.",
            "3. Top category/brand mô tả bối cảnh kinh doanh của dữ liệu.",
            "4. So sánh session được giới hạn ở Train; session mới của TV1 là đầu vào chính cho basket và sequence mining.",
            "5. JSON đi kèm là nguồn số liệu tái lập cho slide và báo cáo.",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--normalized",
        type=Path,
        default=Path("data/processed/events_normalized.parquet"),
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("report/step1_3_eda")
    )
    parser.add_argument(
        "--fig-dir", type=Path, default=Path("report/figures")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("report/step1_3_eda/EDA_REPORT.md")
    )
    args = parser.parse_args()
    summary = generate(args.normalized, args.processed_dir, args.output_dir, fig_dir=args.fig_dir)
    write_report(summary, args.output_dir, args.report, fig_dir=args.fig_dir)
    print(json.dumps(jsonable(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
