"""
Script: tune_step5_params.py
Mục đích:
  Benchmark & Tuning siêu tham số cho Step 5 (FP-Growth & Sequential Patterns)
  trên toàn bộ tập Train thật (split == 'train') trước khi nhận phân cụm thật ở Tuần 3.

Ràng buộc:
  - Chống Data Leakage: Chỉ đọc split == 'train' từ sessions_baskets.parquet.
  - An toàn RAM (< 8GB): Dùng polars lazy scan, lọc Frequent Item + Top-N, gọi gc.collect().
  - Chuẩn DATA_CONTRACT.md: lift > 1.0 cho luật kết hợp; count >= 5 cho Sequential Pattern.
"""

from __future__ import annotations

import gc
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import polars as pl
import psutil
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


def get_rss_mb() -> float:
    """Trả về mức RAM RSS hiện tại của process (MB)."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_fpgrowth_benchmark(
    baskets: list[list[str]],
    rule_level: str,
    top_n_label: str,
    min_support: float,
    min_confidence: float,
) -> tuple[dict, pd.DataFrame]:
    """Chạy 1 cấu hình FP-Growth + Association Rules và đo thời gian, RAM."""
    t0 = time.perf_counter()
    ram_before = get_rss_mb()
    peak_ram = ram_before

    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    df_bool = pd.DataFrame(te_ary, columns=te.columns_)
    peak_ram = max(peak_ram, get_rss_mb())

    freq_itemsets = fpgrowth(df_bool, min_support=min_support, use_colnames=True)
    peak_ram = max(peak_ram, get_rss_mb())

    if freq_itemsets.empty:
        rules_df = pd.DataFrame()
    else:
        rules_df = association_rules(
            freq_itemsets, metric="confidence", min_threshold=min_confidence
        )
        if not rules_df.empty:
            rules_df = rules_df[rules_df["lift"] > 1.0].copy()

    elapsed = time.perf_counter() - t0
    peak_ram = max(peak_ram, get_rss_mb())

    num_rules = len(rules_df)
    avg_lift = float(rules_df["lift"].mean()) if num_rules > 0 else 0.0
    max_lift = float(rules_df["lift"].max()) if num_rules > 0 else 0.0

    summary = {
        "rule_level": rule_level,
        "Top-N": top_n_label,
        "min_support": min_support,
        "min_confidence": min_confidence,
        "num_rules": num_rules,
        "avg_lift": round(avg_lift, 4),
        "max_lift": round(max_lift, 4),
        "time_sec": round(elapsed, 2),
        "peak_ram_mb": round(peak_ram, 1),
    }

    # Giải phóng biến trung gian
    del te, te_ary, df_bool, freq_itemsets
    gc.collect()

    return summary, rules_df


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    sessions_path = base_dir / "data" / "processed" / "sessions_baskets.parquet"
    meta_path = base_dir / "data" / "processed" / "products_meta.parquet"

    print("=" * 80)
    print("STEP 5 - TUẦN 2: BENCHMARK & TUNING SIÊU THAM SỐ TRÊN TẬP TRAIN THẬT")
    print("=" * 80)

    # 1. Đọc dữ liệu Train thật (chống Data Leakage tuyệt đối)
    t_load = time.perf_counter()
    train_df = (
        pl.scan_parquet(sessions_path)
        .filter(pl.col("split") == "train")
        .select(["categories_basket", "items_basket", "item_sequence"])
        .collect()
    )
    print(f"[*] Đã tải tập Train trong {time.perf_counter() - t_load:.2f}s | RAM: {get_rss_mb():.1f} MB")

    # Thống kê nhanh
    n_sessions = train_df.height
    avg_items_len = train_df.select(pl.col("items_basket").list.len().mean()).item()
    avg_cats_len = train_df.select(pl.col("categories_basket").list.len().mean()).item()
    avg_seq_len = train_df.select(pl.col("item_sequence").list.len().mean()).item()
    n_distinct_items = train_df.select(pl.col("items_basket").explode().n_unique()).item()
    n_distinct_cats = train_df.select(
        pl.col("categories_basket")
        .explode()
        .filter(pl.col("categories_basket").explode() != "unknown")
        .n_unique()
    ).item()

    print("\n--- 1. THỐNG KÊ NHANH TẬP TRAIN ---")
    print(f"  - Số phiên Train: {n_sessions:,}")
    print(f"  - Số sản phẩm phân biệt (items): {n_distinct_items:,}")
    print(f"  - Số ngành hàng phân biệt (categories, bỏ 'unknown'): {n_distinct_cats:,}")
    print(f"  - Độ dài TB items_basket: {avg_items_len:.3f}")
    print(f"  - Độ dài TB categories_basket: {avg_cats_len:.3f}")
    print(f"  - Độ dài TB item_sequence: {avg_seq_len:.3f}")

    # 2. Chuẩn bị dữ liệu Category
    cat_baskets_raw = train_df["categories_basket"].to_list()
    cat_baskets = [
        list({str(c) for c in b if c and c != "unknown"})
        for b in cat_baskets_raw
        if b is not None and len(b) > 0
    ]
    cat_baskets = [b for b in cat_baskets if len(b) >= 1]
    del cat_baskets_raw
    gc.collect()
    print(f"\n[*] Số giỏ Category hợp lệ (bỏ 'unknown'): {len(cat_baskets):,}")

    # 3. Chuẩn bị dữ liệu Item (lọc Frequent Item từ products_meta.parquet)
    meta_df = (
        pl.scan_parquet(meta_path)
        .select(["product_id", "category_code", "brand", "eligible_for_training", "item_status"])
        .collect()
    )
    eligible_items = set(
        meta_df.filter(
            (pl.col("eligible_for_training") == True) | (pl.col("item_status") == "Frequent Item")
        )["product_id"].to_list()
    )
    print(f"[*] Số sản phẩm Frequent Item / eligible_for_training: {len(eligible_items):,}")

    item_baskets_raw = train_df["items_basket"].to_list()
    eligible_counter: Counter[int] = Counter()
    for b in item_baskets_raw:
        if b:
            for it in b:
                if it in eligible_items:
                    eligible_counter[it] += 1

    # Lưu lại item_sequence để chạy Sequential Pattern sau, giải phóng train_df
    sequences = train_df["item_sequence"].to_list()
    del train_df
    gc.collect()

    results = []
    best_cat_rules = pd.DataFrame()
    best_item_rules = pd.DataFrame()

    # 4. Grid Search mức Category
    print("\n--- 2. BENCHMARK MỨC CATEGORY ---")
    for min_sup in [0.005, 0.01, 0.02]:
        for min_conf in [0.1, 0.2]:
            summary, rules_df = run_fpgrowth_benchmark(
                baskets=cat_baskets,
                rule_level="category",
                top_n_label="-",
                min_support=min_sup,
                min_confidence=min_conf,
            )
            results.append(summary)
            print(
                f"  [category] sup={min_sup:<5} conf={min_conf:<4} -> "
                f"rules={summary['num_rules']:<5} avg_lift={summary['avg_lift']:<6} "
                f"max_lift={summary['max_lift']:<6} time={summary['time_sec']}s ram={summary['peak_ram_mb']}MB"
            )
            if min_sup == 0.005 and min_conf == 0.1 and not rules_df.empty:
                best_cat_rules = rules_df.sort_values(
                    by=["lift", "confidence"], ascending=[False, False]
                ).head(10)
            del rules_df
            gc.collect()

    del cat_baskets
    gc.collect()

    # 5. Grid Search mức Item
    print("\n--- 3. BENCHMARK MỨC ITEM ---")
    for top_n in [300, 500, 800]:
        top_items_set = {it for it, _ in eligible_counter.most_common(top_n)}
        item_baskets = [
            list({str(it) for it in b if it in top_items_set})
            for b in item_baskets_raw
            if b is not None and len(b) > 0
        ]
        item_baskets = [b for b in item_baskets if len(b) >= 1]

        for min_sup in [0.001, 0.002, 0.005]:
            for min_conf in [0.1, 0.2]:
                summary, rules_df = run_fpgrowth_benchmark(
                    baskets=item_baskets,
                    rule_level="item",
                    top_n_label=str(top_n),
                    min_support=min_sup,
                    min_confidence=min_conf,
                )
                results.append(summary)
                print(
                    f"  [item] Top-{top_n} sup={min_sup:<5} conf={min_conf:<4} -> "
                    f"rules={summary['num_rules']:<5} avg_lift={summary['avg_lift']:<6} "
                    f"max_lift={summary['max_lift']:<6} time={summary['time_sec']}s ram={summary['peak_ram_mb']}MB"
                )
                if top_n == 500 and min_sup == 0.001 and min_conf == 0.1 and not rules_df.empty:
                    best_item_rules = rules_df.sort_values(
                        by=["lift", "confidence"], ascending=[False, False]
                    ).head(10)
                del rules_df
                gc.collect()

        del item_baskets
        gc.collect()

    del item_baskets_raw
    gc.collect()

    # 6. In bảng tổng hợp
    print("\n--- 4. BẢNG TỔNG HỢP KẾT QUẢ BENCHMARK ---")
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))

    # 7. Top 10 luật kết hợp tiêu biểu
    print("\n--- 5. TOP 10 LUẬT KẾT HỢP TIÊU BIỂU (CATEGORY & ITEM) ---")
    if not best_cat_rules.empty:
        print("\n[Category] (min_sup=0.005, min_conf=0.1):")
        for _, r in best_cat_rules.head(5).iterrows():
            ant = ",".join(sorted(list(r["antecedents"])))
            con = ",".join(sorted(list(r["consequents"])))
            print(f"  {ant} => {con} | sup={r['support']:.4f}, conf={r['confidence']:.4f}, lift={r['lift']:.4f}")

    if not best_item_rules.empty:
        meta_lookup = {
            str(row["product_id"]): (row["category_code"] or "unknown", row["brand"] or "unknown")
            for row in meta_df.iter_rows(named=True)
        }
        print("\n[Item] (Top-500, min_sup=0.001, min_conf=0.1):")
        for _, r in best_item_rules.head(5).iterrows():
            ant_ids = sorted(list(r["antecedents"]))
            con_ids = sorted(list(r["consequents"]))
            ant_str = ", ".join(f"{i} ({meta_lookup.get(i, ('?','?'))[0]} | {meta_lookup.get(i, ('?','?'))[1]})" for i in ant_ids)
            con_str = ", ".join(f"{i} ({meta_lookup.get(i, ('?','?'))[0]} | {meta_lookup.get(i, ('?','?'))[1]})" for i in con_ids)
            print(f"  {ant_str} => {con_str} | sup={r['support']:.4f}, conf={r['confidence']:.4f}, lift={r['lift']:.4f}")

    # 8. Sequential Patterns (A -> B, count >= 5)
    print("\n--- 6. SEQUENTIAL PATTERNS (A -> B, count >= 5) ---")
    t_seq = time.perf_counter()
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    source_totals: dict[int, int] = defaultdict(int)
    for seq in sequences:
        if not seq or len(seq) < 2:
            continue
        for i in range(len(seq) - 1):
            src = int(seq[i])
            tgt = int(seq[i + 1])
            pair_counts[(src, tgt)] += 1
            source_totals[src] += 1

    seq_records = [
        {
            "source_item": src,
            "target_item": tgt,
            "transition_prob": cnt / source_totals[src],
            "count": cnt,
        }
        for (src, tgt), cnt in pair_counts.items()
        if cnt >= 5 and source_totals[src] > 0
    ]
    seq_pl = pl.DataFrame(seq_records).sort(by=["transition_prob", "count"], descending=[True, True])
    print(f"  - Tổng số cặp chuyển tiếp (count >= 5): {seq_pl.height:,} | Thời gian: {time.perf_counter() - t_seq:.2f}s")

    top_seq = (
        seq_pl.head(10)
        .join(
            meta_df.select([
                pl.col("product_id").alias("source_item"),
                pl.col("category_code").alias("src_cat"),
                pl.col("brand").alias("src_brand"),
            ]),
            on="source_item",
            how="left",
        )
        .join(
            meta_df.select([
                pl.col("product_id").alias("target_item"),
                pl.col("category_code").alias("tgt_cat"),
                pl.col("brand").alias("tgt_brand"),
            ]),
            on="target_item",
            how="left",
        )
    )
    print("\nTop 10 cặp chuyển tiếp A -> B có transition_prob cao nhất:")
    for row in top_seq.iter_rows(named=True):
        print(
            f"  {row['source_item']} ({row['src_cat']} | {row['src_brand']}) -> "
            f"{row['target_item']} ({row['tgt_cat']} | {row['tgt_brand']}) | "
            f"prob={row['transition_prob']:.4f}, count={row['count']}"
        )


if __name__ == "__main__":
    main()
