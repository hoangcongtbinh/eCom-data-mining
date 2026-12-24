"""
Module: mine_rules.py
Author: Huy Hoàng (Thành viên 3 - Step 5)
Mục đích:
  Khai phá Mẫu kết hợp (FP-Growth) và Chuỗi tuần tự (Sequential Pattern Mining) theo từng cụm khách hàng.

Ràng buộc & Chống Data Leakage:
  1. CHỐNG DATA LEAKAGE: Chỉ lọc và sử dụng các bản ghi có split == 'train' từ sessions_baskets.parquet.
  2. Output files:
     - data/rules/rules_by_cluster.parquet (8 cột chuẩn DATA_CONTRACT)
     - data/rules/seq_patterns_by_cluster.parquet (5 cột chuẩn DATA_CONTRACT)
  3. Định dạng Apache Parquet (snappy compression), chuẩn kiểu dữ liệu (int32, int64, float64, string).
  4. Tối ưu RAM: Lọc min_support, giới hạn Top-N item phổ biến cho fp-growth mức item.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


def load_train_sessions_with_clusters(
    sessions_path: str = "data/processed/sessions_baskets.parquet",
    clusters_path: str = "data/clustering/user_clusters.parquet",
) -> pl.DataFrame:
    """
    Đọc dữ liệu sessions_baskets và user_clusters,
    BẮT BUỘC lọc split == 'train' để chống Data Leakage, sau đó join lấy cluster_id.
    """
    print(f"[*] Đang tải {sessions_path} (lọc split == 'train')...")
    sessions_df = pl.read_parquet(sessions_path).filter(pl.col("split") == "train")
    
    print(f"[*] Đang tải {clusters_path} (lọc split == 'train')...")
    clusters_df = (
        pl.read_parquet(clusters_path)
        .filter(pl.col("split") == "train")
        .select(["user_id", "cluster_id"])
    )
    
    # Join sessions với clusters theo user_id
    joined_df = sessions_df.join(clusters_df, on="user_id", how="inner")
    print(f"[+] Số phiên Train hợp lệ sau khi join cụm: {joined_df.height:,}")
    return joined_df


def mine_fp_growth_for_cluster(
    baskets: list[list[str]],
    cluster_id: int,
    rule_level: str,
    min_support: float = 0.01,
    min_confidence: float = 0.1,
    min_lift: float = 1.0,
    max_rules: int = 1000,
) -> list[dict[str, Any]]:
    """
    Khai phá luật kết hợp FP-Growth cho 1 cụm cụ thể ở 1 mức (category hoặc item).
    """
    if not baskets or len(baskets) < 5:
        return []

    # One-hot encode transactions (sparse=True để tiết kiệm RAM)
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets, sparse=True)
    df_bool = pd.DataFrame.sparse.from_spmatrix(te_ary, columns=te.columns_)

    # 1. Frequent itemsets via FP-Growth
    try:
        frequent_itemsets = fpgrowth(df_bool, min_support=min_support, use_colnames=True)
    except Exception as exc:
        print(f"    [!] Lỗi khi chạy fpgrowth cho cụm {cluster_id} ({rule_level}): {exc}")
        return []

    if frequent_itemsets.empty:
        return []

    # 2. Sinh luật kết hợp qua association_rules
    try:
        rules_df = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    except Exception as exc:
        print(f"    [!] Lỗi khi sinh association_rules cho cụm {cluster_id} ({rule_level}): {exc}")
        return []

    if rules_df.empty:
        return []

    # Lọc Lift > min_lift (chuẩn DATA_CONTRACT: lift > 1.0)
    if min_lift > 0:
        rules_df = rules_df[rules_df["lift"] > min_lift]

    if rules_df.empty:
        return []

    # Sắp xếp theo lift giảm dần, confidence giảm dần
    rules_df = rules_df.sort_values(by=["lift", "confidence", "support"], ascending=[False, False, False])
    if len(rules_df) > max_rules:
        rules_df = rules_df.head(max_rules)

    records = []
    for _, row in rules_df.iterrows():
        ant = sorted(list(row["antecedents"]))
        con = sorted(list(row["consequents"]))
        records.append({
            "cluster_id": int(cluster_id),
            "antecedents": ",".join(str(x) for x in ant),
            "consequents": ",".join(str(x) for x in con),
            "support": float(row["support"]),
            "confidence": float(row["confidence"]),
            "lift": float(row["lift"]),
            "rule_level": str(rule_level),
        })

    return records


def run_fp_growth_pipeline(
    train_sessions: pl.DataFrame,
    products_meta_path: str = "data/processed/products_meta.parquet",
    min_support_cat: float = 0.005,
    min_confidence_cat: float = 0.1,
    min_support_item: float = 0.003,
    min_confidence_item: float = 0.1,
    top_n_items: int = 300,
) -> pl.DataFrame:
    """
    Thực thi FP-Growth trên từng cụm ở cả 2 cấp độ: 'category' và 'item'.
    """
    print("\n--- BẮT ĐẦU NHÁNH 1: FP-GROWTH (ASSOCIATION RULES) THEO TỪNG CỤM ---")
    
    # Lọc nhóm Frequent Item (eligible_for_training == True) từ products_meta.parquet
    eligible_items: set[int] | None = None
    if Path(products_meta_path).exists():
        meta_df = (
            pl.scan_parquet(products_meta_path)
            .select(["product_id", "eligible_for_training", "item_status"])
            .filter((pl.col("eligible_for_training") == True) | (pl.col("item_status") == "Frequent Item"))
            .collect()
        )
        eligible_items = set(meta_df["product_id"].to_list())
        print(f"[*] Đã tải {len(eligible_items):,} sản phẩm Frequent Item từ {products_meta_path}.")

    # Tìm Top-N items phổ biến toàn tập train (trong nhóm Frequent Item) để giới hạn bảng nhị phân
    all_items = [
        item
        for basket in train_sessions["items_basket"].to_list()
        if basket is not None
        for item in basket
        if eligible_items is None or item in eligible_items
    ]
    item_freq = Counter(all_items)
    frequent_items_set = {item for item, _ in item_freq.most_common(top_n_items)}
    print(f"[*] Đã lọc Top-{len(frequent_items_set)} items phổ biến nhất trong Train để tối ưu RAM.")

    # Lấy danh sách cluster_id phân biệt
    cluster_ids = sorted(train_sessions["cluster_id"].unique().to_list())
    all_rule_records: list[dict[str, Any]] = []

    for cid in cluster_ids:
        print(f"\n[+] Khai phá luật cho Cluster {cid}...", flush=True)
        cluster_data = train_sessions.filter(pl.col("cluster_id") == cid)
        
        # 1. Cấp độ Category
        cat_baskets_raw = cluster_data["categories_basket"].to_list()
        cat_baskets = [
            list(set([str(c) for c in b if c and c != "unknown"]))
            for b in cat_baskets_raw
            if b is not None and len(b) > 0
        ]
        # Lọc các giỏ có ít nhất 1 item (mẫu số support là số giỏ hợp lệ sau khi bỏ 'unknown' của cụm)
        n_total_cluster_sessions = cluster_data.height
        cat_baskets = [b for b in cat_baskets if len(b) >= 1]
        print(f"    - Cụm {cid} [category]: {len(cat_baskets):,}/{n_total_cluster_sessions:,} giỏ hợp lệ sau lọc 'unknown' (dùng làm mẫu số support).", flush=True)
        
        # Tự động điều chỉnh min_support nếu số giỏ nhỏ để đảm bảo sinh được luật có ý nghĩa
        cur_min_sup_cat = min_support_cat
        cat_rules = mine_fp_growth_for_cluster(
            baskets=cat_baskets,
            cluster_id=cid,
            rule_level="category",
            min_support=cur_min_sup_cat,
            min_confidence=min_confidence_cat,
            min_lift=1.0,
        )
        if len(cat_rules) == 0 and cur_min_sup_cat > 0.002:
            # Thử nới ngưỡng một chút cho data nhỏ/mock
            cat_rules = mine_fp_growth_for_cluster(
                baskets=cat_baskets,
                cluster_id=cid,
                rule_level="category",
                min_support=0.002,
                min_confidence=0.05,
                min_lift=1.0,
            )
        print(f"    - Cụm {cid} [category]: sinh được {len(cat_rules)} luật.", flush=True)
        all_rule_records.extend(cat_rules)

        # 2. Cấp độ Item
        item_baskets_raw = cluster_data["items_basket"].to_list()
        item_baskets = [
            list(set([str(it) for it in b if it in frequent_items_set]))
            for b in item_baskets_raw
            if b is not None and len(b) > 0
        ]
        # Mẫu số support là số giỏ hợp lệ sau khi lọc Top-N Frequent Item của cụm
        item_baskets = [b for b in item_baskets if len(b) >= 1]
        print(f"    - Cụm {cid} [item]: {len(item_baskets):,}/{n_total_cluster_sessions:,} giỏ hợp lệ sau lọc Top-{top_n_items} (dùng làm mẫu số support).", flush=True)

        cur_min_sup_item = min_support_item
        item_rules = mine_fp_growth_for_cluster(
            baskets=item_baskets,
            cluster_id=cid,
            rule_level="item",
            min_support=cur_min_sup_item,
            min_confidence=min_confidence_item,
            min_lift=1.0,
        )
        if len(item_rules) == 0 and cur_min_sup_item > 0.001:
            item_rules = mine_fp_growth_for_cluster(
                baskets=item_baskets,
                cluster_id=cid,
                rule_level="item",
                min_support=0.001,
                min_confidence=0.02,
                min_lift=1.0,
            )
        print(f"    - Cụm {cid} [item]: sinh được {len(item_rules)} luật.", flush=True)
        all_rule_records.extend(item_rules)
        import gc
        gc.collect()

    if not all_rule_records:
        print("[!] Cảnh báo: Không sinh được luật nào với ngưỡng hiện tại!")
        schema = {
            "rule_id": pl.String,
            "cluster_id": pl.Int32,
            "antecedents": pl.String,
            "consequents": pl.String,
            "support": pl.Float64,
            "confidence": pl.Float64,
            "lift": pl.Float64,
            "rule_level": pl.String,
        }
        return pl.DataFrame(schema=schema)

    # Đánh số rule_id theo từng cụm: format: R_{cluster_id}_{idx}
    rules_df = pl.DataFrame(all_rule_records)
    # Thêm rule_id theo window group
    rules_df = rules_df.with_columns(
        pl.concat_str([
            pl.lit("R_"),
            pl.col("cluster_id").cast(pl.String),
            pl.lit("_"),
            (pl.int_range(0, pl.len()).over("cluster_id") + 1).cast(pl.String)
        ]).alias("rule_id")
    )

    # Sắp xếp đúng 8 cột bắt buộc của DATA_CONTRACT.md
    final_cols = [
        "rule_id",
        "cluster_id",
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift",
        "rule_level",
    ]
    rules_df = rules_df.select([
        pl.col("rule_id").cast(pl.String),
        pl.col("cluster_id").cast(pl.Int32),
        pl.col("antecedents").cast(pl.String),
        pl.col("consequents").cast(pl.String),
        pl.col("support").cast(pl.Float64),
        pl.col("confidence").cast(pl.Float64),
        pl.col("lift").cast(pl.Float64),
        pl.col("rule_level").cast(pl.String),
    ])

    print(f"\n[+] Tổng cộng sinh được {rules_df.height:,} luật kết hợp trên tất cả các cụm.")
    return rules_df


def run_sequential_patterns_pipeline(
    train_sessions: pl.DataFrame,
    min_count: int = 5,
) -> pl.DataFrame:
    """
    Thực thi Khai phá chuỗi chuyển tiếp liền kề 1 bước Next-Item Transition Matrix (A -> B) theo từng cụm.
    Ghi chú: Sử dụng ma trận chuyển tiếp liền kề 1 bước (tối đa 15 item gần nhất, loại bỏ self-loop A -> A)
    để tối ưu bộ nhớ 8GB RAM thay cho thuật toán PrefixSpan đầy đủ.
    Tính xác suất chuyển tiếp: P(target_item | source_item) = Count(A -> B) / Count(A xuất hiện có bước tiếp sang item khác)
    Lọc count >= min_count.
    """
    print("\n--- BẮT ĐẦU NHÁNH 2: SEQUENTIAL PATTERN (NEXT-ITEM TRANSITION) THEO CỤM ---")
    cluster_ids = sorted(train_sessions["cluster_id"].unique().to_list())
    all_seq_records: list[dict[str, Any]] = []

    for cid in cluster_ids:
        cluster_data = train_sessions.filter(pl.col("cluster_id") == cid)
        sequences = cluster_data["item_sequence"].to_list()

        # Đếm tần suất cặp chuyển tiếp (source -> target)
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        source_totals: dict[int, int] = defaultdict(int)

        for seq in sequences:
            if not seq or len(seq) < 2:
                continue
            # Giới hạn tối đa 15 item gần nhất để tối ưu tốc độ và bộ nhớ
            seq_trimmed = seq[-15:] if len(seq) > 15 else seq
            for i in range(len(seq_trimmed) - 1):
                src = int(seq_trimmed[i])
                tgt = int(seq_trimmed[i + 1])
                if src == tgt:
                    # Loại bỏ hoàn toàn self-loop A -> A
                    continue
                pair_counts[(src, tgt)] += 1
                source_totals[src] += 1

        cluster_records = []
        for (src, tgt), cnt in pair_counts.items():
            if cnt >= min_count:
                prob = float(cnt) / float(source_totals[src]) if source_totals[src] > 0 else 0.0
                cluster_records.append({
                    "cluster_id": int(cid),
                    "source_item": int(src),
                    "target_item": int(tgt),
                    "transition_prob": float(prob),
                    "count": int(cnt),
                })

        print(f"    - Cụm {cid}: sinh được {len(cluster_records)} cặp chuyển tiếp (count >= {min_count}).", flush=True)
        all_seq_records.extend(cluster_records)

    if not all_seq_records:
        print("[!] Không có chuỗi chuyển tiếp nào thỏa điều kiện.")
        schema = {
            "cluster_id": pl.Int32,
            "source_item": pl.Int64,
            "target_item": pl.Int64,
            "transition_prob": pl.Float64,
            "count": pl.Int64,
        }
        return pl.DataFrame(schema=schema)

    seq_df = pl.DataFrame(all_seq_records)
    # Sắp xếp và đảm bảo đúng 5 cột theo DATA_CONTRACT
    seq_df = seq_df.select([
        pl.col("cluster_id").cast(pl.Int32),
        pl.col("source_item").cast(pl.Int64),
        pl.col("target_item").cast(pl.Int64),
        pl.col("transition_prob").cast(pl.Float64),
        pl.col("count").cast(pl.Int64),
    ]).sort(by=["cluster_id", "transition_prob", "count"], descending=[False, True, True])

    print(f"\n[+] Tổng cộng sinh được {seq_df.height:,} cặp chuỗi tuần tự.")
    return seq_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Association Rules and Sequential Patterns by Cluster")
    parser.add_argument("--sessions", type=str, default="data/processed/sessions_baskets.parquet")
    parser.add_argument("--clusters", type=str, default="data/clustering/user_clusters.parquet")
    parser.add_argument("--meta", type=str, default="data/processed/products_meta.parquet")
    parser.add_argument("--rules-out", type=str, default="data/rules/rules_by_cluster.parquet")
    parser.add_argument("--seq-out", type=str, default="data/rules/seq_patterns_by_cluster.parquet")
    parser.add_argument("--min-sup-cat", type=float, default=0.005)
    parser.add_argument("--min-conf-cat", type=float, default=0.1)
    parser.add_argument("--min-sup-item", type=float, default=0.003)
    parser.add_argument("--min-conf-item", type=float, default=0.1)
    parser.add_argument("--min-seq-count", type=int, default=5)
    parser.add_argument("--top-n-items", type=int, default=300)
    args = parser.parse_args()

    # 1. Tải dữ liệu lọc Train
    train_sessions = load_train_sessions_with_clusters(args.sessions, args.clusters)

    # 2. Khai phá FP-Growth
    rules_df = run_fp_growth_pipeline(
        train_sessions=train_sessions,
        products_meta_path=args.meta,
        min_support_cat=args.min_sup_cat,
        min_confidence_cat=args.min_conf_cat,
        min_support_item=args.min_sup_item,
        min_confidence_item=args.min_conf_item,
        top_n_items=args.top_n_items,
    )

    # 3. Khai phá Sequential Patterns
    seq_df = run_sequential_patterns_pipeline(
        train_sessions=train_sessions,
        min_count=args.min_seq_count,
    )

    # 4. Xuất file Parquet chuẩn hóa
    rules_out_path = Path(args.rules_out)
    rules_out_path.parent.mkdir(parents=True, exist_ok=True)
    rules_df.write_parquet(rules_out_path, compression="snappy")
    print(f"\n[OK] Đã xuất rules_by_cluster.parquet: {rules_out_path} ({rules_df.height:,} dòng)")

    seq_out_path = Path(args.seq_out)
    seq_out_path.parent.mkdir(parents=True, exist_ok=True)
    seq_df.write_parquet(seq_out_path, compression="snappy")
    print(f"[OK] Đã xuất seq_patterns_by_cluster.parquet: {seq_out_path} ({seq_df.height:,} dòng)")


if __name__ == "__main__":
    main()
