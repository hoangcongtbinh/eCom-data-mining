from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLS = [
    "retrieval_rank",
    "item_cf_score",
    "als_score",
    "rule_boost_score",
    "hybrid_score",
    "recency_days",
    "frequency_sessions",
    "monetary_total",
    "total_events",
    "view_count",
    "cart_count",
    "purchase_count",
    "cart_abandonment_rate",
    "avg_session_duration_mins",
    "unique_items_count",
    "cluster_id",
    "distance_to_center",
    "price",
    "total_views",
    "total_carts",
    "total_purchases",
    "item_cart_to_view_rate",
    "item_purchase_to_cart_rate",
    "is_user_top_category",
    "price_to_user_monetary_ratio",
]


def build_reranker_features(
    candidates_df: pd.DataFrame,
    users_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    products_df: pd.DataFrame,
    target_future_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = candidates_df.merge(
        users_df[
            [
                "user_id",
                "recency_days",
                "frequency_sessions",
                "monetary_total",
                "total_events",
                "view_count",
                "cart_count",
                "purchase_count",
                "cart_abandonment_rate",
                "avg_session_duration_mins",
                "unique_items_count",
                "top_category",
            ]
        ],
        on="user_id",
        how="left",
    )

    df = df.merge(
        clusters_df[["user_id", "cluster_id", "cluster_name", "distance_to_center"]],
        on="user_id",
        how="left",
    )

    prod = products_df.copy()
    prod["item_cart_to_view_rate"] = prod["total_carts"] / np.maximum(prod["total_views"], 1)
    prod["item_purchase_to_cart_rate"] = prod["total_purchases"] / np.maximum(prod["total_carts"], 1)

    df = df.merge(
        prod[
            [
                "product_id",
                "category_code",
                "brand",
                "price",
                "total_views",
                "total_carts",
                "total_purchases",
                "item_cart_to_view_rate",
                "item_purchase_to_cart_rate",
            ]
        ],
        on="product_id",
        how="left",
    )

    df["is_user_top_category"] = (df["category_code"] == df["top_category"]).astype(int)
    avg_order = df["monetary_total"] / np.maximum(df["purchase_count"], 1)
    df["price_to_user_monetary_ratio"] = df["price"] / np.maximum(avg_order, 10.0)

    if target_future_df is not None:
        hits = (
            target_future_df[["user_id", "product_id"]]
            .drop_duplicates()
            .assign(is_hit=True)
        )
        df = df.merge(hits, on=["user_id", "product_id"], how="left")
        df["is_hit"] = df["is_hit"].fillna(False).astype(bool)

    return df


def format_explanation(row: pd.Series) -> str:
    if row.get("rule_boost_score", 0.0) > 0.2:
        return f"Luật cụm {row.get('cluster_name', 'Cluster')} (Rule={row['rule_boost_score']:.2f})"
    if row.get("is_user_top_category", 0) == 1:
        return f"Khớp ngành hàng yêu thích ({row.get('category_code', 'top_cat')})"
    if row.get("als_score", 0.0) >= row.get("item_cf_score", 0.0):
        return f"Lọc cộng tác ALS + Cụm {row.get('cluster_name', '')}"
    return "Tương đồng hành vi giỏ hàng (Item-CF)"
