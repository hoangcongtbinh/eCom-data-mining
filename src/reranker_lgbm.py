from __future__ import annotations

import argparse
import pickle
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")


FEATURE_COLS = [
    "retrieval_rank",
    "item_cf_score",
    "als_score",
    "rule_boost_score",
    "hybrid_score",
    "cf_als_ratio",
    "score_gap_from_top1",
    "score_ratio_to_user_mean",
    "rule_x_hybrid",
    "user_cat_affinity",
    "user_brand_affinity",
    "user_previously_interacted",
    "user_item_prev_score",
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
    "user_purchase_per_session",
    "cluster_id",
    "distance_to_center",
    "price",
    "total_views",
    "total_carts",
    "total_purchases",
    "item_cart_to_view_rate",
    "item_purchase_to_cart_rate",
    "item_popularity_log",
    "is_user_top_category",
    "price_to_user_monetary_ratio",
    "price_diff_from_cluster_mean",
]


def _per_user_minmax(df: pd.DataFrame, score_col: str) -> pd.Series:
    vals = df[score_col].astype(float)
    u_min = vals.groupby(df["user_id"]).transform("min")
    u_max = vals.groupby(df["user_id"]).transform("max")
    denom = u_max - u_min
    return pd.Series(
        np.where(denom > 1e-12, (vals - u_min) / np.where(denom > 1e-12, denom, 1.0), 0.0),
        index=df.index,
        dtype=np.float64,
    )


def _score_fold(
    ranker: lgb.LGBMRanker,
    clf: lgb.LGBMClassifier,
    df_subset: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    X_sub = df_subset[feature_cols].fillna(0.0)
    rank_pred = pd.Series(ranker.predict(X_sub), index=df_subset.index, dtype=np.float64)
    u_min = rank_pred.groupby(df_subset["user_id"]).transform("min")
    u_max = rank_pred.groupby(df_subset["user_id"]).transform("max")
    denom = u_max - u_min
    rank_norm = np.where(denom > 1e-12, (rank_pred - u_min) / np.where(denom > 1e-12, denom, 1.0), 0.0)
    prob_pred = clf.predict_proba(X_sub)[:, 1]
    return 0.6 * rank_norm + 0.4 * prob_pred


def generate_fallback_candidates(
    interactions_path: Path,
    products_path: Path,
    clusters_path: Path,
    out_candidates_path: Path,
    top_k: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    inter_df = pl.read_parquet(interactions_path).to_pandas()
    prod_df = pl.read_parquet(products_path).to_pandas()
    clust_df = pl.read_parquet(clusters_path).to_pandas()

    train_inter = inter_df[inter_df["split"] == "train"]
    obs_inter = inter_df[
        (inter_df["split"].isin(["val", "test"]))
        & (inter_df["split_part"] == "observed_history")
    ]

    item_pop = (
        train_inter.groupby("product_id")["interaction_score"]
        .sum()
        .reindex(prod_df["product_id"], fill_value=1.0)
    )
    item_pop_norm = (item_pop - item_pop.min()) / (item_pop.max() - item_pop.min() + 1e-9)
    prod_cat_map = dict(zip(prod_df["product_id"], prod_df["category_code"]))

    user_item_train = train_inter.pivot_table(
        index="user_id",
        columns="product_id",
        values="interaction_score",
        fill_value=0.0,
    )
    all_pids = prod_df["product_id"].to_numpy()

    norm_mat = user_item_train.to_numpy()
    col_norms = np.linalg.norm(norm_mat, axis=0, keepdims=True) + 1e-9
    norm_mat = norm_mat / col_norms
    sim_matrix = norm_mat.T @ norm_mat
    pid_to_idx = {int(pid): idx for idx, pid in enumerate(user_item_train.columns)}

    val_test_users = clust_df[clust_df["split"].isin(["val", "test"])][
        ["user_id", "split", "cluster_id"]
    ].drop_duplicates()

    obs_grouped = (
        obs_inter.groupby("user_id")
        .apply(lambda g: dict(zip(g["product_id"], g["interaction_score"])), include_groups=False)
        .to_dict()
    )

    rows = []
    for _, urow in val_test_users.iterrows():
        uid = int(urow["user_id"])
        split = str(urow["split"])
        obs_dict = obs_grouped.get(uid, {})
        obs_pids = list(obs_dict.keys())

        cat_counts: dict[str, int] = {}
        for pid in obs_pids:
            c = prod_cat_map.get(int(pid), "unknown")
            cat_counts[c] = cat_counts.get(c, 0) + 1
        fav_cat = max(cat_counts.items(), key=lambda x: x[1])[0] if cat_counts else "unknown"

        cf_scores = np.zeros(len(all_pids), dtype=np.float64)
        for idx, cand_pid in enumerate(all_pids):
            c_idx = pid_to_idx.get(int(cand_pid))
            if c_idx is not None and obs_pids:
                s = 0.0
                for opid, oscore in obs_dict.items():
                    o_idx = pid_to_idx.get(int(opid))
                    if o_idx is not None:
                        s += sim_matrix[c_idx, o_idx] * float(oscore)
                cf_scores[idx] = s / max(len(obs_pids), 1)

        if cf_scores.max() > 0:
            cf_scores = cf_scores / cf_scores.max()

        pop_vec = item_pop_norm.reindex(all_pids).to_numpy()
        cat_match_vec = np.array(
            [1.0 if prod_cat_map.get(int(p)) == fav_cat else 0.15 for p in all_pids],
            dtype=np.float64,
        )

        als_scores = np.clip(
            0.55 * pop_vec + 0.35 * cat_match_vec + rng.uniform(0.0, 0.1, size=len(all_pids)),
            0.0,
            1.0,
        )
        rule_scores = np.clip(
            0.65 * cat_match_vec + 0.25 * cf_scores + rng.uniform(0.0, 0.1, size=len(all_pids)),
            0.0,
            1.0,
        )
        hybrid_scores = 0.45 * als_scores + 0.35 * cf_scores + 0.20 * rule_scores

        top_indices = np.argsort(-hybrid_scores)[:top_k]
        for rank_idx, idx in enumerate(top_indices, start=1):
            rows.append(
                {
                    "user_id": uid,
                    "product_id": int(all_pids[idx]),
                    "split": split,
                    "retrieval_rank": int(rank_idx),
                    "item_cf_score": round(float(cf_scores[idx]), 6),
                    "als_score": round(float(als_scores[idx]), 6),
                    "rule_boost_score": round(float(rule_scores[idx]), 6),
                    "hybrid_score": round(float(hybrid_scores[idx]), 6),
                }
            )

    out_candidates_path.parent.mkdir(parents=True, exist_ok=True)
    pl_cand = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int64,
            "product_id": pl.Int64,
            "split": pl.String,
            "retrieval_rank": pl.Int32,
            "item_cf_score": pl.Float64,
            "als_score": pl.Float64,
            "rule_boost_score": pl.Float64,
            "hybrid_score": pl.Float64,
        },
    )
    pl_cand.write_parquet(out_candidates_path, compression="snappy")
    return pl_cand.to_pandas()


def build_reranker_features(
    candidates_df: pd.DataFrame,
    users_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    products_df: pd.DataFrame,
    observed_interactions_df: pd.DataFrame | None = None,
    target_future_df: pd.DataFrame | None = None,
    cluster_price_map: dict[int, float] | None = None,
) -> pd.DataFrame:
    df = candidates_df.merge(
        users_df[
            [
                "user_id",
                "split",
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
        on=["user_id", "split"],
        how="left",
    )

    df = df.merge(
        clusters_df[["user_id", "split", "cluster_id", "cluster_name", "distance_to_center"]],
        on=["user_id", "split"],
        how="left",
    )

    prod = products_df.copy()
    prod["item_cart_to_view_rate"] = prod["total_carts"] / np.maximum(prod["total_views"], 1)
    prod["item_purchase_to_cart_rate"] = prod["total_purchases"] / np.maximum(prod["total_carts"], 1)
    prod["item_popularity_log"] = np.log1p(
        prod["total_views"] + 2.5 * prod["total_carts"] + 5.0 * prod["total_purchases"]
    )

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
                "item_popularity_log",
            ]
        ],
        on="product_id",
        how="left",
    )

    df["cf_als_ratio"] = df["item_cf_score"] / (np.maximum(df["als_score"], 0.0) + 1e-6)
    user_max_hybrid = df.groupby(["user_id", "split"])["hybrid_score"].transform("max")
    user_mean_hybrid = df.groupby(["user_id", "split"])["hybrid_score"].transform("mean")
    df["score_gap_from_top1"] = user_max_hybrid - df["hybrid_score"]
    df["score_ratio_to_user_mean"] = df["hybrid_score"] / (user_mean_hybrid + 1e-6)
    df["rule_x_hybrid"] = df["rule_boost_score"] * df["hybrid_score"]
    df["user_purchase_per_session"] = df["purchase_count"] / np.maximum(df["frequency_sessions"], 1)

    df["is_user_top_category"] = (df["category_code"] == df["top_category"]).astype(int)
    avg_order = df["monetary_total"] / np.maximum(df["purchase_count"], 1)
    df["price_to_user_monetary_ratio"] = df["price"] / np.maximum(avg_order, 10.0)

    if cluster_price_map is None:
        if "split" in df.columns and (df["split"] == "val").any():
            ref_df = df[df["split"] == "val"]
        else:
            ref_df = df
        cluster_price_map = ref_df.groupby("cluster_id")["price"].mean().to_dict()
        fallback_price = float(ref_df["price"].mean()) if not ref_df.empty else 0.0
    else:
        fallback_price = float(np.mean(list(cluster_price_map.values()))) if cluster_price_map else 0.0

    cluster_mean_price = df["cluster_id"].map(cluster_price_map).fillna(fallback_price)
    df["price_diff_from_cluster_mean"] = df["price"] - cluster_mean_price

    if observed_interactions_df is not None and not observed_interactions_df.empty:
        obs_enriched = observed_interactions_df.merge(
            products_df[["product_id", "category_code", "brand"]],
            on="product_id",
            how="left",
        )
        user_total_obs = (
            obs_enriched.groupby(["user_id", "split"])["interaction_score"]
            .sum()
            .rename("u_tot_score")
            .reset_index()
        )

        ucat = (
            obs_enriched.groupby(["user_id", "split", "category_code"])["interaction_score"]
            .sum()
            .reset_index()
            .merge(user_total_obs, on=["user_id", "split"], how="left")
        )
        ucat["user_cat_affinity"] = ucat["interaction_score"] / (ucat["u_tot_score"] + 1e-6)

        ubrand = (
            obs_enriched.groupby(["user_id", "split", "brand"])["interaction_score"]
            .sum()
            .reset_index()
            .merge(user_total_obs, on=["user_id", "split"], how="left")
        )
        ubrand["user_brand_affinity"] = ubrand["interaction_score"] / (ubrand["u_tot_score"] + 1e-6)

        uitem = (
            obs_enriched.groupby(["user_id", "split", "product_id"])["interaction_score"]
            .sum()
            .reset_index()
            .rename(columns={"interaction_score": "user_item_prev_score"})
        )
        uitem["user_previously_interacted"] = 1

        df = df.merge(
            ucat[["user_id", "split", "category_code", "user_cat_affinity"]],
            on=["user_id", "split", "category_code"],
            how="left",
        )
        df = df.merge(
            ubrand[["user_id", "split", "brand", "user_brand_affinity"]],
            on=["user_id", "split", "brand"],
            how="left",
        )
        df = df.merge(
            uitem[["user_id", "split", "product_id", "user_previously_interacted", "user_item_prev_score"]],
            on=["user_id", "split", "product_id"],
            how="left",
        )
        df["user_cat_affinity"] = df["user_cat_affinity"].fillna(0.0)
        df["user_brand_affinity"] = df["user_brand_affinity"].fillna(0.0)
        df["user_previously_interacted"] = df["user_previously_interacted"].fillna(0).astype(int)
        df["user_item_prev_score"] = df["user_item_prev_score"].fillna(0.0)
    else:
        df["user_cat_affinity"] = df["is_user_top_category"].astype(float)
        df["user_brand_affinity"] = 0.0
        df["user_previously_interacted"] = 0
        df["user_item_prev_score"] = 0.0

    if target_future_df is not None:
        hit_triples = set(
            zip(
                target_future_df["user_id"].astype(int),
                target_future_df["product_id"].astype(int),
                target_future_df["split"].astype(str),
            )
        )
        df["is_hit"] = [
            (int(u), int(p), str(s)) in hit_triples
            for u, p, s in zip(df["user_id"], df["product_id"], df["split"])
        ]

    return df


def format_explanation(row: pd.Series) -> str:
    if row.get("rule_boost_score", 0.0) >= 0.65:
        return f"Luật cụm {row.get('cluster_name', 'Cluster')} (Rule={row['rule_boost_score']:.2f})"
    if row.get("is_user_top_category", 0) == 1:
        return f"Khớp ngành hàng ưa thích ({row.get('category_code', 'top_cat')})"
    if row.get("als_score", 0.0) >= row.get("item_cf_score", 0.0):
        return f"Lọc cộng tác ALS + Cụm {row.get('cluster_name', '')}"
    return "Tương đồng hành vi giỏ hàng (Item-CF)"


def compute_ranking_metrics(
    recs_df: pd.DataFrame,
    target_future_df: pd.DataFrame,
    k_list: list[int] | None = None,
) -> pd.DataFrame:
    if k_list is None:
        k_list = [5, 10, 20]

    gt_map = (
        target_future_df.groupby("user_id")["product_id"]
        .apply(set)
        .to_dict()
    )

    records = []
    for model_name, mgroup in recs_df.groupby("model_name"):
        user_Recs = (
            mgroup.sort_values(["user_id", "rank"])
            .groupby("user_id")["product_id"]
            .apply(list)
            .to_dict()
        )
        for k in k_list:
            precisions, recalls, ndcgs, hits = [], [], [], []
            for uid, pred_items in user_Recs.items():
                true_items = gt_map.get(uid, set())
                if not true_items:
                    continue
                top_k_items = pred_items[:k]
                hit_vec = [1 if item in true_items else 0 for item in top_k_items]
                n_hits = sum(hit_vec)

                precisions.append(n_hits / k)
                recalls.append(n_hits / len(true_items))
                hits.append(1.0 if n_hits > 0 else 0.0)

                dcg = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(hit_vec))
                idcg_len = min(len(true_items), k)
                idcg = sum(1.0 / np.log2(idx + 2) for idx in range(idcg_len))
                ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

            records.extend(
                [
                    {"model_name": model_name, "metric": f"Precision@{k}", "score": round(float(np.mean(precisions)), 4)},
                    {"model_name": model_name, "metric": f"Recall@{k}", "score": round(float(np.mean(recalls)), 4)},
                    {"model_name": model_name, "metric": f"NDCG@{k}", "score": round(float(np.mean(ndcgs)), 4)},
                    {"model_name": model_name, "metric": f"HitRate@{k}", "score": round(float(np.mean(hits)), 4)},
                ]
            )
    return pd.DataFrame(records)


def train_and_rerank_lgbm(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[Any], pd.DataFrame]:
    val_df = val_df.sort_values(
        ["user_id", "retrieval_rank", "product_id"], kind="mergesort"
    ).reset_index(drop=True)
    test_df = test_df.sort_values(
        ["user_id", "retrieval_rank", "product_id"], kind="mergesort"
    ).reset_index(drop=True)

    X_val = val_df[feature_cols].fillna(0.0)
    y_val = val_df["is_hit"].astype(int).to_numpy()
    groups_val = val_df["user_id"].to_numpy()

    unique_users = val_df["user_id"].nunique()
    effective_splits = n_splits if unique_users >= 10 else 3
    gkf = GroupKFold(n_splits=effective_splits)
    folds = list(gkf.split(X_val, y_val, groups=groups_val))

    oof_calib_preds = np.zeros(len(val_df), dtype=np.float64)
    test_preds = np.zeros(len(test_df), dtype=np.float64)
    models: list[Any] = []
    importances = np.zeros(len(feature_cols), dtype=np.float64)

    for fold_idx in range(effective_splits):
        es_fold = (fold_idx + 1) % effective_splits
        calib_idx = np.sort(folds[fold_idx][1])
        es_idx = np.sort(folds[es_fold][1])
        tr_idx = np.sort(
            np.concatenate(
                [folds[j][1] for j in range(effective_splits) if j != fold_idx and j != es_fold]
            )
        )

        X_tr, y_tr = X_val.iloc[tr_idx], y_val[tr_idx]
        X_es, y_es = X_val.iloc[es_idx], y_val[es_idx]

        q_tr = val_df.iloc[tr_idx].groupby("user_id", sort=False).size().to_numpy()
        q_es = val_df.iloc[es_idx].groupby("user_id", sort=False).size().to_numpy()

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=25,
            reg_alpha=1.0,
            reg_lambda=2.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state + fold_idx,
            verbose=-1,
        )
        ranker.fit(
            X_tr,
            y_tr,
            group=q_tr,
            eval_set=[(X_es, y_es)],
            eval_group=[q_es],
            eval_at=[5, 10, 20],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )

        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=25,
            reg_alpha=1.0,
            reg_lambda=2.0,
            class_weight="balanced",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state + 100 + fold_idx,
            verbose=-1,
        )
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_es, y_es)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )

        oof_calib_preds[calib_idx] = _score_fold(ranker, clf, val_df.iloc[calib_idx], feature_cols)
        fold_score = _score_fold(ranker, clf, test_df, feature_cols)
        test_preds += fold_score / effective_splits

        imp_r = ranker.feature_importances_ / (np.sum(ranker.feature_importances_) + 1e-9)
        imp_c = clf.feature_importances_ / (np.sum(clf.feature_importances_) + 1e-9)
        importances += (0.6 * imp_r + 0.4 * imp_c) / effective_splits
        models.append((ranker, clf))

    imp_df = (
        pd.DataFrame({"feature": feature_cols, "importance": np.round(importances, 6)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return test_preds, oof_calib_preds, models, imp_df


def plot_reranker_diagnostics(
    imp_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    saved: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(10, 7))
    top_imp = imp_df.head(18)
    sns.barplot(
        data=top_imp,
        x="importance",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("LightGBM Reranker — Top 18 Feature Importances", fontsize=13, fontweight="bold")
    ax.set_xlabel("Normalized Importance")
    ax.set_ylabel("Feature Name")
    plt.tight_layout()
    p1 = fig_dir / "01_lgbm_feature_importance.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["feature_importance"] = p1

    fig, ax = plt.subplots(figsize=(11, 6))
    sub_m = metrics_df[
        metrics_df["metric"].isin(["Precision@10", "Recall@10", "NDCG@10", "HitRate@10"])
    ]
    sns.barplot(
        data=sub_m,
        x="metric",
        y="score",
        hue="model_name",
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Stage 1 Retrieval vs Stage 2 LightGBM Reranker (@K=10 on Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score")
    ax.legend(title="Model", loc="best")
    plt.tight_layout()
    p2 = fig_dir / "02_lgbm_vs_stage1_metrics.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["metrics_comparison"] = p2

    return saved


def run_reranker_pipeline(
    candidates_path: str | Path = "data/recs/candidates_val_test.parquet",
    users_path: str | Path = "data/processed/users_features.parquet",
    clusters_path: str | Path = "data/clustering/user_clusters.parquet",
    products_path: str | Path = "data/processed/products_meta.parquet",
    interactions_path: str | Path = "data/processed/interactions_split.parquet",
    output_lgbm_path: str | Path = "data/recs/recs_lgbm.parquet",
    output_final_path: str | Path = "data/recs/recs_output.parquet",
    output_model_path: str | Path = "data/recs/lgbm_reranker.pkl",
    fig_dir: str | Path = "report/figures",
    top_k_output: int = 20,
    random_state: int = 42,
) -> dict[str, Any]:
    candidates_path = Path(candidates_path)
    users_path = Path(users_path)
    clusters_path = Path(clusters_path)
    products_path = Path(products_path)
    interactions_path = Path(interactions_path)
    output_lgbm_path = Path(output_lgbm_path)
    output_final_path = Path(output_final_path)
    output_model_path = Path(output_model_path)
    fig_dir = Path(fig_dir)

    output_lgbm_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not candidates_path.exists():
        print(f"[INFO] {candidates_path} not found. Generating Stage-1 candidates...")
        candidates_df = generate_fallback_candidates(
            interactions_path=interactions_path,
            products_path=products_path,
            clusters_path=clusters_path,
            out_candidates_path=candidates_path,
            top_k=50,
            seed=random_state,
        )
    else:
        candidates_df = pl.read_parquet(candidates_path).to_pandas()

    users_df = pl.read_parquet(users_path).to_pandas()
    clusters_df = pl.read_parquet(clusters_path).to_pandas()
    products_df = pl.read_parquet(products_path).to_pandas()
    interactions_df = pl.read_parquet(interactions_path).to_pandas()

    observed_interactions_df = interactions_df[
        (interactions_df["split"].isin(["val", "test"]))
        & (interactions_df["split_part"] == "observed_history")
    ]
    target_future_df = interactions_df[
        (interactions_df["split"].isin(["val", "test"]))
        & (interactions_df["split_part"] == "target_future")
    ]

    full_feat_df = build_reranker_features(
        candidates_df=candidates_df,
        users_df=users_df,
        clusters_df=clusters_df,
        products_df=products_df,
        observed_interactions_df=observed_interactions_df,
        target_future_df=target_future_df,
    )

    val_df = (
        full_feat_df[full_feat_df["split"] == "val"]
        .sort_values(["user_id", "retrieval_rank", "product_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    test_df = (
        full_feat_df[full_feat_df["split"] == "test"]
        .sort_values(["user_id", "retrieval_rank", "product_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    test_preds, oof_calib_preds, models, imp_df = train_and_rerank_lgbm(
        val_df=val_df,
        test_df=test_df,
        feature_cols=FEATURE_COLS,
        n_splits=5,
        random_state=random_state,
    )

    test_df["lgbm_raw_score"] = test_preds
    test_df["lgbm_norm_score"] = _per_user_minmax(test_df, "lgbm_raw_score")
    test_df["als_norm_score"] = _per_user_minmax(test_df, "als_score")
    test_df["hybrid_norm_score"] = _per_user_minmax(test_df, "hybrid_score")
    test_df["_stage1_raw"] = 0.35 * test_df["als_norm_score"] + 0.65 * test_df["hybrid_norm_score"]
    test_df["stage1_norm_score"] = _per_user_minmax(test_df, "_stage1_raw")

    val_df["lgbm_raw_score"] = oof_calib_preds
    val_df["lgbm_norm_score"] = _per_user_minmax(val_df, "lgbm_raw_score")
    val_df["als_norm_score"] = _per_user_minmax(val_df, "als_score")
    val_df["hybrid_norm_score"] = _per_user_minmax(val_df, "hybrid_score")
    val_df["_stage1_raw"] = 0.35 * val_df["als_norm_score"] + 0.65 * val_df["hybrid_norm_score"]
    val_df["stage1_norm_score"] = _per_user_minmax(val_df, "_stage1_raw")

    val_target_future = target_future_df[target_future_df["split"] == "val"]
    best_alpha = 0.35
    best_val_ndcg = -1.0
    for alpha in [0.15, 0.25, 0.35, 0.50, 0.65]:
        cand_val = val_df.copy()
        cand_val["s"] = alpha * cand_val["lgbm_norm_score"] + (1.0 - alpha) * cand_val["stage1_norm_score"]
        ranked_v = (
            cand_val.sort_values(["user_id", "s"], ascending=[True, False])
            .groupby("user_id", as_index=False)
            .head(top_k_output)
            .copy()
        )
        ranked_v["rank"] = ranked_v.groupby("user_id").cumcount() + 1
        ranked_v["model_name"] = "val_blend"
        m_v = compute_ranking_metrics(ranked_v, val_target_future, k_list=[10])
        if m_v.empty:
            continue
        ndcg10 = float(m_v[m_v["metric"] == "NDCG@10"]["score"].iloc[0])
        if ndcg10 > best_val_ndcg:
            best_val_ndcg = ndcg10
            best_alpha = alpha

    test_df["final_score"] = (
        best_alpha * test_df["lgbm_norm_score"] + (1.0 - best_alpha) * test_df["stage1_norm_score"]
    )

    lgbm_ranked = (
        test_df.sort_values(["user_id", "final_score"], ascending=[True, False])
        .groupby("user_id", as_index=False)
        .head(top_k_output)
        .copy()
    )
    lgbm_ranked["rank"] = lgbm_ranked.groupby("user_id").cumcount() + 1
    lgbm_ranked["model_name"] = "lightgbm"
    lgbm_ranked["explanation"] = lgbm_ranked.apply(format_explanation, axis=1)

    recs_schema = {
        "user_id": pl.Int64,
        "model_name": pl.String,
        "rank": pl.Int32,
        "product_id": pl.Int64,
        "final_score": pl.Float64,
        "is_hit": pl.Boolean,
        "explanation": pl.String,
    }

    lgbm_out_cols = [
        "user_id",
        "model_name",
        "rank",
        "product_id",
        "final_score",
        "is_hit",
        "explanation",
    ]
    lgbm_out_df = lgbm_ranked[lgbm_out_cols].copy()
    lgbm_out_df["final_score"] = lgbm_out_df["final_score"].round(6)

    pl_lgbm = pl.DataFrame(lgbm_out_df.to_dict(orient="list"), schema=recs_schema)
    pl_lgbm.write_parquet(output_lgbm_path, compression="snappy")

    if output_final_path.exists():
        existing_df = pl.read_parquet(output_final_path).to_pandas()
        other_models = existing_df[existing_df["model_name"] != "lightgbm"]
        if not other_models.empty:
            combined_df = pd.concat([other_models[lgbm_out_cols], lgbm_out_df], ignore_index=True)
        else:
            combined_df = lgbm_out_df.copy()
    else:
        combined_df = lgbm_out_df.copy()

    pl_final = pl.DataFrame(combined_df.to_dict(orient="list"), schema=recs_schema)
    pl_final.write_parquet(output_final_path, compression="snappy")

    eval_df = combined_df
    if eval_df["model_name"].nunique() < 2:
        hyb_ref = (
            test_df.sort_values(["user_id", "hybrid_score"], ascending=[True, False])
            .groupby("user_id", as_index=False)
            .head(top_k_output)
            .copy()
        )
        hyb_ref["rank"] = hyb_ref.groupby("user_id").cumcount() + 1
        hyb_ref["model_name"] = "hybrid_top50_ref"
        hyb_ref["final_score"] = hyb_ref["hybrid_score"].round(6)
        hyb_ref["explanation"] = "Hybrid Top-50 reference"
        eval_df = pd.concat([eval_df, hyb_ref[lgbm_out_cols]], ignore_index=True)

    test_target_future = target_future_df[target_future_df["split"] == "test"]
    metrics_df = compute_ranking_metrics(eval_df, test_target_future, k_list=[5, 10, 20])

    plot_reranker_diagnostics(imp_df=imp_df, metrics_df=metrics_df, fig_dir=fig_dir)

    artifact = {
        "models": models,
        "feature_cols": FEATURE_COLS,
        "best_alpha": best_alpha,
        "feature_importances": imp_df,
        "test_metrics": metrics_df,
    }
    with open(output_model_path, "wb") as f:
        pickle.dump(artifact, f)

    print("=" * 70)
    print("[OK] Step 6 LightGBM Reranker completed!")
    print(f"  - recs_lgbm.parquet   : {output_lgbm_path} ({pl_lgbm.height:,} rows)")
    print(f"  - recs_output.parquet : {output_final_path} ({pl_final.height:,} rows)")
    print(f"  - Model artifact      : {output_model_path}")
    print("-" * 70)
    piv_metrics = metrics_df.pivot(index="model_name", columns="metric", values="score")
    print(piv_metrics.to_string())
    print("=" * 70)

    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=str, default="data/recs/candidates_val_test.parquet")
    parser.add_argument("--users", type=str, default="data/processed/users_features.parquet")
    parser.add_argument("--clusters", type=str, default="data/clustering/user_clusters.parquet")
    parser.add_argument("--products", type=str, default="data/processed/products_meta.parquet")
    parser.add_argument("--interactions", type=str, default="data/processed/interactions_split.parquet")
    parser.add_argument("--out-lgbm", type=str, default="data/recs/recs_lgbm.parquet")
    parser.add_argument("--out-final", type=str, default="data/recs/recs_output.parquet")
    parser.add_argument("--model-out", type=str, default="data/recs/lgbm_reranker.pkl")
    parser.add_argument("--fig-dir", type=str, default="report/figures")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_reranker_pipeline(
        candidates_path=args.candidates,
        users_path=args.users,
        clusters_path=args.clusters,
        products_path=args.products,
        interactions_path=args.interactions,
        output_lgbm_path=args.out_lgbm,
        output_final_path=args.out_final,
        output_model_path=args.model_out,
        fig_dir=args.fig_dir,
        top_k_output=args.top_k,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
