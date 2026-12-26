from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


LOG_FEATURES = [
    "recency_days",
    "frequency_sessions",
    "monetary_total",
    "total_events",
    "view_count",
    "cart_count",
    "purchase_count",
    "avg_session_duration_mins",
    "unique_items_count",
]

RAW_FEATURES = [
    "cart_abandonment_rate",
]

ALL_FEATURES = LOG_FEATURES + RAW_FEATURES

ZERO_HISTORY_CLUSTER_ID = -1
ZERO_HISTORY_CLUSTER_NAME = "Zero_History_Cold_Start"


def _get_zero_history_mask(df: pd.DataFrame) -> np.ndarray:
    mask = df["total_events"].fillna(0).astype(float).to_numpy() <= 0
    if "has_observed_history" in df.columns:
        mask = mask | (~df["has_observed_history"].fillna(True).astype(bool).to_numpy())
    if "activity_group" in df.columns:
        mask = mask | (df["activity_group"].fillna("").astype(str).to_numpy() == "zero_history")
    return mask


def preprocess_rfm_features(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    fit: bool = False,
) -> tuple[np.ndarray, pd.DataFrame, StandardScaler]:
    feat_df = pd.DataFrame(index=df.index)

    for col in LOG_FEATURES:
        vals = df[col].fillna(0.0).clip(lower=0.0).astype(float)
        feat_df[f"log_{col}"] = np.log1p(vals)

    for col in RAW_FEATURES:
        vals = df[col].fillna(0.0).clip(lower=0.0, upper=1.0).astype(float)
        feat_df[col] = vals

    if fit or scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(feat_df.values)
    else:
        X_scaled = scaler.transform(feat_df.values)

    return X_scaled, feat_df, scaler


def evaluate_k_range(
    X_train: np.ndarray,
    k_range: range = range(2, 9),
    random_state: int = 42,
) -> pd.DataFrame:
    records = []
    sample_size = min(10000, X_train.shape[0])

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km_labels = km.fit_predict(X_train)
        km_sil = float(
            silhouette_score(
                X_train, km_labels, sample_size=sample_size, random_state=random_state
            )
        )
        km_dbi = float(davies_bouldin_score(X_train, km_labels))
        km_chi = float(calinski_harabasz_score(X_train, km_labels))

        gmm = GaussianMixture(
            n_components=k, covariance_type="full", n_init=3, random_state=random_state
        )
        gmm_labels = gmm.fit_predict(X_train)
        gmm_sil = float(
            silhouette_score(
                X_train, gmm_labels, sample_size=sample_size, random_state=random_state
            )
        )
        gmm_dbi = float(davies_bouldin_score(X_train, gmm_labels))
        gmm_chi = float(calinski_harabasz_score(X_train, gmm_labels))

        ari = float(adjusted_rand_score(km_labels, gmm_labels))
        nmi = float(normalized_mutual_info_score(km_labels, gmm_labels))

        records.append(
            {
                "algorithm": "K-Means",
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": round(km_sil, 4),
                "davies_bouldin": round(km_dbi, 4),
                "calinski_harabasz": round(km_chi, 2),
                "ari_vs_gmm": round(ari, 4),
                "nmi_vs_gmm": round(nmi, 4),
            }
        )

        records.append(
            {
                "algorithm": "GMM",
                "k": k,
                "inertia": np.nan,
                "silhouette": round(gmm_sil, 4),
                "davies_bouldin": round(gmm_dbi, 4),
                "calinski_harabasz": round(gmm_chi, 2),
                "ari_vs_gmm": round(ari, 4),
                "nmi_vs_gmm": round(nmi, 4),
            }
        )

    return pd.DataFrame(records)


def evaluate_dbscan(
    X_train: np.ndarray,
    eps_values: list[float] | None = None,
    min_samples: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    if eps_values is None:
        eps_values = [1.0, 1.25, 1.5, 1.75, 2.0]

    sample_size = min(10000, X_train.shape[0])
    records = []
    for eps in eps_values:
        db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
        labels = db.fit_predict(X_train)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_ratio = float(np.mean(labels == -1))

        sil = np.nan
        dbi = np.nan
        if n_clusters >= 2:
            valid_mask = labels != -1
            if np.sum(valid_mask) > n_clusters:
                sil = float(
                    silhouette_score(
                        X_train[valid_mask],
                        labels[valid_mask],
                        sample_size=min(sample_size, int(np.sum(valid_mask))),
                        random_state=random_state,
                    )
                )
                dbi = float(davies_bouldin_score(X_train[valid_mask], labels[valid_mask]))

        records.append(
            {
                "algorithm": f"DBSCAN (eps={eps})",
                "k": n_clusters,
                "noise_ratio": round(noise_ratio, 4),
                "silhouette": round(sil, 4) if not np.isnan(sil) else np.nan,
                "davies_bouldin": round(dbi, 4) if not np.isnan(dbi) else np.nan,
            }
        )
    return pd.DataFrame(records)


def assign_cluster_names(train_df: pd.DataFrame, cluster_col: str = "cluster_id") -> dict[int, str]:
    summary = (
        train_df.groupby(cluster_col)[
            [
                "monetary_total",
                "purchase_count",
                "frequency_sessions",
                "total_events",
                "cart_count",
                "cart_abandonment_rate",
                "recency_days",
            ]
        ]
        .mean()
        .copy()
    )

    cluster_ids = list(summary.index)
    mapping: dict[int, str] = {}

    vip_score = (
        summary["monetary_total"].rank(ascending=True)
        + summary["purchase_count"].rank(ascending=True)
        + summary["frequency_sessions"].rank(ascending=True)
    )
    vip_cid = int(vip_score.idxmax())
    mapping[vip_cid] = "VIP_High_Spenders"

    remaining = [c for c in cluster_ids if c not in mapping]
    if not remaining:
        return mapping

    rem_summary = summary.loc[remaining]
    casual_score = (
        rem_summary["purchase_count"].rank(ascending=True)
        + rem_summary["total_events"].rank(ascending=True)
        + rem_summary["cart_count"].rank(ascending=True)
    )
    casual_cid = int(casual_score.idxmin())
    mapping[casual_cid] = "Casual_Window_Shoppers"

    remaining = [c for c in cluster_ids if c not in mapping]
    if not remaining:
        return mapping

    rem_summary = summary.loc[remaining]
    active_cid = int(rem_summary["monetary_total"].idxmax())
    mapping[active_cid] = "Regular_Active_Buyers"

    remaining = [c for c in cluster_ids if c not in mapping]
    persona_pool = [
        "Cart_Hesitant_Explorers",
        "At_Risk_Bargain_Hunters",
        "Occasional_Category_Browsers",
        "Emerging_Repeat_Shoppers",
    ]
    for idx, cid in enumerate(remaining):
        mapping[int(cid)] = persona_pool[idx % len(persona_pool)]

    return mapping


def compute_split_distribution(df_all: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df_all.groupby(["split", "cluster_id", "cluster_name"])["user_id"]
        .count()
        .reset_index(name="user_count")
    )
    totals = counts.groupby("split")["user_count"].transform("sum")
    counts["proportion_pct"] = (counts["user_count"] / totals * 100.0).round(2)
    return counts.sort_values(["split", "cluster_id"]).reset_index(drop=True)


def plot_clustering_diagnostics(
    k_metrics_df: pd.DataFrame,
    X_train_scaled: np.ndarray,
    train_labels: np.ndarray,
    cluster_names_map: dict[int, str],
    train_df: pd.DataFrame,
    all_df_with_clusters: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    saved_paths: dict[str, Path] = {}

    km_df = k_metrics_df[k_metrics_df["algorithm"] == "K-Means"]
    gmm_df = k_metrics_df[k_metrics_df["algorithm"] == "GMM"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(km_df["k"], km_df["inertia"], marker="o", linewidth=2, color="tab:blue", label="K-Means Inertia")
    axes[0].set_title("Elbow Method (K-Means Inertia)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()

    axes[1].plot(km_df["k"], km_df["silhouette"], marker="o", linewidth=2, label="K-Means")
    axes[1].plot(gmm_df["k"], gmm_df["silhouette"], marker="s", linewidth=2, linestyle="--", label="GMM")
    axes[1].set_title("Silhouette Score", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()

    axes[2].plot(km_df["k"], km_df["davies_bouldin"], marker="o", linewidth=2, label="K-Means")
    axes[2].plot(gmm_df["k"], gmm_df["davies_bouldin"], marker="s", linewidth=2, linestyle="--", label="GMM")
    axes[2].set_title("Davies-Bouldin Index", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("K")
    axes[2].set_ylabel("Davies-Bouldin Index")
    axes[2].legend()

    plt.tight_layout()
    p1 = fig_dir / "01_elbow_silhouette_comparison.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths["elbow_silhouette"] = p1

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_train_scaled)
    var_exp = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 6.5))
    pca_df = pd.DataFrame(
        {
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "Cluster": [f"C{cid}: {cluster_names_map[cid]}" for cid in train_labels],
        }
    )
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="Set2",
        alpha=0.75,
        s=45,
        ax=ax,
    )
    ax.set_title("PCA 2D Customer Clusters (Train Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
    ax.legend(title="Cluster Persona", loc="best")
    plt.tight_layout()
    p2 = fig_dir / "02_pca_2d_clusters.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths["pca_2d"] = p2

    radar_cols = [
        "recency_days",
        "frequency_sessions",
        "monetary_total",
        "total_events",
        "cart_count",
        "purchase_count",
        "cart_abandonment_rate",
        "unique_items_count",
    ]
    radar_labels = [
        "Recency (Days)",
        "Frequency (Sessions)",
        "Monetary ($)",
        "Total Events",
        "Cart Count",
        "Purchase Count",
        "Cart Abandon Rate",
        "Unique Items",
    ]

    prof = train_df.copy()
    prof["cluster_id"] = train_labels
    means = prof.groupby("cluster_id")[radar_cols].mean()
    norm_means = (means - means.min()) / (means.max() - means.min() + 1e-9) * 0.85 + 0.15

    angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8.5, 8.5), subplot_kw=dict(polar=True))
    colors = sns.color_palette("Set2", n_colors=len(norm_means))

    for idx, (cid, row) in enumerate(norm_means.iterrows()):
        values = row.tolist() + row.tolist()[:1]
        label = f"C{cid}: {cluster_names_map[int(cid)]}"
        ax.plot(angles, values, linewidth=2.2, label=label, color=colors[idx])
        ax.fill(angles, values, alpha=0.15, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, fontsize=10, fontweight="bold")
    ax.set_title("Normalized RFM Cluster Profile", fontsize=13, fontweight="bold", pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12))
    plt.tight_layout()
    p3 = fig_dir / "03_cluster_radar_profile.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths["radar_profile"] = p3

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    prof["Cluster Name"] = [f"C{c}: {cluster_names_map[c]}" for c in prof["cluster_id"]]
    order = sorted(prof["Cluster Name"].unique())

    sns.barplot(data=prof, x="Cluster Name", y="monetary_total", hue="Cluster Name", order=order, ax=axes[0, 0], palette="Set2", errorbar="sd", legend=False)
    axes[0, 0].set_title("Monetary Total (USD)", fontweight="bold")
    axes[0, 0].tick_params(axis="x", rotation=15)

    sns.barplot(data=prof, x="Cluster Name", y="frequency_sessions", hue="Cluster Name", order=order, ax=axes[0, 1], palette="Set2", errorbar="sd", legend=False)
    axes[0, 1].set_title("Frequency Sessions", fontweight="bold")
    axes[0, 1].tick_params(axis="x", rotation=15)

    sns.barplot(data=prof, x="Cluster Name", y="purchase_count", hue="Cluster Name", order=order, ax=axes[1, 0], palette="Set2", errorbar="sd", legend=False)
    axes[1, 0].set_title("Purchase Count", fontweight="bold")
    axes[1, 0].tick_params(axis="x", rotation=15)

    sns.barplot(data=prof, x="Cluster Name", y="cart_abandonment_rate", hue="Cluster Name", order=order, ax=axes[1, 1], palette="Set2", errorbar="sd", legend=False)
    axes[1, 1].set_title("Cart Abandonment Rate", fontweight="bold")
    axes[1, 1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    p4 = fig_dir / "04_rfm_cluster_distributions.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths["rfm_distributions"] = p4

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sil_vals = silhouette_samples(X_train_scaled, train_labels)
    y_lower = 10
    active_cids = sorted(cid for cid in cluster_names_map if cid >= 0)
    for idx, cid in enumerate(active_cids):
        ith_sil_vals = np.sort(sil_vals[train_labels == cid])
        if ith_sil_vals.size == 0:
            continue
        size_cluster_i = ith_sil_vals.shape[0]
        y_upper = y_lower + size_cluster_i
        axes[0].fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            ith_sil_vals,
            facecolor=colors[idx % len(colors)],
            edgecolor=colors[idx % len(colors)],
            alpha=0.8,
            label=f"C{cid}: {cluster_names_map[cid]}",
        )
        y_lower = y_upper + 10

    avg_sil = float(np.mean(sil_vals))
    axes[0].axvline(x=avg_sil, color="red", linestyle="--", label=f"Mean Silhouette ({avg_sil:.3f})")
    axes[0].set_title("Per-Cluster Silhouette Distribution (Train Set)", fontweight="bold")
    axes[0].set_xlabel("Silhouette Coefficient")
    axes[0].set_ylabel("Cluster Samples")
    axes[0].legend(loc="best", fontsize=9)

    warm_df_with_clusters = all_df_with_clusters[all_df_with_clusters["cluster_id"] >= 0]
    split_dist = compute_split_distribution(warm_df_with_clusters)
    split_dist["Cluster Label"] = [
        f"C{r.cluster_id}: {r.cluster_name}" for _, r in split_dist.iterrows()
    ]
    split_palette = sns.color_palette("Set2", n_colors=max(split_dist["Cluster Label"].nunique(), 1))
    sns.barplot(
        data=split_dist,
        x="split",
        y="proportion_pct",
        hue="Cluster Label",
        order=["train", "val", "test"],
        palette=split_palette,
        ax=axes[1],
    )
    axes[1].set_title("Warm-User Cluster Stability Across Train / Val / Test (%)", fontweight="bold")
    axes[1].set_xlabel("Dataset Split")
    axes[1].set_ylabel("Percentage of Users (%)")
    axes[1].legend(title="Cluster Persona", loc="best", fontsize=9)

    plt.tight_layout()
    p5 = fig_dir / "05_silhouette_and_split_stability.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths["silhouette_split_stability"] = p5

    cat_ct = pd.crosstab(
        prof["Cluster Name"],
        prof["top_category"],
        normalize="index",
    ) * 100.0
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.heatmap(
        cat_ct,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        cbar_kws={"label": "Share within Cluster (%)"},
        ax=ax,
    )
    ax.set_title("Top Product Category Preference by Cluster (%)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Top Interacted Category")
    ax.set_ylabel("Cluster Persona")
    plt.tight_layout()
    p6 = fig_dir / "06_cluster_category_heatmap.png"
    fig.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths["category_heatmap"] = p6

    return saved_paths


def run_clustering_pipeline(
    input_path: str | Path = "data/processed/users_features.parquet",
    output_parquet: str | Path = "data/clustering/user_clusters.parquet",
    output_model: str | Path = "data/clustering/clustering_model.pkl",
    fig_dir: str | Path = "report/figures",
    n_clusters: int | None = 4,
    random_state: int = 42,
) -> dict[str, Any]:
    input_path = Path(input_path)
    output_parquet = Path(output_parquet)
    output_model = Path(output_model)
    fig_dir = Path(fig_dir)

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_pl = pl.read_parquet(input_path)
    df = df_pl.to_pandas()

    zero_mask = _get_zero_history_mask(df)
    active_mask = ~zero_mask
    train_mask = (df["split"].to_numpy() == "train") & active_mask
    train_df = df[train_mask].copy().reset_index(drop=True)

    X_train_scaled, train_feat_df, scaler = preprocess_rfm_features(train_df, scaler=None, fit=True)

    k_metrics_df = evaluate_k_range(X_train_scaled, k_range=range(2, 9), random_state=random_state)
    dbscan_metrics_df = evaluate_dbscan(X_train_scaled, random_state=random_state)

    if n_clusters is None:
        km_sub = k_metrics_df[(k_metrics_df["algorithm"] == "K-Means") & (k_metrics_df["k"].between(3, 6))]
        best_k = int(km_sub.sort_values("silhouette", ascending=False).iloc[0]["k"])
    else:
        best_k = int(n_clusters)

    final_kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=random_state)
    train_labels = final_kmeans.fit_predict(X_train_scaled)

    train_df["cluster_id"] = train_labels
    cluster_names_map = assign_cluster_names(train_df, cluster_col="cluster_id")

    all_labels = np.full(len(df), ZERO_HISTORY_CLUSTER_ID, dtype=np.int32)
    distance_to_center = np.zeros(len(df), dtype=np.float64)

    if active_mask.any():
        active_df = df[active_mask].copy()
        X_active_scaled, _, _ = preprocess_rfm_features(active_df, scaler=scaler, fit=False)
        active_labels = final_kmeans.predict(X_active_scaled)
        active_transform_dists = final_kmeans.transform(X_active_scaled)
        active_dists = active_transform_dists[np.arange(len(active_labels)), active_labels]
        all_labels[active_mask] = active_labels.astype(np.int32)
        distance_to_center[active_mask] = active_dists.astype(np.float64)

    full_cluster_names_map = dict(cluster_names_map)
    if zero_mask.any():
        full_cluster_names_map[ZERO_HISTORY_CLUSTER_ID] = ZERO_HISTORY_CLUSTER_NAME

    out_pl = pl.DataFrame(
        {
            "user_id": df["user_id"].astype("int64").tolist(),
            "split": df["split"].astype(str).tolist(),
            "cluster_id": all_labels.astype("int32").tolist(),
            "cluster_name": [full_cluster_names_map[int(c)] for c in all_labels],
            "distance_to_center": np.round(distance_to_center.astype("float64"), 6).tolist(),
        },
        schema={
            "user_id": pl.Int64,
            "split": pl.String,
            "cluster_id": pl.Int32,
            "cluster_name": pl.String,
            "distance_to_center": pl.Float64,
        },
    )
    out_pl.write_parquet(output_parquet, compression="snappy")

    all_df_with_clusters = df.assign(
        cluster_id=all_labels,
        cluster_name=[full_cluster_names_map[int(c)] for c in all_labels],
        distance_to_center=distance_to_center,
    )

    plot_clustering_diagnostics(
        k_metrics_df=k_metrics_df,
        X_train_scaled=X_train_scaled,
        train_labels=train_labels,
        cluster_names_map=full_cluster_names_map,
        train_df=train_df,
        all_df_with_clusters=all_df_with_clusters,
        fig_dir=fig_dir,
    )

    train_with_clusters = all_df_with_clusters[all_df_with_clusters["split"] == "train"]
    profile_summary = (
        train_with_clusters.groupby(["cluster_id", "cluster_name"])
        .agg(
            user_count=("user_id", "count"),
            recency_days_mean=("recency_days", "mean"),
            frequency_sessions_mean=("frequency_sessions", "mean"),
            monetary_total_mean=("monetary_total", "mean"),
            total_events_mean=("total_events", "mean"),
            purchase_count_mean=("purchase_count", "mean"),
            cart_abandonment_rate_mean=("cart_abandonment_rate", "mean"),
            distance_to_center_mean=("distance_to_center", "mean"),
        )
        .reset_index()
    )

    split_distribution = compute_split_distribution(all_df_with_clusters)

    artifact = {
        "model": final_kmeans,
        "scaler": scaler,
        "feature_names": list(train_feat_df.columns),
        "best_k": best_k,
        "cluster_names_map": full_cluster_names_map,
        "zero_history_count": int(zero_mask.sum()),
        "k_metrics_df": k_metrics_df,
        "dbscan_metrics_df": dbscan_metrics_df,
        "profile_summary": profile_summary,
        "split_distribution": split_distribution,
    }
    with open(output_model, "wb") as f:
        pickle.dump(artifact, f)

    print("=" * 70)
    print(f"[OK] Step 4 Clustering completed (K = {best_k})")
    print(f"  - Parquet : {output_parquet} ({out_pl.height:,} users)")
    print(f"  - Model   : {output_model}")
    print(f"  - Figures : {fig_dir}")
    print("-" * 70)
    print(profile_summary.to_string(index=False))
    print("=" * 70)

    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/processed/users_features.parquet")
    parser.add_argument("--output", type=str, default="data/clustering/user_clusters.parquet")
    parser.add_argument("--model-out", type=str, default="data/clustering/clustering_model.pkl")
    parser.add_argument("--fig-dir", type=str, default="report/figures")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    k_val = None if args.k <= 0 else args.k
    run_clustering_pipeline(
        input_path=args.input,
        output_parquet=args.output,
        output_model=args.model_out,
        fig_dir=args.fig_dir,
        n_clusters=k_val,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
