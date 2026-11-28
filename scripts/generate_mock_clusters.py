"""
Generate mock user_clusters.parquet based on users_features.parquet
matching DATA_CONTRACT.md:
  - user_id: int64
  - split: string
  - cluster_id: int32 (0..3)
  - cluster_name: string
  - distance_to_center: float64
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import polars as pl

CLUSTER_NAMES = {
    0: "VIP_Tech_Buyers",
    1: "Home_Shoppers",
    2: "Casual_Browsers",
    3: "Fashion_Actives",
}

def generate_mock_clusters(
    users_features_path: str = "data/processed/users_features.parquet",
    output_path: str = "data/clustering/user_clusters.parquet",
    seed: int = 42,
) -> None:
    users_path = Path(users_features_path)
    if not users_path.exists():
        raise FileNotFoundError(f"File {users_features_path} does not exist!")

    df = pl.read_parquet(users_path)
    n_users = df.height
    rng = np.random.default_rng(seed)

    # Random cluster_id in range 0..3
    cluster_ids = rng.integers(0, 4, size=n_users, dtype=np.int32)
    cluster_names = [CLUSTER_NAMES[cid] for cid in cluster_ids]
    distances = rng.uniform(0.1, 3.5, size=n_users).astype(np.float64)

    clusters_df = pl.DataFrame({
        "user_id": df["user_id"].cast(pl.Int64),
        "split": df["split"].cast(pl.String),
        "cluster_id": pl.Series(cluster_ids, dtype=pl.Int32),
        "cluster_name": pl.Series(cluster_names, dtype=pl.String),
        "distance_to_center": pl.Series(distances, dtype=pl.Float64),
    })

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clusters_df.write_parquet(out_p, compression="snappy")
    print(f"[OK] Generated mock user_clusters.parquet: {output_path} ({n_users:,} rows)")
    print(clusters_df.group_by("cluster_id", "cluster_name").count())

if __name__ == "__main__":
    generate_mock_clusters()
