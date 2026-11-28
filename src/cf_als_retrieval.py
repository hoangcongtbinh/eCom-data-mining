"""
Week 1 (Tuần 11) — TV4 (Minh Huy): Item-CF & ALS Fold-in Retrieval Scaffold.

Builds sparse User-Item interaction matrices from `data/processed/interactions_split.parquet`
following `docs/DATA_CONTRACT.md` (strictly anti-leakage: val/test inference uses only
`split_part == 'observed_history'`), trains Item-based CF (cosine similarity) and
`implicit` ALS with fold-in (`recalculate_user=True`), and verifies recommendations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import implicit
import numpy as np
import polars as pl
from scipy import sparse


def build_interaction_matrices(
    interactions_path: str | Path,
) -> tuple[
    sparse.csr_matrix,
    dict[int, int],
    dict[int, int],
    np.ndarray,
    pl.DataFrame,
]:
    """Load interactions_split.parquet and build the Train CSR matrix + item index maps."""
    df = pl.read_parquet(interactions_path)

    train_df = df.filter(
        (pl.col("split") == "train") & (pl.col("split_part") == "full")
    )
    if train_df.is_empty():
        raise ValueError("No training rows found (split='train', split_part='full').")

    train_users = train_df["user_id"].unique().sort().to_numpy()
    train_items = train_df["product_id"].unique().sort().to_numpy()

    user_to_idx = {int(uid): idx for idx, uid in enumerate(train_users)}
    item_to_idx = {int(pid): idx for idx, pid in enumerate(train_items)}
    idx_to_item = train_items

    rows = np.fromiter(
        (user_to_idx[int(u)] for u in train_df["user_id"].to_list()),
        dtype=np.int32,
        count=train_df.height,
    )
    cols = np.fromiter(
        (item_to_idx[int(p)] for p in train_df["product_id"].to_list()),
        dtype=np.int32,
        count=train_df.height,
    )
    scores = train_df["interaction_score"].to_numpy().astype(np.float32)

    train_csr = sparse.csr_matrix(
        (scores, (rows, cols)),
        shape=(len(train_users), len(train_items)),
        dtype=np.float32,
    )
    train_csr.sum_duplicates()

    return train_csr, user_to_idx, item_to_idx, idx_to_item, df


def build_observed_matrix(
    df: pl.DataFrame,
    split: str,
    item_to_idx: dict[int, int],
) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Build a CSR matrix of observed_history interactions for val/test users."""
    obs_df = df.filter(
        (pl.col("split") == split) & (pl.col("split_part") == "observed_history")
    )
    # Only keep items known to the training vocabulary
    known_items = set(item_to_idx.keys())
    obs_df = obs_df.filter(pl.col("product_id").is_in(known_items))

    if obs_df.is_empty():
        raise ValueError(f"No observed_history rows with known items for split='{split}'.")

    obs_users = obs_df["user_id"].unique().sort().to_numpy()
    obs_user_to_idx = {int(uid): idx for idx, uid in enumerate(obs_users)}

    rows = np.fromiter(
        (obs_user_to_idx[int(u)] for u in obs_df["user_id"].to_list()),
        dtype=np.int32,
        count=obs_df.height,
    )
    cols = np.fromiter(
        (item_to_idx[int(p)] for p in obs_df["product_id"].to_list()),
        dtype=np.int32,
        count=obs_df.height,
    )
    scores = obs_df["interaction_score"].to_numpy().astype(np.float32)

    obs_csr = sparse.csr_matrix(
        (scores, (rows, cols)),
        shape=(len(obs_users), len(item_to_idx)),
        dtype=np.float32,
    )
    obs_csr.sum_duplicates()

    return obs_users, obs_csr


class ItemCFModel:
    """Sparse Item-based Collaborative Filtering using L2-normalized cosine similarity."""

    def __init__(self) -> None:
        self.item_sim: sparse.csr_matrix | None = None

    def fit(self, train_csr: sparse.csr_matrix) -> ItemCFModel:
        # Column-normalize item vectors (items as rows in item_user)
        item_user = train_csr.T.tocsr().astype(np.float32)
        norms = sparse.linalg.norm(item_user, axis=1)
        norms[norms == 0.0] = 1.0
        inv_norms = sparse.diags(1.0 / norms, format="csr", dtype=np.float32)
        item_normed = inv_norms @ item_user
        self.item_sim = (item_normed @ item_normed.T).tocsr()
        self.item_sim.setdiag(0.0)
        self.item_sim.eliminate_zeros()
        return self

    def recommend(
        self,
        user_row: sparse.csr_matrix,
        N: int = 10,
        filter_already_liked_items: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.item_sim is None:
            raise RuntimeError("ItemCFModel must be fitted before calling recommend().")

        scores = (user_row @ self.item_sim).toarray().ravel()
        if filter_already_liked_items and user_row.nnz > 0:
            scores[user_row.indices] = -np.inf

        k = min(N, scores.shape[0])
        if k == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return top_idx.astype(np.int32), scores[top_idx].astype(np.float32)


class ALSFoldInModel:
    """Wrapper around implicit.als.AlternatingLeastSquares supporting fold-in inference."""

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 15,
        random_state: int = 42,
    ) -> None:
        self.model = implicit.als.AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=random_state,
        )

    def fit(self, train_csr: sparse.csr_matrix) -> ALSFoldInModel:
        self.model.fit(train_csr, show_progress=False)
        return self

    def recommend_fold_in(
        self,
        user_row: sparse.csr_matrix,
        N: int = 10,
        filter_already_liked_items: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        item_ids, scores = self.model.recommend(
            userid=0,
            user_items=user_row,
            N=N,
            filter_already_liked_items=filter_already_liked_items,
            recalculate_user=True,
        )
        return np.asarray(item_ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1 Item-CF & ALS Fold-in Scaffold")
    parser.add_argument(
        "--interactions",
        type=str,
        default="data/processed/interactions_split.parquet",
        help="Path to interactions_split.parquet",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Evaluation split for fold-in test",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations")
    parser.add_argument("--factors", type=int, default=64, help="ALS latent factors")
    parser.add_argument("--iterations", type=int, default=15, help="ALS iterations")
    args = parser.parse_args()

    train_csr, _, item_to_idx, idx_to_item, full_df = build_interaction_matrices(
        args.interactions
    )
    obs_users, obs_csr = build_observed_matrix(full_df, args.split, item_to_idx)

    print(
        f"[Matrix] train_csr={train_csr.shape} (nnz={train_csr.nnz}), "
        f"{args.split}_obs_csr={obs_csr.shape} (nnz={obs_csr.nnz})"
    )

    item_cf = ItemCFModel().fit(train_csr)
    als = ALSFoldInModel(factors=args.factors, iterations=args.iterations).fit(train_csr)

    valid_items = set(item_to_idx.keys())
    n_sample = min(5, len(obs_users))
    for i in range(n_sample):
        uid = int(obs_users[i])
        user_row = obs_csr[i]
        observed_indices = set(user_row.indices.tolist())

        cf_idx, cf_scores = item_cf.recommend(user_row, N=args.top_k)
        als_idx, als_scores = als.recommend_fold_in(user_row, N=args.top_k)

        assert len(cf_idx) == args.top_k, f"Expected {args.top_k} CF recs, got {len(cf_idx)}"
        assert len(als_idx) == args.top_k, f"Expected {args.top_k} ALS recs, got {len(als_idx)}"
        assert not (set(cf_idx.tolist()) & observed_indices), "CF leaked observed items!"
        assert not (set(als_idx.tolist()) & observed_indices), "ALS leaked observed items!"
        assert np.all(np.isfinite(cf_scores)), "Non-finite CF scores!"
        assert np.all(np.isfinite(als_scores)), "Non-finite ALS scores!"

        cf_pids = [int(idx_to_item[idx]) for idx in cf_idx]
        als_pids = [int(idx_to_item[idx]) for idx in als_idx]
        assert all(p in valid_items for p in cf_pids)
        assert all(p in valid_items for p in als_pids)

        if i == 0:
            print(f"[Sample user_id={uid}]")
            print(f"  Item-CF Top-{args.top_k}: {cf_pids[:5]} ... scores={np.round(cf_scores[:3], 4)}")
            print(f"  ALS     Top-{args.top_k}: {als_pids[:5]} ... scores={np.round(als_scores[:3], 4)}")

    print(f"[OK] Verified Item-CF and ALS Fold-in on {n_sample} '{args.split}' users.")


if __name__ == "__main__":
    main()
