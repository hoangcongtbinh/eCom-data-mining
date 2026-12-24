"""
Step 6 Tier 1 & Hybrid Retrieval — TV4 (Minh Huy).

Weeks 11-14 deliverable:
- Sparse User-Item CSR matrices from `data/processed/interactions_split.parquet`
  (strictly anti-leakage: val/test inference uses only `split_part == 'observed_history'`).
- PopularityModel (cold-start fallback & baseline).
- ItemCFModel (sparse L2-normalized item-item cosine similarity).
- ALSFoldInModel (`implicit` ALS with `recalculate_user=True` fold-in).
- HybridRetriever (Item-CF + ALS + cluster-aware rule boost via `src.rule_scorer`,
  with cold-start fallback).
- Local Top-K evaluator for ALS hyperparameter tuning on `val`.
- Exporters for `data/recs/candidates_val_test.parquet` (Data Contract §2.9)
  and TV4's `data/recs/recs_output.parquet` (Data Contract §2.10).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import implicit
import numpy as np
import polars as pl
from scipy import sparse

# Make `src.*` importable both via `python -m src.cf_als_retrieval` and
# `python src/cf_als_retrieval.py` (the latter used to raise ModuleNotFoundError,
# which was silently swallowed and zeroed every rule_boost_score).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rule_scorer import score_candidates_by_rules  # noqa: E402

DEFAULT_RULES_PATH = "data/rules/rules_by_cluster.parquet"
DEFAULT_SEQ_PATH = "data/rules/seq_patterns_by_cluster.parquet"


def build_interaction_matrices(
    interactions_path: str | Path,
    min_train_interactions: int = 1,
) -> tuple[
    sparse.csr_matrix,
    dict[int, int],
    dict[int, int],
    np.ndarray,
    pl.DataFrame,
]:
    """Load interactions_split.parquet and build the Train CSR matrix + item index maps.

    Option 3 (default `min_train_interactions=1`): include 100% of items observed in
    Train (`Frequent + Rare`, excluding only `Unseen Item`s that have zero Train
    history). Spurious 1-click similarity in Item-CF is controlled via Shrinkage
    Cosine, and ALS uses L2 regularization. Passing `min_train_interactions=10`
    restricts the catalog to `eligible_for_training == True` items only.
    """
    df = pl.read_parquet(interactions_path)

    if "eligible_for_training" not in df.columns:
        raise ValueError(
            f"{interactions_path} has no 'eligible_for_training' column. "
            "Rebuild it with scripts/build_step1_3.py (current DATA_CONTRACT.md)."
        )

    train_all = df.filter(
        (pl.col("split") == "train") & (pl.col("split_part") == "full")
    )
    if min_train_interactions <= 1:
        train_df = train_all
    else:
        kept_items = (
            train_all.group_by("product_id")
            .agg(pl.col("event_counts").sum().alias("__train_ev"))
            .filter(pl.col("__train_ev") >= min_train_interactions)
            .select("product_id")
        )
        train_df = train_all.join(kept_items, on="product_id", how="inner")

    if train_df.is_empty():
        raise ValueError(
            f"No training rows found for min_train_interactions={min_train_interactions}."
        )
    print(
        f"[Catalog] min_train_interactions={min_train_interactions} -> "
        f"{train_df['product_id'].n_unique():,} / "
        f"{train_all['product_id'].n_unique():,} train items "
        f"({train_df.height:,} / {train_all.height:,} train interactions)"
    )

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
    """Build a CSR matrix of observed_history interactions for all users in `split`."""
    all_split_users = (
        df.filter(pl.col("split") == split)["user_id"].unique().sort().to_numpy()
    )
    if len(all_split_users) == 0:
        raise ValueError(f"No users found for split='{split}'.")

    obs_user_to_idx = {int(uid): idx for idx, uid in enumerate(all_split_users)}
    known_items = set(item_to_idx.keys())

    obs_df = df.filter(
        (pl.col("split") == split)
        & (pl.col("split_part") == "observed_history")
        & (pl.col("product_id").is_in(known_items))
    )

    if obs_df.is_empty():
        obs_csr = sparse.csr_matrix(
            (len(all_split_users), len(item_to_idx)), dtype=np.float32
        )
        return all_split_users, obs_csr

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
        shape=(len(all_split_users), len(item_to_idx)),
        dtype=np.float32,
    )
    obs_csr.sum_duplicates()
    return all_split_users, obs_csr


def load_ground_truth(df: pl.DataFrame, split: str) -> dict[int, set[int]]:
    """Extract target_future ground-truth product_ids per user for local evaluation."""
    gt_df = df.filter(
        (pl.col("split") == split) & (pl.col("split_part") == "target_future")
    )
    gt: dict[int, set[int]] = {}
    for uid, pid in zip(gt_df["user_id"].to_list(), gt_df["product_id"].to_list()):
        gt.setdefault(int(uid), set()).add(int(pid))
    return gt


def load_user_clusters(clusters_path: str | Path) -> dict[tuple[int, str], int]:
    """Load (user_id, split) -> cluster_id mapping if TV2's user_clusters.parquet exists."""
    path = Path(clusters_path)
    if not path.exists():
        return {}
    cdf = pl.read_parquet(path).select(["user_id", "split", "cluster_id"])
    return {
        (int(u), str(s)): int(c)
        for u, s, c in zip(
            cdf["user_id"].to_list(),
            cdf["split"].to_list(),
            cdf["cluster_id"].to_list(),
        )
    }


def safe_rule_boost(
    observed_items: list[int],
    candidate_items: list[int],
    cluster_id: int | None,
) -> dict[int, float]:
    """Call TV3's src.rule_scorer.score_candidates_by_rules.

    Returns 0.0 only when the user has no warm cluster (`cluster_id is None` or `< 0`).
    Any error raised by the rule scorer propagates instead of being swallowed, so a
    broken import or a corrupt rules file can no longer silently zero the boost.
    """
    if cluster_id is None or int(cluster_id) < 0 or not candidate_items:
        return {int(pid): 0.0 for pid in candidate_items}
    raw = score_candidates_by_rules(
        observed_items=observed_items,
        candidate_items=candidate_items,
        cluster_id=int(cluster_id),
    )
    return {int(pid): float(raw.get(int(pid), 0.0)) for pid in candidate_items}


def check_rule_inputs(user_clusters: dict[tuple[int, str], int]) -> None:
    """Warn loudly (not silently) when rule boost will be all zeros."""
    missing = [p for p in (DEFAULT_RULES_PATH, DEFAULT_SEQ_PATH) if not Path(p).exists()]
    if not user_clusters:
        print(
            "[WARNING] user_clusters.parquet not found or empty -> every "
            "rule_boost_score will be 0.0 (no cluster_id per user)."
        )
    if missing:
        print(
            f"[WARNING] Missing rule files {missing} -> rule_boost_score will be 0.0. "
            "Run `python -m src.mine_rules` (TV3) first."
        )


class PopularityModel:
    """Global popularity baseline & cold-start fallback ranked by train interaction_score."""

    def __init__(self) -> None:
        self.ranked_indices: np.ndarray = np.array([], dtype=np.int32)
        self.ranked_scores: np.ndarray = np.array([], dtype=np.float32)

    def fit(self, train_csr: sparse.csr_matrix) -> PopularityModel:
        item_pop = np.asarray(train_csr.sum(axis=0)).ravel().astype(np.float32)
        order = np.argsort(item_pop)[::-1].astype(np.int32)
        self.ranked_indices = order
        max_pop = float(item_pop[order[0]]) if len(order) > 0 and item_pop[order[0]] > 0 else 1.0
        self.ranked_scores = (item_pop[order] / max_pop).astype(np.float32)
        return self

    def recommend(
        self,
        user_row: sparse.csr_matrix,
        N: int = 10,
        filter_already_liked_items: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        liked = set(user_row.indices.tolist()) if filter_already_liked_items else set()
        if not liked:
            return self.ranked_indices[:N], self.ranked_scores[:N]
        mask = np.array([idx not in liked for idx in self.ranked_indices], dtype=bool)
        return self.ranked_indices[mask][:N], self.ranked_scores[mask][:N]


class ItemCFModel:
    """Sparse Item-based Collaborative Filtering with Shrinkage Cosine similarity.

    sim_shrunk(i, j) = (n_ij / (n_ij + shrinkage)) * cosine(i, j),
    where n_ij is the number of co-interacting users between items i and j.
    This suppresses spurious cosine=1.0 spikes on rare (1-2 click) items.
    """

    def __init__(self, shrinkage: float = 15.0) -> None:
        self.shrinkage = float(shrinkage)
        self.item_sim: sparse.csr_matrix | None = None

    def fit(self, train_csr: sparse.csr_matrix) -> ItemCFModel:
        item_user = train_csr.T.tocsr().astype(np.float32)
        norms = sparse.linalg.norm(item_user, axis=1)
        norms[norms == 0.0] = 1.0
        inv_norms = sparse.diags(1.0 / norms, format="csr", dtype=np.float32)
        item_normed = inv_norms @ item_user
        cos_sim = (item_normed @ item_normed.T).tocsr()
        cos_sim.setdiag(0.0)
        cos_sim.eliminate_zeros()

        if self.shrinkage > 0.0:
            item_user_bin = item_user.copy()
            item_user_bin.data = np.ones_like(item_user_bin.data, dtype=np.float32)
            cooc = (item_user_bin @ item_user_bin.T).tocsr()
            cooc.setdiag(0.0)
            cooc.eliminate_zeros()
            cooc.data = cooc.data / (cooc.data + np.float32(self.shrinkage))
            cos_sim = cos_sim.multiply(cooc).tocsr()
            cos_sim.eliminate_zeros()

        self.item_sim = cos_sim
        print(
            f"[Item-CF] shrinkage={self.shrinkage:.1f}, "
            f"item_sim={self.item_sim.shape}, nnz={self.item_sim.nnz:,}"
        )
        return self

    def score_all(
        self,
        user_row: sparse.csr_matrix,
        filter_already_liked_items: bool = True,
    ) -> np.ndarray:
        if self.item_sim is None:
            raise RuntimeError("ItemCFModel must be fitted before scoring.")
        if user_row.nnz == 0:
            return np.zeros(self.item_sim.shape[0], dtype=np.float32)
        scores = (user_row @ self.item_sim).toarray().ravel().astype(np.float32)
        if filter_already_liked_items and user_row.nnz > 0:
            scores[user_row.indices] = -np.inf
        return scores

    def recommend(
        self,
        user_row: sparse.csr_matrix,
        N: int = 10,
        filter_already_liked_items: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score_all(user_row, filter_already_liked_items=filter_already_liked_items)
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

    def score_items(
        self,
        user_row: sparse.csr_matrix,
        item_indices: list[int] | np.ndarray,
    ) -> np.ndarray:
        """Fold-in ALS score for an arbitrary list of items (not just the ALS Top-N).

        Uses the same fold-in user vector as `recommend_fold_in`
        (`recalculate_user`), so scores are on the same scale for every candidate,
        including items that only came from Item-CF or the popularity top-up.
        """
        item_indices = np.asarray(item_indices, dtype=np.int64)
        if item_indices.size == 0:
            return np.array([], dtype=np.float64)
        user_vec = np.asarray(self.model.recalculate_user(0, user_row)).ravel()
        item_factors = np.asarray(self.model.item_factors)
        return (item_factors[item_indices] @ user_vec).astype(np.float64)


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


class HybridRetriever:
    """Combines Item-CF, ALS Fold-in, Rule Boost, and Popularity Cold-Start Fallback."""

    def __init__(
        self,
        item_cf: ItemCFModel,
        als: ALSFoldInModel,
        popularity: PopularityModel,
        idx_to_item: np.ndarray,
        alpha: float = 0.55,
        beta: float = 0.30,
        gamma: float = 0.15,
    ) -> None:
        self.item_cf = item_cf
        self.als = als
        self.popularity = popularity
        self.idx_to_item = idx_to_item
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def retrieve_for_user(
        self,
        user_row: sparse.csr_matrix,
        cluster_id: int | None = None,
        top_n: int = 50,
    ) -> list[dict]:
        """Return up to `top_n` candidate dicts with component and hybrid scores.

        Every hybrid_score lies in [0, 1] and is min-max normalised *per user*
        over that user's own candidate list, for both warm and cold-start users,
        so the scale is consistent across the two groups.
        """
        if user_row.nnz == 0:
            pop_idx, pop_scores = self.popularity.recommend(user_row, N=top_n)
            pop_norm = _minmax_norm(np.asarray(pop_scores, dtype=np.float64))
            return [
                {
                    "product_id": int(self.idx_to_item[idx]),
                    "item_cf_score": 0.0,
                    "als_score": 0.0,
                    "rule_boost_score": 0.0,
                    "hybrid_score": float(sc),
                    "is_cold_start": True,
                }
                for idx, sc in zip(pop_idx, pop_norm)
            ]

        pool_k = min(max(top_n * 2, 100), len(self.idx_to_item))
        cf_all = self.item_cf.score_all(user_row, filter_already_liked_items=True)
        if pool_k > 0:
            cf_top = np.argpartition(cf_all, -pool_k)[-pool_k:]
            cf_idx = cf_top[np.argsort(cf_all[cf_top])[::-1]].astype(np.int32)
        else:
            cf_idx = np.array([], dtype=np.int32)
        als_idx, _ = self.als.recommend_fold_in(user_row, N=pool_k)

        cand_indices = list(dict.fromkeys(als_idx.tolist() + cf_idx.tolist()))

        # Top up with Popularity if candidate pool is smaller than top_n
        if len(cand_indices) < top_n:
            pop_idx, _ = self.popularity.recommend(user_row, N=top_n)
            seen = set(cand_indices) | set(user_row.indices.tolist())
            for idx in pop_idx.tolist():
                if idx not in seen:
                    cand_indices.append(idx)
                    seen.add(idx)
                if len(cand_indices) >= top_n:
                    break

        observed_pids = [int(self.idx_to_item[i]) for i in user_row.indices.tolist()]
        cand_pids = [int(self.idx_to_item[i]) for i in cand_indices]
        rule_map = safe_rule_boost(observed_pids, cand_pids, cluster_id)

        raw_cf = np.array(
            [max(0.0, float(cf_all[i])) if np.isfinite(cf_all[i]) else 0.0 for i in cand_indices],
            dtype=np.float64,
        )
        # Real fold-in ALS score for every candidate (no 0.0 default for CF-only items).
        raw_als = self.als.score_items(user_row, cand_indices)
        raw_rule = np.array([rule_map.get(pid, 0.0) for pid in cand_pids], dtype=np.float64)

        hybrid = (
            self.alpha * _minmax_norm(raw_als)
            + self.beta * _minmax_norm(raw_cf)
            + self.gamma * _minmax_norm(raw_rule)
        )

        order = np.argsort(hybrid)[::-1][:top_n]
        return [
            {
                "product_id": cand_pids[pos],
                "item_cf_score": float(raw_cf[pos]),
                "als_score": float(raw_als[pos]),
                "rule_boost_score": float(raw_rule[pos]),
                "hybrid_score": float(hybrid[pos]),
                "is_cold_start": False,
            }
            for pos in order
        ]


def evaluate_local_topk(
    recs_by_user: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    k: int = 10,
) -> dict[str, float]:
    """Lightweight local Top-K metrics (Recall@K, NDCG@K, HitRate@K) for val tuning."""
    recalls, ndcgs, hits = [], [], []
    for uid, gt_items in ground_truth.items():
        if not gt_items:
            continue
        preds = recs_by_user.get(uid, [])[:k]
        hit_count = sum(1 for p in preds if p in gt_items)
        hits.append(1.0 if hit_count > 0 else 0.0)
        recalls.append(hit_count / len(gt_items))

        dcg = sum(
            1.0 / np.log2(rank + 2) for rank, p in enumerate(preds) if p in gt_items
        )
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(len(gt_items), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"HitRate@{k}": float(np.mean(hits)) if hits else 0.0,
    }


def tune_als_on_val(
    train_csr: sparse.csr_matrix,
    val_users: np.ndarray,
    val_obs_csr: sparse.csr_matrix,
    idx_to_item: np.ndarray,
    val_gt: dict[int, set[int]],
    k: int = 10,
) -> tuple[int, float, int]:
    """Quick grid search for ALS (factors, regularization, iterations) on val."""
    grid = [
        (32, 0.05, 15),
        (64, 0.05, 15),
        (64, 0.10, 20),
    ]
    best_cfg = grid[0]
    best_ndcg = -1.0
    for factors, reg, iters in grid:
        als = ALSFoldInModel(factors=factors, regularization=reg, iterations=iters).fit(
            train_csr
        )
        recs = {}
        for i, uid in enumerate(val_users):
            item_idx, _ = als.recommend_fold_in(val_obs_csr[i], N=k)
            recs[int(uid)] = [int(idx_to_item[idx]) for idx in item_idx]
        metrics = evaluate_local_topk(recs, val_gt, k=k)
        ndcg = metrics[f"NDCG@{k}"]
        print(
            f"[Tune ALS] factors={factors}, reg={reg}, iter={iters} -> "
            f"NDCG@{k}={ndcg:.4f}, Recall@{k}={metrics[f'Recall@{k}']:.4f}"
        )
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            best_cfg = (factors, reg, iters)
    print(f"[Tune ALS] Best config: factors={best_cfg[0]}, reg={best_cfg[1]}, iter={best_cfg[2]}")
    return best_cfg


def export_candidates_val_test(
    retriever: HybridRetriever,
    full_df: pl.DataFrame,
    item_to_idx: dict[int, int],
    user_clusters: dict[tuple[int, str], int],
    out_path: str | Path,
    top_n: int = 50,
) -> pl.DataFrame:
    """Export Top-N candidates for val & test users matching Data Contract §2.9."""
    rows: list[dict] = []
    for split in ("val", "test"):
        users, obs_csr = build_observed_matrix(full_df, split, item_to_idx)
        for i, uid in enumerate(users):
            uid_int = int(uid)
            cands = retriever.retrieve_for_user(
                obs_csr[i], cluster_id=user_clusters.get((uid_int, split)), top_n=top_n
            )
            for rank, c in enumerate(cands, start=1):
                rows.append(
                    {
                        "user_id": uid_int,
                        "product_id": c["product_id"],
                        "split": split,
                        "retrieval_rank": rank,
                        "item_cf_score": c["item_cf_score"],
                        "als_score": c["als_score"],
                        "rule_boost_score": c["rule_boost_score"],
                        "hybrid_score": c["hybrid_score"],
                    }
                )

    schema = {
        "user_id": pl.Int64,
        "product_id": pl.Int64,
        "split": pl.String,
        "retrieval_rank": pl.Int32,
        "item_cf_score": pl.Float64,
        "als_score": pl.Float64,
        "rule_boost_score": pl.Float64,
        "hybrid_score": pl.Float64,
    }
    cand_df = pl.DataFrame(rows, schema=schema)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cand_df.write_parquet(out_path, compression="snappy")
    n_boost = cand_df.filter(pl.col("rule_boost_score") > 0).height
    print(f"[Export] Wrote {cand_df.height} rows to {out_path}")
    print(f"[Export] rule_boost_score > 0: {n_boost:,} / {cand_df.height:,} rows")
    return cand_df


def export_recs_output_tv4(
    popularity: PopularityModel,
    item_cf: ItemCFModel,
    als: ALSFoldInModel,
    retriever: HybridRetriever,
    full_df: pl.DataFrame,
    item_to_idx: dict[int, int],
    idx_to_item: np.ndarray,
    user_clusters: dict[tuple[int, str], int],
    out_path: str | Path,
    top_k: int = 20,
    hybrid_out_path: str | Path | None = None,
) -> pl.DataFrame:
    """Export TV4's Top-20 test recommendations (popularity, item_cf, als, hybrid) per §2.10.

    If `hybrid_out_path` is given, also writes the hybrid Top-K alone with its
    component scores (`recs_hybrid.parquet`, listed in docs/project_plan.md), so
    TV4's hybrid benchmark is kept even if recs_output.parquet is later rewritten.
    """
    test_users, test_obs_csr = build_observed_matrix(full_df, "test", item_to_idx)
    test_gt = load_ground_truth(full_df, "test")

    rows: list[dict] = []
    hybrid_rows: list[dict] = []
    for i, uid in enumerate(test_users):
        uid_int = int(uid)
        user_row = test_obs_csr[i]
        gt_items = test_gt.get(uid_int, set())
        cid = user_clusters.get((uid_int, "test"))

        pop_idx, pop_sc = popularity.recommend(user_row, N=top_k)
        cf_idx, cf_sc = item_cf.recommend(user_row, N=top_k)
        als_idx, als_sc = als.recommend_fold_in(user_row, N=top_k)
        hyb_cands = retriever.retrieve_for_user(user_row, cluster_id=cid, top_n=top_k)

        model_outputs = [
            ("popularity", [int(idx_to_item[x]) for x in pop_idx], pop_sc.tolist(), "Top bán chạy toàn sàn"),
            ("item_cf", [int(idx_to_item[x]) for x in cf_idx], cf_sc.tolist(), "Tương đồng hành vi Item-CF (Shrinkage)"),
            ("als", [int(idx_to_item[x]) for x in als_idx], als_sc.tolist(), "ALS Fold-in từ lịch sử trước mốc Test"),
        ]
        for model_name, pids, scores, exp in model_outputs:
            for rank, (pid, sc) in enumerate(zip(pids, scores), start=1):
                rows.append(
                    {
                        "user_id": uid_int,
                        "model_name": model_name,
                        "rank": rank,
                        "product_id": pid,
                        "final_score": float(sc) if np.isfinite(sc) else 0.0,
                        "is_hit": pid in gt_items,
                        "explanation": exp,
                    }
                )

        for rank, c in enumerate(hyb_cands, start=1):
            exp = "Cold-start fallback (Top bán chạy)" if c["is_cold_start"] else (
                f"Hybrid ALS+CF+Rule (cụm {cid})" if cid is not None else "Hybrid ALS + Item-CF"
            )
            rows.append(
                {
                    "user_id": uid_int,
                    "model_name": "hybrid",
                    "rank": rank,
                    "product_id": c["product_id"],
                    "final_score": c["hybrid_score"],
                    "is_hit": c["product_id"] in gt_items,
                    "explanation": exp,
                }
            )
            hybrid_rows.append(
                {
                    "user_id": uid_int,
                    "rank": rank,
                    "product_id": c["product_id"],
                    "cluster_id": cid,
                    "item_cf_score": c["item_cf_score"],
                    "als_score": c["als_score"],
                    "rule_boost_score": c["rule_boost_score"],
                    "hybrid_score": c["hybrid_score"],
                    "is_cold_start": c["is_cold_start"],
                    "is_hit": c["product_id"] in gt_items,
                    "explanation": exp,
                }
            )

    if hybrid_out_path is not None:
        hybrid_schema = {
            "user_id": pl.Int64,
            "rank": pl.Int32,
            "product_id": pl.Int64,
            "cluster_id": pl.Int32,
            "item_cf_score": pl.Float64,
            "als_score": pl.Float64,
            "rule_boost_score": pl.Float64,
            "hybrid_score": pl.Float64,
            "is_cold_start": pl.Boolean,
            "is_hit": pl.Boolean,
            "explanation": pl.String,
        }
        hyb_df = pl.DataFrame(hybrid_rows, schema=hybrid_schema)
        Path(hybrid_out_path).parent.mkdir(parents=True, exist_ok=True)
        hyb_df.write_parquet(hybrid_out_path, compression="snappy")
        print(f"[Export] Wrote {hyb_df.height} rows to {hybrid_out_path}")

    schema = {
        "user_id": pl.Int64,
        "model_name": pl.String,
        "rank": pl.Int32,
        "product_id": pl.Int64,
        "final_score": pl.Float64,
        "is_hit": pl.Boolean,
        "explanation": pl.String,
    }
    recs_df = pl.DataFrame(rows, schema=schema)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    recs_df.write_parquet(out_path, compression="snappy")
    print(f"[Export] Wrote {recs_df.height} rows to {out_path}")
    return recs_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6 Tier 1 & Hybrid Retrieval (TV4)")
    parser.add_argument("--interactions", type=str, default="data/processed/interactions_split.parquet")
    parser.add_argument("--clusters", type=str, default="data/clustering/user_clusters.parquet")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--beta", type=float, default=0.30)
    parser.add_argument("--gamma", type=float, default=0.15)
    parser.add_argument(
        "--min-train-interactions",
        type=int,
        default=1,
        help="Minimum Train interactions for catalog inclusion (1 = Option 3 all Train items; 10 = Frequent only)",
    )
    parser.add_argument(
        "--cf-shrinkage",
        type=float,
        default=15.0,
        help="Shrinkage lambda for Item-CF cosine similarity: n_ij / (n_ij + lambda)",
    )
    parser.add_argument("--tune", action="store_true", help="Tune ALS hyperparameters on val")
    parser.add_argument("--export", action="store_true", help="Export candidates_val_test & recs_output")
    parser.add_argument("--top-candidates", type=int, default=50)
    parser.add_argument("--top-recs", type=int, default=20)
    args = parser.parse_args()

    train_csr, _, item_to_idx, idx_to_item, full_df = build_interaction_matrices(
        args.interactions, min_train_interactions=args.min_train_interactions
    )
    obs_users, obs_csr = build_observed_matrix(full_df, args.split, item_to_idx)
    user_clusters = load_user_clusters(args.clusters)

    print(
        f"[Matrix] train_csr={train_csr.shape} (nnz={train_csr.nnz}), "
        f"{args.split}_obs_csr={obs_csr.shape} (nnz={obs_csr.nnz}), "
        f"clusters_loaded={len(user_clusters)}"
    )
    check_rule_inputs(user_clusters)

    factors, reg, iters = args.factors, args.regularization, args.iterations
    if args.tune:
        val_users, val_obs_csr = build_observed_matrix(full_df, "val", item_to_idx)
        val_gt = load_ground_truth(full_df, "val")
        factors, reg, iters = tune_als_on_val(
            train_csr, val_users, val_obs_csr, idx_to_item, val_gt, k=args.top_k
        )

    popularity = PopularityModel().fit(train_csr)
    item_cf = ItemCFModel(shrinkage=args.cf_shrinkage).fit(train_csr)
    als = ALSFoldInModel(factors=factors, regularization=reg, iterations=iters).fit(train_csr)
    retriever = HybridRetriever(
        item_cf=item_cf,
        als=als,
        popularity=popularity,
        idx_to_item=idx_to_item,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
    )

    # Anti-leakage & sanity self-checks on sample users
    n_sample = min(5, len(obs_users))
    for i in range(n_sample):
        user_row = obs_csr[i]
        observed_pids = {int(idx_to_item[idx]) for idx in user_row.indices.tolist()}
        cands = retriever.retrieve_for_user(
            user_row, cluster_id=user_clusters.get((int(obs_users[i]), args.split)), top_n=args.top_k
        )
        assert len(cands) == args.top_k
        assert not ({c["product_id"] for c in cands} & observed_pids), "Leaked observed item!"
        assert all(np.isfinite(c["hybrid_score"]) for c in cands)

    if args.export:
        export_candidates_val_test(
            retriever,
            full_df,
            item_to_idx,
            user_clusters,
            "data/recs/candidates_val_test.parquet",
            top_n=args.top_candidates,
        )
        export_recs_output_tv4(
            popularity,
            item_cf,
            als,
            retriever,
            full_df,
            item_to_idx,
            idx_to_item,
            user_clusters,
            "data/recs/recs_output.parquet",
            top_k=args.top_recs,
            hybrid_out_path="data/recs/recs_hybrid.parquet",
        )

    print("[OK] Step 6 Tier 1 & Hybrid Retrieval verified.")


if __name__ == "__main__":
    main()
