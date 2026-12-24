"""Run EXP3 (Discovery: Session Co-visitation + Cat/Brand + 7d Trend) and
EXP4 (Re-engagement: EXP3 + Recent Seen Items) on the 17/7/7 session-atomic
Global Time Split.

Strict Anti-Leakage guarantees:
  - Co-visitation graph, item popularity, (cat, brand)/cat/brand tops, and
    7-day trend (2019-10-11..2019-10-17) are computed ONLY on split == 'train'
    (< 2019-10-18 00:00 UTC).
  - User histories come strictly from split_part == 'observed_history'
    (< 2019-10-18 for val, < 2019-10-25 for test).
  - LGBMRanker (3-fold GroupKFold) is trained strictly on split == 'val'
    with target labels keyed by 3-tuple (user_id, product_id, split).
  - Evaluation is performed strictly on split == 'test' (2019-10-25..31)
    across All, Warm Users, Active (>3), Zero-history, and Full vs Warm-item.
  - Does NOT overwrite core data/recs/*.parquet deliverables.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import GroupKFold


T_TRAIN_END = datetime(2019, 10, 18, 0, 0, 0, tzinfo=timezone.utc)
T_VAL_END = datetime(2019, 10, 25, 0, 0, 0, tzinfo=timezone.utc)
T_TREND_START = datetime(2019, 10, 11, 0, 0, 0, tzinfo=timezone.utc)


def build_covisit_graph(
    sessions_df: pl.DataFrame,
    window: int = 5,
    max_seq_len: int = 30,
    top_neighbors: int = 80,
) -> dict[int, list[tuple[int, float]]]:
    """Build weighted Session Co-visitation graph (a != b, zero self-loops) on Train only."""
    t0 = time.time()
    train_sess = sessions_df.filter(pl.col("split") == "train").select(
        ["item_sequence", "has_purchase"]
    )
    weights: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    for seq, has_pur in zip(
        train_sess["item_sequence"].to_list(), train_sess["has_purchase"].to_list()
    ):
        if not seq or len(seq) < 2:
            continue
        # Compress consecutive duplicates
        comp: list[int] = []
        prev = None
        for pid in seq:
            if pid != prev:
                comp.append(int(pid))
                prev = pid
        if len(comp) < 2:
            continue
        if len(comp) > max_seq_len:
            comp = comp[-max_seq_len:]
        pur_mult = 1.5 if has_pur else 1.0
        n = len(comp)
        for i in range(n):
            a = comp[i]
            upper = min(n, i + window + 1)
            for j in range(i + 1, upper):
                b = comp[j]
                if a == b:
                    continue
                w = pur_mult / (j - i)
                weights[a][b] += w
                weights[b][a] += 0.6 * w

    graph: dict[int, list[tuple[int, float]]] = {}
    for src, nbrs in weights.items():
        top = sorted(nbrs.items(), key=lambda x: x[1], reverse=True)[:top_neighbors]
        graph[src] = top

    print(
        f"[Co-visit] Built graph on Train (<18/10): {len(graph):,} nodes "
        f"in {time.time() - t0:.2f}s"
    )
    return graph


def build_train_catalog_stats(
    interactions_df: pl.DataFrame,
    products_df: pl.DataFrame,
) -> dict[str, Any]:
    """Compute item popularity, 7-day trend (11-17/10), and top lists by (cat,brand)/cat/brand."""
    train_inter = interactions_df.filter(
        (pl.col("split") == "train") & (pl.col("split_part") == "full")
    )
    pop_df = (
        train_inter.group_by("product_id")
        .agg(
            [
                pl.col("interaction_score").sum().alias("pop_score"),
                pl.col("event_counts").sum().alias("pop_events"),
            ]
        )
    )
    trend7_df = (
        train_inter.filter(pl.col("last_event_time") >= T_TREND_START)
        .group_by("product_id")
        .agg(pl.col("interaction_score").sum().alias("trend7_score"))
    )

    p_df = (
        products_df.select(
            [
                "product_id",
                "category_code",
                "brand",
                "price",
                "total_views",
                "total_carts",
                "total_purchases",
                "train_interactions",
                "item_status",
                "eligible_for_training",
            ]
        )
        .join(pop_df, on="product_id", how="left")
        .join(trend7_df, on="product_id", how="left")
        .with_columns(
            [
                pl.col("pop_score").fill_null(0.0),
                pl.col("pop_events").fill_null(0),
                pl.col("trend7_score").fill_null(0.0),
            ]
        )
        .with_columns(
            [
                pl.col("pop_score").log1p().alias("item_pop_log"),
                pl.col("trend7_score").log1p().alias("item_trend7_log"),
                (pl.col("trend7_score") / (pl.col("pop_score") + 1.0)).alias("item_trend_ratio"),
                pl.col("total_views").cast(pl.Float64).log1p().alias("views_log"),
                (pl.col("total_carts") / pl.max_horizontal(pl.col("total_views"), pl.lit(1))).alias(
                    "cart_to_view"
                ),
                (
                    pl.col("total_purchases")
                    / pl.max_horizontal(pl.col("total_carts"), pl.lit(1))
                ).alias("pur_to_cart"),
            ]
        )
    )

    # Only Train items (train_interactions >= 1, Option 3) are eligible for retrieval tops
    train_items_df = p_df.filter(pl.col("train_interactions") >= 1).sort(
        ["pop_score", "product_id"], descending=[True, False]
    )

    global_top = train_items_df["product_id"].head(100).to_list()

    # Build top-K lists per (cat, brand), cat, brand
    cb_top: dict[tuple[str, str], list[int]] = {}
    cb_rank_map: dict[tuple[str, str], dict[int, int]] = {}
    cat_top: dict[str, list[int]] = {}
    cat_rank_map: dict[str, dict[int, int]] = {}
    brand_top: dict[str, list[int]] = {}
    brand_rank_map: dict[str, dict[int, int]] = {}

    for pid, cat, br in zip(
        train_items_df["product_id"].to_list(),
        train_items_df["category_code"].to_list(),
        train_items_df["brand"].to_list(),
    ):
        pid = int(pid)
        if cat != "unknown" and br != "unknown":
            lst = cb_top.setdefault((cat, br), [])
            if len(lst) < 30:
                lst.append(pid)
                cb_rank_map.setdefault((cat, br), {})[pid] = len(lst)
        if cat != "unknown":
            lst = cat_top.setdefault(cat, [])
            if len(lst) < 40:
                lst.append(pid)
                cat_rank_map.setdefault(cat, {})[pid] = len(lst)
        if br != "unknown":
            lst = brand_top.setdefault(br, [])
            if len(lst) < 30:
                lst.append(pid)
                brand_rank_map.setdefault(br, {})[pid] = len(lst)

    prod_lookup = {}
    for r in p_df.iter_rows(named=True):
        prod_lookup[int(r["product_id"])] = (
            str(r["category_code"]),
            str(r["brand"]),
            float(r["price"]),
            float(r["item_pop_log"]),
            float(r["item_trend7_log"]),
            float(r["item_trend_ratio"]),
            float(r["views_log"]),
            float(r["cart_to_view"]),
            float(r["pur_to_cart"]),
            int(r["train_interactions"]),
        )

    return {
        "prod_lookup": prod_lookup,
        "global_top": global_top,
        "cb_top": cb_top,
        "cb_rank_map": cb_rank_map,
        "cat_top": cat_top,
        "cat_rank_map": cat_rank_map,
        "brand_top": brand_top,
        "brand_rank_map": brand_rank_map,
    }


def build_split_dataset(
    split_name: str,
    cutoff_dt: datetime,
    candidates_df: pl.DataFrame,
    interactions_df: pl.DataFrame,
    users_df: pl.DataFrame,
    clusters_df: pl.DataFrame,
    covisit_graph: dict[int, list[tuple[int, float]]],
    stats: dict[str, Any],
    *,
    allow_seen: bool,
    max_seen_cands: int = 40,
) -> tuple[pd.DataFrame, dict[int, set[int]], set[int]]:
    """Build candidate pool + feature matrix for a single split ('val' or 'test')."""
    t0 = time.time()
    prod_lookup = stats["prod_lookup"]
    cb_top = stats["cb_top"]
    cb_rank_map = stats["cb_rank_map"]
    cat_top = stats["cat_top"]
    cat_rank_map = stats["cat_rank_map"]
    brand_top = stats["brand_top"]
    brand_rank_map = stats["brand_rank_map"]

    split_inter = interactions_df.filter(pl.col("split") == split_name)
    obs_df = split_inter.filter(pl.col("split_part") == "observed_history").sort(
        ["user_id", "last_event_time"], descending=[False, True]
    )
    tgt_df = split_inter.filter(pl.col("split_part") == "target_future")

    gt_map: dict[int, set[int]] = defaultdict(set)
    for u, p in zip(tgt_df["user_id"].to_list(), tgt_df["product_id"].to_list()):
        gt_map[int(u)].add(int(p))

    # Group Stage-1 candidates per user
    s1_df = candidates_df.filter(pl.col("split") == split_name)
    s1_by_user: dict[int, list[tuple[int, int, float, float, float, float]]] = defaultdict(list)
    for r in s1_df.select(
        [
            "user_id",
            "product_id",
            "retrieval_rank",
            "item_cf_score",
            "als_score",
            "rule_boost_score",
            "hybrid_score",
        ]
    ).iter_rows():
        s1_by_user[int(r[0])].append((int(r[1]), int(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6])))

    # Group observed history per user (ordered newest -> oldest)
    obs_by_user: dict[int, list[tuple[int, float, int, float]]] = defaultdict(list)
    cutoff_ts = cutoff_dt.timestamp()
    for u, p, sc, cnt, ts in zip(
        obs_df["user_id"].to_list(),
        obs_df["product_id"].to_list(),
        obs_df["interaction_score"].to_list(),
        obs_df["event_counts"].to_list(),
        obs_df["last_event_time"].to_list(),
    ):
        hrs_ago = max(0.0, (cutoff_ts - ts.timestamp()) / 3600.0)
        obs_by_user[int(u)].append((int(p), float(sc), int(cnt), hrs_ago))

    # User features & clusters for this split
    u_meta: dict[int, tuple[float, int, float, int]] = {}
    u_sub = users_df.filter(pl.col("split") == split_name)
    for r in u_sub.select(
        ["user_id", "recency_days", "frequency_sessions", "monetary_total", "total_events"]
    ).iter_rows():
        u_meta[int(r[0])] = (float(r[1]), int(r[2]), float(r[3]), int(r[4]))

    c_map: dict[int, int] = {}
    c_sub = clusters_df.filter(pl.col("split") == split_name)
    for u, c in zip(c_sub["user_id"].to_list(), c_sub["cluster_id"].to_list()):
        c_map[int(u)] = int(c)

    all_users = sorted(gt_map.keys())
    warm_users = {u for u in all_users if u in obs_by_user}

    # Preallocate columns in Python lists for fast DataFrame construction
    cols: dict[str, list[Any]] = defaultdict(list)

    for uid in all_users:
        s1_list = s1_by_user.get(uid, [])
        s1_map = {x[0]: x[1:] for x in s1_list}
        obs_list = obs_by_user.get(uid, [])
        seen_set = {x[0] for x in obs_list}
        gt_set = gt_map[uid]

        rec_days, freq_sess, mon_tot, tot_ev = u_meta.get(uid, (0.0, 0, 0.0, 0))
        cid = c_map.get(uid, -1)

        if not obs_list:
            # Zero-history user: Stage-1 Top-50 (global popularity)
            for pid, s1_rank, cf_s, als_s, rule_s, hyb_s in s1_list:
                meta = prod_lookup.get(pid)
                if meta is None:
                    continue
                cat, br, price, pop_l, tr7_l, tr_r, v_l, c2v, p2c, tr_int = meta
                cols["user_id"].append(uid)
                cols["product_id"].append(pid)
                cols["is_hit"].append(1 if pid in gt_set else 0)
                cols["in_stage1"].append(1)
                cols["retrieval_rank"].append(s1_rank)
                cols["item_cf_score"].append(cf_s)
                cols["als_score"].append(als_s)
                cols["rule_boost_score"].append(rule_s)
                cols["hybrid_score"].append(hyb_s)
                cols["covisit_score_log"].append(0.0)
                cols["covisit_norm"].append(0.0)
                cols["covisit_rank"].append(999)
                cols["covisit_last_log"].append(0.0)
                cols["user_cb_aff"].append(0.0)
                cols["user_cat_aff"].append(0.0)
                cols["user_brand_aff"].append(0.0)
                cols["cb_rec_rank"].append(99)
                cols["cat_rec_rank"].append(99)
                cols["br_rec_rank"].append(99)
                cols["cb_pop_rank"].append(999)
                cols["cat_pop_rank"].append(999)
                cols["br_pop_rank"].append(999)
                cols["price"].append(price)
                cols["price_ratio_to_user"].append(1.0)
                cols["price_log_abs_diff"].append(0.0)
                cols["item_pop_log"].append(pop_l)
                cols["item_trend7_log"].append(tr7_l)
                cols["item_trend_ratio"].append(tr_r)
                cols["views_log"].append(v_l)
                cols["cart_to_view"].append(c2v)
                cols["pur_to_cart"].append(p2c)
                cols["obs_events"].append(0)
                cols["recency_days"].append(rec_days)
                cols["cluster_id"].append(cid)
                if allow_seen:
                    cols["is_seen"].append(0)
                    cols["seen_recency_rank"].append(999)
                    cols["seen_hrs_ago_log"].append(10.0)
                    cols["seen_score_log"].append(0.0)
                    cols["seen_events_log"].append(0.0)
            continue

        # Warm user: compute user profile from observed_history (newest first)
        tot_obs_score = sum(x[1] for x in obs_list) + 1e-6
        cb_scores: dict[tuple[str, str], float] = defaultdict(float)
        cat_scores: dict[str, float] = defaultdict(float)
        br_scores: dict[str, float] = defaultdict(float)
        cb_rec: dict[tuple[str, str], int] = {}
        cat_rec: dict[str, int] = {}
        br_rec: dict[str, int] = {}
        user_prices: list[float] = []
        seen_info: dict[int, tuple[int, float, float, int]] = {}

        for idx_o, (opid, osc, ocnt, ohrs) in enumerate(obs_list, start=1):
            seen_info[opid] = (idx_o, ohrs, osc, ocnt)
            om = prod_lookup.get(opid)
            if om is None:
                continue
            ocat, obr, oprice = om[0], om[1], om[2]
            user_prices.append(oprice)
            if ocat != "unknown" and obr != "unknown":
                cb_scores[(ocat, obr)] += osc
                if (ocat, obr) not in cb_rec:
                    cb_rec[(ocat, obr)] = len(cb_rec) + 1
            if ocat != "unknown":
                cat_scores[ocat] += osc
                if ocat not in cat_rec:
                    cat_rec[ocat] = len(cat_rec) + 1
            if obr != "unknown":
                br_scores[obr] += osc
                if obr not in br_rec:
                    br_rec[obr] = len(br_rec) + 1

        user_mean_price = float(np.mean(user_prices)) if user_prices else 100.0
        log_u_price = math.log1p(max(user_mean_price, 1.0))

        # 1. Co-visitation candidates from last 15 observed items (time-decayed)
        cov_scores: dict[int, float] = defaultdict(float)
        last_item = obs_list[0][0]
        last_nbrs = dict(covisit_graph.get(last_item, ()))

        for pos, (opid, osc, _, _) in enumerate(obs_list[:15]):
            decay = 1.0 / (1.0 + 0.35 * pos)
            item_mult = decay * math.log1p(osc)
            for nbr, w in covisit_graph.get(opid, ()):
                if not allow_seen and nbr in seen_set:
                    continue
                cov_scores[nbr] += item_mult * w

        cov_sorted = sorted(cov_scores.items(), key=lambda x: x[1], reverse=True)[:50]
        cov_rank_map = {pid: r for r, (pid, _) in enumerate(cov_sorted, start=1)}
        max_cov = cov_sorted[0][1] if cov_sorted else 1.0

        # 2. Candidate pool union: Stage-1 + Co-visit Top-50 + Top (cat,brand)/cat/brand
        pool: set[int] = {x[0] for x in s1_list}
        for pid, _ in cov_sorted:
            pool.add(pid)

        top_cbs = sorted(cb_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        for cb_key, _ in top_cbs:
            for pid in cb_top.get(cb_key, ())[:20]:
                if allow_seen or pid not in seen_set:
                    pool.add(pid)

        top_cats = sorted(cat_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        for c_key, _ in top_cats:
            for pid in cat_top.get(c_key, ())[:20]:
                if allow_seen or pid not in seen_set:
                    pool.add(pid)

        top_brs = sorted(br_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        for b_key, _ in top_brs:
            for pid in brand_top.get(b_key, ())[:15]:
                if allow_seen or pid not in seen_set:
                    pool.add(pid)

        # 3. EXP4: Add up to max_seen_cands recent/strong observed items
        if allow_seen:
            for opid, _, _, _ in obs_list[:max_seen_cands]:
                pool.add(opid)
        else:
            pool.difference_update(seen_set)

        # Populate feature rows for this user
        for pid in pool:
            meta = prod_lookup.get(pid)
            if meta is None:
                continue
            cat, br, price, pop_l, tr7_l, tr_r, v_l, c2v, p2c, tr_int = meta

            s1_info = s1_map.get(pid)
            if s1_info is not None:
                in_s1 = 1
                s1_rank, cf_s, als_s, rule_s, hyb_s = s1_info
            else:
                in_s1 = 0
                s1_rank, cf_s, als_s, rule_s, hyb_s = 999, 0.0, 0.0, 0.0, 0.0

            cv = cov_scores.get(pid, 0.0)
            cv_last = last_nbrs.get(pid, 0.0)

            cols["user_id"].append(uid)
            cols["product_id"].append(pid)
            cols["is_hit"].append(1 if pid in gt_set else 0)
            cols["in_stage1"].append(in_s1)
            cols["retrieval_rank"].append(s1_rank)
            cols["item_cf_score"].append(cf_s)
            cols["als_score"].append(als_s)
            cols["rule_boost_score"].append(rule_s)
            cols["hybrid_score"].append(hyb_s)
            cols["covisit_score_log"].append(math.log1p(cv))
            cols["covisit_norm"].append(cv / max_cov if max_cov > 0 else 0.0)
            cols["covisit_rank"].append(cov_rank_map.get(pid, 999))
            cols["covisit_last_log"].append(math.log1p(cv_last))
            cols["user_cb_aff"].append(cb_scores.get((cat, br), 0.0) / tot_obs_score)
            cols["user_cat_aff"].append(cat_scores.get(cat, 0.0) / tot_obs_score)
            cols["user_brand_aff"].append(br_scores.get(br, 0.0) / tot_obs_score)
            cols["cb_rec_rank"].append(cb_rec.get((cat, br), 99))
            cols["cat_rec_rank"].append(cat_rec.get(cat, 99))
            cols["br_rec_rank"].append(br_rec.get(br, 99))
            cols["cb_pop_rank"].append(cb_rank_map.get((cat, br), {}).get(pid, 999))
            cols["cat_pop_rank"].append(cat_rank_map.get(cat, {}).get(pid, 999))
            cols["br_pop_rank"].append(brand_rank_map.get(br, {}).get(pid, 999))
            cols["price"].append(price)
            cols["price_ratio_to_user"].append(price / max(user_mean_price, 1.0))
            cols["price_log_abs_diff"].append(abs(math.log1p(max(price, 0.0)) - log_u_price))
            cols["item_pop_log"].append(pop_l)
            cols["item_trend7_log"].append(tr7_l)
            cols["item_trend_ratio"].append(tr_r)
            cols["views_log"].append(v_l)
            cols["cart_to_view"].append(c2v)
            cols["pur_to_cart"].append(p2c)
            cols["obs_events"].append(tot_ev)
            cols["recency_days"].append(rec_days)
            cols["cluster_id"].append(cid)

            if allow_seen:
                si = seen_info.get(pid)
                if si is not None:
                    cols["is_seen"].append(1)
                    cols["seen_recency_rank"].append(si[0])
                    cols["seen_hrs_ago_log"].append(math.log1p(si[1]))
                    cols["seen_score_log"].append(math.log1p(si[2]))
                    cols["seen_events_log"].append(math.log1p(si[3]))
                else:
                    cols["is_seen"].append(0)
                    cols["seen_recency_rank"].append(999)
                    cols["seen_hrs_ago_log"].append(10.0)
                    cols["seen_score_log"].append(0.0)
                    cols["seen_events_log"].append(0.0)

    df = pd.DataFrame(cols)
    # Cast float64 to float32 for speed/RAM
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
        elif df[c].dtype == np.int64 and c not in ("user_id", "product_id"):
            df[c] = df[c].astype(np.int32)

    avg_pool = len(df) / max(len(all_users), 1)
    oracle_users = df.groupby("user_id")["is_hit"].max()
    oracle_hr = float(oracle_users.mean())
    oracle_warm = float(oracle_users.loc[oracle_users.index.isin(warm_users)].mean())
    print(
        f"[Pool {split_name} | allow_seen={allow_seen}] rows={len(df):,}, "
        f"avg_pool={avg_pool:.1f}, oracle_HR_all={oracle_hr:.4f}, "
        f"oracle_HR_warm={oracle_warm:.4f} ({time.time() - t0:.1f}s)"
    )
    return df, gt_map, warm_users


def train_and_predict_ranker(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Train 3-fold GroupKFold LGBMRanker strictly on Val and predict on Test."""
    t0 = time.time()
    val_df = val_df.sort_values(["user_id", "product_id"], kind="mergesort").reset_index(drop=True)
    X_val = val_df[feature_cols]
    y_val = val_df["is_hit"].to_numpy()
    groups = val_df["user_id"].to_numpy()

    X_test = test_df[feature_cols]
    test_preds = np.zeros(len(test_df), dtype=np.float64)
    gains = np.zeros(len(feature_cols), dtype=np.float64)

    gkf = GroupKFold(n_splits=n_splits)
    for fold, (tr_idx, es_idx) in enumerate(gkf.split(X_val, y_val, groups=groups)):
        tr_idx = np.sort(tr_idx)
        es_idx = np.sort(es_idx)
        q_tr = val_df.iloc[tr_idx].groupby("user_id", sort=False).size().to_numpy()
        q_es = val_df.iloc[es_idx].groupby("user_id", sort=False).size().to_numpy()

        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_val.iloc[tr_idx],
            y_val[tr_idx],
            group=q_tr,
            eval_set=[(X_val.iloc[es_idx], y_val[es_idx])],
            eval_group=[q_es],
            eval_at=[10, 20],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        test_preds += model.predict(X_test) / n_splits
        gains += model.booster_.feature_importance(importance_type="gain") / n_splits

    imp_df = (
        pd.DataFrame({"feature": feature_cols, "gain": np.round(gains, 2)})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    print(f"[LGBMRanker] 3-fold GroupKFold finished in {time.time() - t0:.1f}s")
    return test_preds, imp_df


def evaluate_predictions(
    test_df: pd.DataFrame,
    scores: np.ndarray,
    gt_map: dict[int, set[int]],
    warm_users: set[int],
    obs_counts: dict[int, int],
    ks: tuple[int, ...] = (10, 20),
) -> dict[str, Any]:
    """Evaluate ranked Top-K predictions across All, Warm, Active (>3), and Zero-history."""
    scored = test_df[["user_id", "product_id"]].copy()
    scored["score"] = scores
    if "is_seen" in test_df.columns:
        scored["is_seen"] = test_df["is_seen"].to_numpy()

    top20 = (
        scored.sort_values(["user_id", "score"], ascending=[True, False], kind="mergesort")
        .groupby("user_id", sort=False)
        .head(max(ks))
    )
    user_recs = top20.groupby("user_id")["product_id"].apply(list).to_dict()

    all_uids = list(gt_map.keys())
    groups = {
        "all": all_uids,
        "warm_users": [u for u in all_uids if u in warm_users],
        "active_users": [u for u in all_uids if obs_counts.get(u, 0) > 3],
        "zero_history": [u for u in all_uids if u not in warm_users],
    }

    res: dict[str, Any] = {}
    for gname, uids in groups.items():
        g_res: dict[str, float] = {"n_users": len(uids)}
        for k in ks:
            ps, rs, ndcgs, hrs = [], [], [], []
            for u in uids:
                rel = gt_map[u]
                if not rel:
                    continue
                recs = user_recs.get(u, [])[:k]
                hits = [1 if p in rel else 0 for p in recs]
                n_h = sum(hits)
                ps.append(n_h / k)
                rs.append(n_h / len(rel))
                hrs.append(1.0 if n_h > 0 else 0.0)
                dcg = sum(1.0 / math.log2(i + 2) for i, h in enumerate(hits) if h)
                idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
                ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
            g_res[f"P@{k}"] = round(float(np.mean(ps)), 4)
            g_res[f"R@{k}"] = round(float(np.mean(rs)), 4)
            g_res[f"NDCG@{k}"] = round(float(np.mean(ndcgs)), 4)
            g_res[f"HR@{k}"] = round(float(np.mean(hrs)), 4)
        res[gname] = g_res

    if "is_seen" in top20.columns:
        top10 = top20.groupby("user_id", sort=False).head(10)
        res["top10_seen_share_all"] = round(float(top10["is_seen"].mean()), 4)
        top10_w = top10[top10["user_id"].isin(warm_users)]
        res["top10_seen_share_warm"] = round(float(top10_w["is_seen"].mean()), 4)

    return res


def main() -> None:
    t_start = time.time()
    sessions_df = pl.read_parquet("data/processed/sessions_baskets.parquet")
    interactions_df = pl.read_parquet("data/processed/interactions_split.parquet")
    products_df = pl.read_parquet("data/processed/products_meta.parquet")
    users_df = pl.read_parquet("data/processed/users_features.parquet")
    clusters_df = pl.read_parquet("data/clustering/user_clusters.parquet")
    candidates_df = pl.read_parquet("data/recs/candidates_val_test.parquet")

    covisit_graph = build_covisit_graph(sessions_df)
    stats = build_train_catalog_stats(interactions_df, products_df)

    test_obs_counts = (
        interactions_df.filter(
            (pl.col("split") == "test") & (pl.col("split_part") == "observed_history")
        )
        .group_by("user_id")
        .agg(pl.col("event_counts").sum().alias("cnt"))
    )
    obs_counts_map = {
        int(r["user_id"]): int(r["cnt"]) for r in test_obs_counts.iter_rows(named=True)
    }

    base_features = [
        "in_stage1",
        "retrieval_rank",
        "item_cf_score",
        "als_score",
        "rule_boost_score",
        "hybrid_score",
        "covisit_score_log",
        "covisit_norm",
        "covisit_rank",
        "covisit_last_log",
        "user_cb_aff",
        "user_cat_aff",
        "user_brand_aff",
        "cb_rec_rank",
        "cat_rec_rank",
        "br_rec_rank",
        "cb_pop_rank",
        "cat_pop_rank",
        "br_pop_rank",
        "price",
        "price_ratio_to_user",
        "price_log_abs_diff",
        "item_pop_log",
        "item_trend7_log",
        "item_trend_ratio",
        "views_log",
        "cart_to_view",
        "pur_to_cart",
        "obs_events",
        "recency_days",
        "cluster_id",
    ]
    seen_features = [
        "is_seen",
        "seen_recency_rank",
        "seen_hrs_ago_log",
        "seen_score_log",
        "seen_events_log",
    ]

    summary: dict[str, Any] = {}

    for exp_name, allow_seen, feats in [
        ("EXP3_discovery", False, base_features),
        ("EXP4_reengagement", True, base_features + seen_features),
    ]:
        print("\n" + "=" * 72)
        print(f"RUNNING {exp_name} (allow_seen={allow_seen}, n_features={len(feats)})")
        print("=" * 72)
        val_df, _, _ = build_split_dataset(
            "val", T_TRAIN_END, candidates_df, interactions_df, users_df, clusters_df,
            covisit_graph, stats, allow_seen=allow_seen,
        )
        test_df, test_gt, test_warm = build_split_dataset(
            "test", T_VAL_END, candidates_df, interactions_df, users_df, clusters_df,
            covisit_graph, stats, allow_seen=allow_seen,
        )
        preds, imp_df = train_and_predict_ranker(val_df, test_df, feats)
        metrics = evaluate_predictions(test_df, preds, test_gt, test_warm, obs_counts_map)

        # Also check Rare-item share on Warm Users Top-10
        scored = test_df[["user_id", "product_id", "is_hit"]].copy()
        scored["score"] = preds
        top10_w = (
            scored[scored["user_id"].isin(test_warm)]
            .sort_values(["user_id", "score"], ascending=[True, False], kind="mergesort")
            .groupby("user_id", sort=False)
            .head(10)
        )
        tr_cnt_map = {k: v[9] for k, v in stats["prod_lookup"].items()}
        top10_w["tr_cnt"] = top10_w["product_id"].map(tr_cnt_map).fillna(0).astype(int)
        rare_mask = (top10_w["tr_cnt"] >= 1) & (top10_w["tr_cnt"] < 10)
        unseen_mask = top10_w["tr_cnt"] == 0
        metrics["warm_top10_rare_share_pct"] = round(float(rare_mask.mean() * 100), 2)
        metrics["warm_top10_rare_prec_pct"] = (
            round(float(top10_w.loc[rare_mask, "is_hit"].mean() * 100), 3)
            if rare_mask.any() else 0.0
        )
        metrics["warm_top10_unseen_count"] = int(unseen_mask.sum())

        summary[exp_name] = {
            "metrics": metrics,
            "top10_features": imp_df.head(10).to_dict(orient="records"),
        }
        print(f"\n[{exp_name}] Test Results:")
        for grp in ("all", "warm_users", "active_users", "zero_history"):
            m = metrics[grp]
            print(
                f"  {grp:<14} (n={m['n_users']:,}): "
                f"HR@10={m['HR@10']:.4f} | NDCG@10={m['NDCG@10']:.4f} | "
                f"P@10={m['P@10']:.4f} | R@10={m['R@10']:.4f} | HR@20={m['HR@20']:.4f}"
            )
        print(
            f"  Warm Top-10 Rare share: {metrics['warm_top10_rare_share_pct']}% "
            f"(Prec={metrics['warm_top10_rare_prec_pct']}%), Unseen={metrics['warm_top10_unseen_count']}"
        )
        if "top10_seen_share_warm" in metrics:
            print(
                f"  Top-10 Seen share: all={metrics['top10_seen_share_all']*100:.1f}%, "
                f"warm={metrics['top10_seen_share_warm']*100:.1f}%"
            )
        print("\nTop-8 Features (gain):")
        print(imp_df.head(8).to_string(index=False))

    out_path = Path("report/exp3_exp4_global_17_7_7_summary.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Saved summary to {out_path} (total time: {time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
