"""
FastAPI Backend for eCommerce Data Mining & Hybrid Recommender HTML Demo Dashboard.

Run:
    python app/server.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.error_analysis import assign_activity_bucket  # noqa: E402

DATA_DIR = ROOT / "data"
WEB_DIR = ROOT / "app" / "web"
EDA_SUMMARY_PATH = ROOT / "report" / "step1_3_eda" / "eda_summary.json"
WEEKDAY_LABELS = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}

CLUSTER_VI_LABELS: dict[int, str] = {
    -1: "Khách mới (Zero-History)",
    0: "Ghé nhanh lướt ít",
    1: "Dạo xem nhiều, chưa bỏ giỏ",
    2: "Do dự bỏ giỏ cao (~96%)",
    3: "VIP mua đều, chi tiêu cao",
}

CLUSTER_PERSONA_NOTES: dict[int, str] = {
    0: "Phiên ngắn, xem nhanh vài món rồi rời đi; tỷ lệ bỏ giỏ gần 0%.",
    1: "Dạo xem rộng nhiều sản phẩm, chưa phát sinh thói quen bỏ giỏ.",
    2: "Bỏ giỏ rất cao (~96%), cần ưu tiên gợi ý nhắc mua & combo liên quan.",
    3: "Nhóm mua đều và chi tiêu cao nhất; luật cụm & Item-CF phát huy rõ.",
}

QUICK_SHOWCASE_CASES: list[dict[str, Any]] = [
    {
        "id": "vip_513315832",
        "short_label": "VIP 513315832",
        "badge": "2/2 HIT",
        "model": "lightgbm",
        "user_id": 513315832,
        "story": "Khách VIP Cụm 3 — Item-CF & luật cụm phối hợp đẩy đúng sản phẩm tương lai lên top đầu.",
    },
    {
        "id": "vip_514703624",
        "short_label": "VIP 514703624",
        "badge": "2/2 HIT",
        "model": "lightgbm",
        "user_id": 514703624,
        "story": "Khách VIP Cụm 3 — giữ vững độ chính xác cao khi hành vi lịch sử rõ nét.",
    },
    {
        "id": "browse_514708239",
        "short_label": "Dạo xem 514708239",
        "badge": "2/2 HIT",
        "model": "lightgbm",
        "user_id": 514708239,
        "story": "Khách Cụm 1 dạo xem nhiều — hệ gợi ý vẫn bắt trúng cả 2 sản phẩm mục tiêu.",
    },
    {
        "id": "itemcf_562640691",
        "short_label": "Item-CF 562640691",
        "badge": "4/4 HIT",
        "model": "item_cf",
        "user_id": 562640691,
        "story": "Minh họa sức mạnh tín hiệu tương đồng giỏ hàng Item-CF trên khách có lịch sử rõ.",
    },
    {
        "id": "cold_513230435",
        "short_label": "Cold-Start 513230435",
        "badge": "Fallback HIT",
        "model": "lightgbm",
        "user_id": 513230435,
        "story": "Khách Zero-History (chưa có sự kiện 01–24/10) — cơ chế fallback vẫn bắt trúng 2/2 món.",
    },
    {
        "id": "miss_291107595",
        "short_label": "Error Miss 291107595",
        "badge": "0/1 MISS",
        "model": "lightgbm",
        "user_id": 291107595,
        "story": "Phân tích trường hợp đoán trượt điển hình ở nhóm khách Zero-History để giải thích giới hạn.",
    },
]

DATA_PATHS: dict[str, tuple[str, Path]] = {
    "products_meta": ("Step 1-3: products_meta", DATA_DIR / "processed" / "products_meta.parquet"),
    "users_features": ("Step 1-3: users_features", DATA_DIR / "processed" / "users_features.parquet"),
    "sessions_baskets": ("Step 1-3: sessions_baskets", DATA_DIR / "processed" / "sessions_baskets.parquet"),
    "interactions_split": ("Step 1-3: interactions_split", DATA_DIR / "processed" / "interactions_split.parquet"),
    "user_clusters": ("Step 4: user_clusters", DATA_DIR / "clustering" / "user_clusters.parquet"),
    "rules_by_cluster": ("Step 5: rules_by_cluster", DATA_DIR / "rules" / "rules_by_cluster.parquet"),
    "seq_patterns": ("Step 5: seq_patterns", DATA_DIR / "rules" / "seq_patterns_by_cluster.parquet"),
    "recs_output": ("Step 6: recs_output", DATA_DIR / "recs" / "recs_output.parquet"),
    "eval_metrics": ("Step 6: eval_metrics", DATA_DIR / "recs" / "eval_metrics.parquet"),
    "error_summary": ("Step 6: error_analysis_summary", DATA_DIR / "recs" / "error_analysis_summary.parquet"),
    "showcase_cases": ("Step 6: showcase_cases", DATA_DIR / "recs" / "showcase_cases.parquet"),
}


def _short_category(cat: str | None) -> str:
    if not cat or cat == "unknown":
        return ""
    return cat.split(".")[-1]


def _clean_str(val: Any, default: str = "unknown") -> str:
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def format_rule_items(raw_val: object, rule_level: str, prod_map: dict[int, str]) -> str:
    """Enrich item-level rule tokens with 'brand · short_category' descriptions."""
    text = str(raw_val)
    if rule_level != "item" or not prod_map:
        return text
    tokens = [t.strip() for t in text.split(",") if t.strip()]
    enriched: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            desc = prod_map.get(int(tok), "unknown")
            enriched.append(f"{tok} ({desc})")
        else:
            enriched.append(tok)
    return ", ".join(enriched)


def build_reason_badge(
    raw_explanation: str,
    cluster_id: int | None,
    obs_events: int,
    model_name: str,
) -> str:
    """Return concise UI badge while preserving honest fallback labeling for zero_history."""
    exp_lower = (raw_explanation or "").lower()
    if (cluster_id == -1 or obs_events == 0) and model_name in {"lightgbm", "hybrid", "popularity"}:
        return "Fallback (Zero-History)"
    if "luật cụm" in exp_lower or "rule=" in exp_lower:
        return "Luật cụm"
    if "item-cf" in exp_lower or "giỏ hàng" in exp_lower:
        return "Item-CF"
    if "als" in exp_lower:
        return "ALS"
    if "fallback" in exp_lower or "bán chạy" in exp_lower or "popularity" in exp_lower:
        return "Fallback"
    if "ngành hàng" in exp_lower:
        return "Khớp ngành"
    return "Hybrid"


def compute_user_metrics(topk_hits: list[bool], gt_count: int, top_k: int) -> dict[str, Any]:
    """Compute HitRate, Precision, Recall, and binary NDCG at top_k for a single user."""
    k = max(1, int(top_k))
    hits_slice = topk_hits[:k]
    hits = sum(1 for h in hits_slice if h)
    precision = hits / k
    if gt_count <= 0:
        recall = 0.0
        ndcg = 0.0
    else:
        recall = hits / gt_count
        dcg = sum(1.0 / math.log2(idx + 2) for idx, is_hit in enumerate(hits_slice) if is_hit)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(gt_count, k)))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return {
        "hits": hits,
        "gt_count": int(gt_count),
        "hit_rate": 1.0 if hits > 0 else 0.0,
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "ndcg_at_k": round(ndcg, 4),
    }


def find_activated_rules(
    rules_by_cluster: dict[int, list[dict[str, Any]]],
    seq_by_cluster: dict[int, list[dict[str, Any]]],
    cluster_id: int | None,
    obs_items: set[int],
    obs_cats: set[str],
    rec_items: set[int],
    rec_cats: set[str],
    limit: int = 40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Match FP-Growth rules (all antecedents present) and non-self-loop A->B transitions."""
    if cluster_id is None or cluster_id == -1 or not obs_items:
        return [], []

    clean_obs_cats = {c for c in obs_cats if c and c != "unknown"}
    clean_rec_cats = {c for c in rec_cats if c and c != "unknown"}
    obs_item_strs = {str(int(x)) for x in obs_items}
    rec_item_strs = {str(int(x)) for x in rec_items}

    matched_rules: list[dict[str, Any]] = []
    for row in rules_by_cluster.get(cluster_id, []):
        level = row["rule_level"]
        ants = row["_ants"]
        cons = row["_cons"]
        if not ants or not cons:
            continue

        if level == "item":
            triggered = all(a in obs_item_strs for a in ants)
            hits_topk = any(c in rec_item_strs for c in cons)
            trigger_items = [int(a) for a in ants if a.isdigit()]
            target_items = [int(c) for c in cons if c.isdigit()]
            trigger_cats: list[str] = []
            target_cats: list[str] = []
        elif level == "category":
            triggered = all(a in clean_obs_cats for a in ants)
            hits_topk = any(c in clean_rec_cats for c in cons)
            trigger_items = []
            target_items = []
            trigger_cats = list(ants)
            target_cats = list(cons)
        else:
            continue

        if triggered:
            matched_rules.append(
                {
                    "rule_id": row["rule_id"],
                    "rule_level": level,
                    "antecedents": row["antecedents"],
                    "consequents": row["consequents"],
                    "antecedents_desc": row["antecedents_desc"],
                    "consequents_desc": row["consequents_desc"],
                    "support": round(float(row["support"]), 5),
                    "confidence": round(float(row["confidence"]), 4),
                    "lift": round(float(row["lift"]), 4),
                    "hits_topk": hits_topk,
                    "trigger_items": trigger_items,
                    "target_items": target_items,
                    "trigger_cats": trigger_cats,
                    "target_cats": target_cats,
                }
            )

    matched_rules.sort(key=lambda r: (1 if r["hits_topk"] else 0, r["lift"], r["confidence"]), reverse=True)

    matched_seq: list[dict[str, Any]] = []
    for row in seq_by_cluster.get(cluster_id, []):
        src = row["source_item"]
        tgt = row["target_item"]
        if src == tgt or src not in obs_items:
            continue
        hits_topk = tgt in rec_items
        matched_seq.append(
            {
                "seq_key": f"{src}->{tgt}",
                "source_item": src,
                "target_item": tgt,
                "source_label": row.get("source_label", "unknown"),
                "target_label": row.get("target_label", "unknown"),
                "source_cat": row.get("source_cat", "unknown"),
                "target_cat": row.get("target_cat", "unknown"),
                "transition_prob": round(float(row["transition_prob"]), 4),
                "count": int(row["count"]),
                "hits_topk": hits_topk,
            }
        )

    matched_seq.sort(key=lambda s: (1 if s["hits_topk"] else 0, s["transition_prob"], s["count"]), reverse=True)
    return matched_rules[:limit], matched_seq[:limit]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


class DataStore:
    """In-memory indexed store loaded once from data/*.parquet."""

    def __init__(self, root: Path = ROOT) -> None:
        t0 = time.perf_counter()
        self.root = root
        self.data_dir = root / "data"
        self.eda_summary: dict[str, Any] | None = None
        self.contract_status: list[dict[str, Any]] = []
        self.models: list[str] = []

        self.products_dict: dict[int, dict[str, Any]] = {}
        self.prod_label_map: dict[int, str] = {}
        self.rules_by_cluster: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.seq_by_cluster: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.rules_count = 0
        self.seq_count = 0

        self.overview_payload: dict[str, Any] = {}
        self.eval_metrics_rows: list[dict[str, Any]] = []
        self.user_groups: list[str] = []
        self.k_choices: list[int] = []
        self.error_summary_rows: list[dict[str, Any]] = []
        self.showcase_cases_rows: list[dict[str, Any]] = []

        # Backtest indices (populated when parquet files exist)
        self.test_users_count = 0
        self.test_cluster_counts: dict[int, int] = {}
        self.test_profile_by_user: dict[int, dict[str, Any]] = {}
        self.test_cluster_by_user: dict[int, dict[str, Any]] = {}
        self.obs_by_user: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.gt_by_user: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.recs_by_model_user: dict[str, dict[int, list[tuple[int, int, float, bool, str]]]] = {}
        self.all_users_by_model: dict[str, list[int]] = {}
        self._hit_uid_cache: dict[tuple[str, int], set[int]] = {}

        if EDA_SUMMARY_PATH.exists():
            self.eda_summary = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))

        frames: dict[str, pl.DataFrame | None] = {}
        for key, (label, path) in DATA_PATHS.items():
            if path.exists():
                df = pl.read_parquet(path)
                frames[key] = df
                self.contract_status.append({"key": key, "label": label, "ok": True, "rows": int(df.height)})
            else:
                frames[key] = None
                self.contract_status.append({"key": key, "label": label, "ok": False, "rows": 0})

        self._build_products(frames["products_meta"])
        self._build_rules(frames["rules_by_cluster"], frames["seq_patterns"])
        self._build_clusters_meta(frames["user_clusters"])
        self._build_overview(
            products=frames["products_meta"],
            users=frames["users_features"],
            sessions=frames["sessions_baskets"],
            interactions=frames["interactions_split"],
            clusters=frames["user_clusters"],
        )
        self._build_benchmark(
            metrics=frames["eval_metrics"],
            error_summary=frames["error_summary"],
            showcase_cases=frames["showcase_cases"],
        )
        self._build_backtest_indices(
            users=frames["users_features"],
            clusters=frames["user_clusters"],
            interactions=frames["interactions_split"],
            recs=frames["recs_output"],
        )

        self.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)

    def _build_products(self, products: pl.DataFrame | None) -> None:
        if products is None:
            return
        pids = products["product_id"].to_list()
        cats = products["category_code"].to_list()
        brands = products["brand"].to_list()
        prices = products["price"].to_list()
        for pid, cat, brand, price in zip(pids, cats, brands, prices):
            p_id = int(pid)
            c_str = _clean_str(cat)
            b_str = _clean_str(brand)
            sc = _short_category(c_str)
            parts = [p for p in (b_str if b_str != "unknown" else "", sc) if p]
            label = " · ".join(parts) if parts else "unknown"
            self.products_dict[p_id] = {
                "product_id": p_id,
                "category_code": c_str,
                "short_cat": sc or "unknown",
                "brand": b_str,
                "price": round(_safe_float(price), 2),
                "label": label,
            }
            self.prod_label_map[p_id] = label

    def _build_rules(self, rules: pl.DataFrame | None, seq: pl.DataFrame | None) -> None:
        if rules is not None:
            self.rules_count = int(rules.height)
            for row in rules.iter_rows(named=True):
                cid = int(row["cluster_id"])
                level = str(row["rule_level"])
                ant_raw = str(row["antecedents"])
                con_raw = str(row["consequents"])
                ants = [x.strip() for x in ant_raw.split(",") if x.strip()]
                cons = [x.strip() for x in con_raw.split(",") if x.strip()]
                self.rules_by_cluster[cid].append(
                    {
                        "rule_id": str(row["rule_id"]),
                        "cluster_id": cid,
                        "rule_level": level,
                        "antecedents": ant_raw,
                        "consequents": con_raw,
                        "antecedents_desc": format_rule_items(ant_raw, level, self.prod_label_map),
                        "consequents_desc": format_rule_items(con_raw, level, self.prod_label_map),
                        "support": round(_safe_float(row["support"]), 6),
                        "confidence": round(_safe_float(row["confidence"]), 4),
                        "lift": round(_safe_float(row["lift"]), 4),
                        "_ants": ants,
                        "_cons": cons,
                    }
                )
            for cid in self.rules_by_cluster:
                self.rules_by_cluster[cid].sort(key=lambda r: (r["lift"], r["confidence"]), reverse=True)

        if seq is not None:
            clean_seq = seq.filter(pl.col("source_item") != pl.col("target_item"))
            self.seq_count = int(clean_seq.height)
            for row in clean_seq.iter_rows(named=True):
                cid = int(row["cluster_id"])
                src = int(row["source_item"])
                tgt = int(row["target_item"])
                s_meta = self.products_dict.get(src, {})
                t_meta = self.products_dict.get(tgt, {})
                self.seq_by_cluster[cid].append(
                    {
                        "cluster_id": cid,
                        "source_item": src,
                        "target_item": tgt,
                        "source_brand": s_meta.get("brand", "unknown"),
                        "source_cat": s_meta.get("category_code", "unknown"),
                        "source_short_cat": s_meta.get("short_cat", "unknown"),
                        "source_label": s_meta.get("label", "unknown"),
                        "target_brand": t_meta.get("brand", "unknown"),
                        "target_cat": t_meta.get("category_code", "unknown"),
                        "target_short_cat": t_meta.get("short_cat", "unknown"),
                        "target_label": t_meta.get("label", "unknown"),
                        "transition_prob": round(_safe_float(row["transition_prob"]), 4),
                        "count": int(row["count"]),
                    }
                )
            for cid in self.seq_by_cluster:
                self.seq_by_cluster[cid].sort(key=lambda s: (s["transition_prob"], s["count"]), reverse=True)

    def _build_clusters_meta(self, clusters: pl.DataFrame | None) -> None:
        if clusters is None:
            return
        test_c = clusters.filter(pl.col("split") == "test")
        self.test_users_count = int(test_c.height)
        counts = test_c.group_by("cluster_id").len().to_dicts()
        self.test_cluster_counts = {int(r["cluster_id"]): int(r["len"]) for r in counts}

    def _build_overview(
        self,
        products: pl.DataFrame | None,
        users: pl.DataFrame | None,
        sessions: pl.DataFrame | None,
        interactions: pl.DataFrame | None,
        clusters: pl.DataFrame | None,
    ) -> None:
        unique_users = int(users["user_id"].n_unique()) if users is not None else 0
        user_split_rows = int(users.height) if users is not None else 0
        train_users = int(users.filter(pl.col("split") == "train").height) if users is not None else 0
        products_count = int(products.height) if products is not None else 0
        train_sessions = (
            int(sessions.filter(pl.col("split") == "train").height)
            if sessions is not None and "split" in sessions.columns
            else 0
        )
        sessions_total = int(sessions.height) if sessions is not None else 0
        interactions_total = int(interactions.height) if interactions is not None else 0

        # Funnel sources
        stage_labels = {"view": "View", "cart": "Cart", "purchase": "Purchase"}
        eda_funnel: list[dict[str, Any]] = []
        if self.eda_summary and "funnel" in self.eda_summary:
            for item in self.eda_summary["funnel"]:
                eda_funnel.append(
                    {
                        "stage": stage_labels.get(item["event_type"], item["event_type"]),
                        "count": int(item["event_count"]),
                        "unique_users": int(item.get("unique_users", 0)),
                    }
                )

        train_funnel: list[dict[str, Any]] = []
        if products is not None:
            train_funnel = [
                {"stage": "View", "count": int(products["total_views"].sum())},
                {"stage": "Cart", "count": int(products["total_carts"].sum())},
                {"stage": "Purchase", "count": int(products["total_purchases"].sum())},
            ]

        # Top 8 categories excluding unknown
        top_categories: list[dict[str, Any]] = []
        unknown_events_excluded = 0
        if products is not None:
            p_ev = products.with_columns(
                (pl.col("total_views") + pl.col("total_carts") + pl.col("total_purchases")).alias("total_events")
            )
            unk = p_ev.filter(pl.col("category_code").is_null() | (pl.col("category_code") == "unknown"))
            unknown_events_excluded = int(unk["total_events"].sum()) if unk.height > 0 else 0
            cat_df = (
                p_ev.filter(pl.col("category_code").is_not_null() & (pl.col("category_code") != "unknown"))
                .group_by("category_code")
                .agg(pl.col("total_events").sum().alias("total_events"))
                .sort("total_events", descending=True)
                .head(8)
            )
            top_categories = [
                {"category_code": str(r["category_code"]), "total_events": int(r["total_events"])}
                for r in cat_df.to_dicts()
            ]

        # Time distribution
        by_hour: list[dict[str, Any]] = []
        by_weekday: list[dict[str, Any]] = []
        time_metric_label = "Số event (UTC)"
        if self.eda_summary and "time_distribution" in self.eda_summary:
            by_hour = [
                {"hour": int(x["hour"]), "events": int(x["len"])}
                for x in self.eda_summary["time_distribution"]["by_hour"]
            ]
            by_weekday = [
                {
                    "weekday": int(x["weekday"]),
                    "day_name": WEEKDAY_LABELS.get(int(x["weekday"]), str(x["weekday"])),
                    "events": int(x["len"]),
                }
                for x in self.eda_summary["time_distribution"]["by_weekday"]
            ]
        elif sessions is not None:
            time_metric_label = "Số phiên (UTC)"
            ts_df = sessions.select(
                pl.col("session_start").dt.hour().alias("hour"),
                pl.col("session_start").dt.weekday().alias("weekday"),
            )
            by_hour = [
                {"hour": int(r["hour"]), "events": int(r["len"])}
                for r in ts_df.group_by("hour").len().sort("hour").to_dicts()
            ]
            by_weekday = [
                {
                    "weekday": int(r["weekday"]),
                    "day_name": WEEKDAY_LABELS.get(int(r["weekday"]), str(r["weekday"])),
                    "events": int(r["len"]),
                }
                for r in ts_df.group_by("weekday").len().sort("weekday").to_dicts()
            ]

        # Session comparison
        session_comparison = self.eda_summary.get("session_comparison") if self.eda_summary else None

        # Cluster profiles (Train)
        cluster_profiles: list[dict[str, Any]] = []
        if users is not None and clusters is not None:
            tr_u = users.filter(pl.col("split") == "train")
            tr_c = clusters.filter(pl.col("split") == "train").select(
                ["user_id", "split", "cluster_id", "cluster_name"]
            )
            joined = tr_u.join(tr_c, on=["user_id", "split"], how="inner")
            prof = (
                joined.group_by(["cluster_id", "cluster_name"])
                .agg(
                    pl.len().alias("users"),
                    pl.col("recency_days").mean().alias("avg_recency_days"),
                    pl.col("frequency_sessions").mean().alias("avg_sessions"),
                    pl.col("monetary_total").mean().alias("avg_monetary"),
                    pl.col("cart_abandonment_rate").mean().alias("avg_abandon_rate"),
                )
                .sort("cluster_id")
            )
            for r in prof.to_dicts():
                cid = int(r["cluster_id"])
                cluster_profiles.append(
                    {
                        "cluster_id": cid,
                        "label_vi": CLUSTER_VI_LABELS.get(cid, str(r["cluster_name"])),
                        "cluster_name": str(r["cluster_name"]),
                        "note": CLUSTER_PERSONA_NOTES.get(cid, ""),
                        "users": int(r["users"]),
                        "test_users": int(self.test_cluster_counts.get(cid, 0)),
                        "avg_recency_days": round(_safe_float(r["avg_recency_days"]), 2),
                        "avg_sessions": round(_safe_float(r["avg_sessions"]), 2),
                        "avg_monetary": round(_safe_float(r["avg_monetary"]), 2),
                        "avg_abandon_rate": round(_safe_float(r["avg_abandon_rate"]), 4),
                        "rules_count": len(self.rules_by_cluster.get(cid, [])),
                        "seq_count": len(self.seq_by_cluster.get(cid, [])),
                    }
                )

        self.overview_payload = {
            "kpis": {
                "unique_users": unique_users,
                "user_split_rows": user_split_rows,
                "train_users": train_users,
                "test_users": self.test_users_count,
                "products": products_count,
                "train_sessions": train_sessions,
                "sessions_total": sessions_total,
                "interactions_total": interactions_total,
            },
            "funnels": {
                "eda_80k": eda_funnel,
                "train_products": train_funnel,
            },
            "top_categories": top_categories,
            "unknown_events_excluded": unknown_events_excluded,
            "time_distribution": {
                "metric_label": time_metric_label,
                "by_hour": by_hour,
                "by_weekday": by_weekday,
            },
            "session_comparison": session_comparison,
            "clusters": cluster_profiles,
            "zero_history_test_users": int(self.test_cluster_counts.get(-1, 0)),
        }

    def _build_benchmark(
        self,
        metrics: pl.DataFrame | None,
        error_summary: pl.DataFrame | None,
        showcase_cases: pl.DataFrame | None,
    ) -> None:
        if metrics is not None:
            self.eval_metrics_rows = [
                {
                    "model_name": str(r["model_name"]),
                    "metric": str(r["metric"]),
                    "user_group": str(r["user_group"]),
                    "score": round(_safe_float(r["score"]), 6),
                }
                for r in metrics.to_dicts()
            ]
            self.user_groups = sorted({r["user_group"] for r in self.eval_metrics_rows})
            self.k_choices = sorted(
                {int(r["metric"].split("@")[1]) for r in self.eval_metrics_rows if "@" in r["metric"]}
            )

        if error_summary is not None:
            self.error_summary_rows = [
                {
                    k: (round(_safe_float(v), 4) if isinstance(v, float) else v)
                    for k, v in row.items()
                }
                for row in error_summary.to_dicts()
            ]

        if showcase_cases is not None:
            self.showcase_cases_rows = [
                {
                    k: (round(_safe_float(v), 4) if isinstance(v, float) else v)
                    for k, v in row.items()
                }
                for row in showcase_cases.to_dicts()
            ]

    def _build_backtest_indices(
        self,
        users: pl.DataFrame | None,
        clusters: pl.DataFrame | None,
        interactions: pl.DataFrame | None,
        recs: pl.DataFrame | None,
    ) -> None:
        if users is not None:
            tu = users.filter(pl.col("split") == "test")
            uids = tu["user_id"].to_list()
            freqs = tu["frequency_sessions"].to_list()
            mons = tu["monetary_total"].to_list()
            recs_days = tu["recency_days"].to_list()
            views = tu["view_count"].to_list()
            carts = tu["cart_count"].to_list()
            purch = tu["purchase_count"].to_list()
            abands = tu["cart_abandonment_rate"].to_list()
            top_cats = tu["top_category"].to_list()
            for uid, freq, mon, rd, vw, ct, pr, ab, tc in zip(
                uids, freqs, mons, recs_days, views, carts, purch, abands, top_cats
            ):
                self.test_profile_by_user[int(uid)] = {
                    "user_id": int(uid),
                    "frequency_sessions": int(freq) if freq is not None else 0,
                    "monetary_total": round(_safe_float(mon), 2),
                    "recency_days": round(_safe_float(rd), 2),
                    "view_count": int(vw) if vw is not None else 0,
                    "cart_count": int(ct) if ct is not None else 0,
                    "purchase_count": int(pr) if pr is not None else 0,
                    "cart_abandonment_rate": round(_safe_float(ab), 4),
                    "top_category": _clean_str(tc),
                }

        if clusters is not None:
            tc = clusters.filter(pl.col("split") == "test")
            for uid, cid, cname, dist in zip(
                tc["user_id"].to_list(),
                tc["cluster_id"].to_list(),
                tc["cluster_name"].to_list(),
                tc["distance_to_center"].to_list(),
            ):
                c_id = int(cid)
                raw_name = _clean_str(cname)
                self.test_cluster_by_user[int(uid)] = {
                    "cluster_id": c_id,
                    "cluster_name": raw_name,
                    "label_vi": CLUSTER_VI_LABELS.get(c_id, raw_name),
                    "distance_to_center": round(_safe_float(dist), 4),
                }

        if interactions is not None:
            ti = interactions.filter(pl.col("split") == "test")
            obs_df = ti.filter(pl.col("split_part") == "observed_history").sort("last_event_time", descending=True)
            for uid, pid, score, ev_cnt, last_ts in zip(
                obs_df["user_id"].to_list(),
                obs_df["product_id"].to_list(),
                obs_df["interaction_score"].to_list(),
                obs_df["event_counts"].to_list(),
                obs_df["last_event_time"].to_list(),
            ):
                p_id = int(pid)
                meta = self.products_dict.get(p_id, {})
                self.obs_by_user[int(uid)].append(
                    {
                        "product_id": p_id,
                        "category_code": meta.get("category_code", "unknown"),
                        "short_cat": meta.get("short_cat", "unknown"),
                        "brand": meta.get("brand", "unknown"),
                        "price": meta.get("price", 0.0),
                        "interaction_score": round(_safe_float(score), 2),
                        "event_counts": int(ev_cnt) if ev_cnt is not None else 0,
                        "last_event_time": last_ts.isoformat() if last_ts is not None else "",
                    }
                )

            gt_df = ti.filter(pl.col("split_part") == "target_future").sort("interaction_score", descending=True)
            for uid, pid, score, ev_cnt, last_ts in zip(
                gt_df["user_id"].to_list(),
                gt_df["product_id"].to_list(),
                gt_df["interaction_score"].to_list(),
                gt_df["event_counts"].to_list(),
                gt_df["last_event_time"].to_list(),
            ):
                p_id = int(pid)
                meta = self.products_dict.get(p_id, {})
                self.gt_by_user[int(uid)].append(
                    {
                        "product_id": p_id,
                        "category_code": meta.get("category_code", "unknown"),
                        "short_cat": meta.get("short_cat", "unknown"),
                        "brand": meta.get("brand", "unknown"),
                        "price": meta.get("price", 0.0),
                        "interaction_score": round(_safe_float(score), 2),
                        "event_counts": int(ev_cnt) if ev_cnt is not None else 0,
                        "last_event_time": last_ts.isoformat() if last_ts is not None else "",
                    }
                )

        if recs is not None:
            sorted_recs = recs.sort(["model_name", "user_id", "rank"])
            self.models = sorted(recs["model_name"].unique().to_list())
            for m in self.models:
                self.recs_by_model_user[m] = defaultdict(list)

            for m, uid, rnk, pid, score, hit, exp in zip(
                sorted_recs["model_name"].to_list(),
                sorted_recs["user_id"].to_list(),
                sorted_recs["rank"].to_list(),
                sorted_recs["product_id"].to_list(),
                sorted_recs["final_score"].to_list(),
                sorted_recs["is_hit"].to_list(),
                sorted_recs["explanation"].to_list(),
            ):
                self.recs_by_model_user[str(m)][int(uid)].append(
                    (int(rnk), int(pid), float(score), bool(hit), str(exp) if exp is not None else "")
                )

            for m in self.models:
                self.all_users_by_model[m] = sorted(self.recs_by_model_user[m].keys())

    def _get_hit_uid_set(self, model: str, top_k: int) -> set[int]:
        key = (model, top_k)
        cached = self._hit_uid_cache.get(key)
        if cached is not None:
            return cached
        by_u = self.recs_by_model_user.get(model, {})
        hits: set[int] = set()
        for uid, items in by_u.items():
            for rnk, _, _, is_hit, _ in items:
                if rnk > top_k:
                    break
                if is_hit:
                    hits.add(uid)
                    break
        self._hit_uid_cache[key] = hits
        return hits

    def _filter_candidate_pool(self, model: str, cluster: str, only_hit: bool, top_k: int) -> list[int]:
        pool = self.all_users_by_model.get(model, [])
        if cluster != "all":
            try:
                target_cid = int(cluster)
            except ValueError:
                return []
            pool = [
                uid
                for uid in pool
                if self.test_cluster_by_user.get(uid, {}).get("cluster_id") == target_cid
            ]
        if only_hit:
            hit_set = self._get_hit_uid_set(model, top_k)
            pool = [uid for uid in pool if uid in hit_set]
        return pool

    def _format_user_recs(
        self,
        user_id: int,
        model: str,
        top_k: int,
        cluster_id: int | None,
        obs_events: int,
    ) -> tuple[list[dict[str, Any]], list[bool]]:
        raw_items = self.recs_by_model_user.get(model, {}).get(user_id, [])
        recs_list: list[dict[str, Any]] = []
        hit_flags: list[bool] = []
        for rnk, pid, score, is_hit, exp in raw_items:
            if rnk > top_k:
                break
            meta = self.products_dict.get(pid, {})
            recs_list.append(
                {
                    "rank": rnk,
                    "product_id": pid,
                    "category_code": meta.get("category_code", "unknown"),
                    "short_cat": meta.get("short_cat", "unknown"),
                    "brand": meta.get("brand", "unknown"),
                    "price": meta.get("price", 0.0),
                    "final_score": round(score, 4),
                    "is_hit": is_hit,
                    "reason_badge": build_reason_badge(exp, cluster_id, obs_events, model),
                    "raw_explanation": exp,
                    "matched_rule_ids": [],
                    "matched_seq_keys": [],
                }
            )
            hit_flags.append(is_hit)
        return recs_list, hit_flags

    def backtest_meta(self, top_k: int = 10) -> dict[str, Any]:
        quick_cases: list[dict[str, Any]] = []
        for case in QUICK_SHOWCASE_CASES:
            uid = int(case["user_id"])
            m = str(case["model"])
            if m not in self.recs_by_model_user or uid not in self.recs_by_model_user[m]:
                continue
            c_info = self.test_cluster_by_user.get(uid, {})
            cid = c_info.get("cluster_id")
            gt_list = self.gt_by_user.get(uid, [])
            obs_list = self.obs_by_user.get(uid, [])
            obs_events = sum(int(x["event_counts"]) for x in obs_list)
            _, hit_flags = self._format_user_recs(uid, m, top_k, cid, obs_events)
            metrics = compute_user_metrics(hit_flags, len(gt_list), top_k)
            quick_cases.append(
                {
                    **case,
                    "cluster_id": cid,
                    "cluster_label": c_info.get("label_vi", ""),
                    "hits": metrics["hits"],
                    "gt_count": metrics["gt_count"],
                    "ndcg_at_k": metrics["ndcg_at_k"],
                }
            )

        cluster_filters = [
            {
                "value": "all",
                "label": f"Tất cả Test Users ({self.test_users_count:,})",
                "count": self.test_users_count,
            }
        ]
        for cid in [3, 2, 1, 0, -1]:
            if cid in self.test_cluster_counts:
                cnt = self.test_cluster_counts[cid]
                cluster_filters.append(
                    {
                        "value": str(cid),
                        "label": f"Cụm {cid} — {CLUSTER_VI_LABELS.get(cid, '')} ({cnt:,})",
                        "count": cnt,
                    }
                )

        return {
            "models": self.models,
            "default_model": "lightgbm" if "lightgbm" in self.models else (self.models[0] if self.models else ""),
            "default_user_id": 513315832,
            "quick_cases": quick_cases,
            "cluster_filters": cluster_filters,
        }

    def random_user(
        self,
        model: str,
        cluster: str = "all",
        only_hit: bool = False,
        top_k: int = 10,
        exclude_uid: int | None = None,
    ) -> dict[str, Any]:
        if model not in self.recs_by_model_user:
            raise LookupError(f"Không tìm thấy mô hình '{model}'.")
        pool = self._filter_candidate_pool(model=model, cluster=cluster, only_hit=only_hit, top_k=top_k)
        if not pool:
            raise LookupError("Không có user nào khớp bộ lọc nhóm + HIT hiện tại.")
        choices = [u for u in pool if u != exclude_uid] if exclude_uid is not None and len(pool) > 1 else pool
        return {"user_id": int(random.choice(choices)), "pool_size": len(pool)}

    def backtest_user(
        self,
        user_id: int,
        model: str = "lightgbm",
        top_k: int = 10,
        compare_model: str | None = None,
    ) -> dict[str, Any]:
        if model not in self.recs_by_model_user:
            raise LookupError(f"Không tìm thấy mô hình '{model}'.")
        if user_id not in self.recs_by_model_user[model]:
            raise LookupError(f"Không tìm thấy Test User ID {user_id} trong mô hình '{model}'.")

        base_profile = self.test_profile_by_user.get(user_id, {"user_id": user_id})
        c_info = self.test_cluster_by_user.get(
            user_id,
            {"cluster_id": None, "cluster_name": "Unknown", "label_vi": "Chưa có cụm", "distance_to_center": 0.0},
        )
        cluster_id = c_info.get("cluster_id")
        obs_list = self.obs_by_user.get(user_id, [])
        gt_list = self.gt_by_user.get(user_id, [])
        obs_events = sum(int(x["event_counts"]) for x in obs_list)

        recs_list, hit_flags = self._format_user_recs(user_id, model, top_k, cluster_id, obs_events)
        metrics = compute_user_metrics(hit_flags, len(gt_list), top_k)

        obs_items_set = {int(x["product_id"]) for x in obs_list}
        obs_cats_set = {str(x["category_code"]) for x in obs_list if x["category_code"]}
        rec_items_set = {int(x["product_id"]) for x in recs_list}
        rec_cats_set = {str(x["category_code"]) for x in recs_list if x["category_code"]}

        act_rules, act_seq = find_activated_rules(
            rules_by_cluster=self.rules_by_cluster,
            seq_by_cluster=self.seq_by_cluster,
            cluster_id=cluster_id,
            obs_items=obs_items_set,
            obs_cats=obs_cats_set,
            rec_items=rec_items_set,
            rec_cats=rec_cats_set,
            limit=40,
        )

        # Link activated rules & sequences back onto each recommendation card for Trace Highlight
        for rec in recs_list:
            pid = rec["product_id"]
            cat = rec["category_code"]
            rec["matched_rule_ids"] = [
                r["rule_id"]
                for r in act_rules
                if (r["rule_level"] == "item" and pid in r["target_items"])
                or (r["rule_level"] == "category" and cat != "unknown" and cat in r["target_cats"])
            ]
            rec["matched_seq_keys"] = [s["seq_key"] for s in act_seq if s["target_item"] == pid]

        rec_rank_map = {r["product_id"]: r["rank"] for r in recs_list}
        gt_enriched = [
            {
                **g,
                "predicted": g["product_id"] in rec_rank_map,
                "predicted_rank": rec_rank_map.get(g["product_id"]),
            }
            for g in gt_list
        ]

        compare_payload: dict[str, Any] | None = None
        if compare_model and compare_model in self.recs_by_model_user and user_id in self.recs_by_model_user[compare_model]:
            cmp_recs, cmp_hits = self._format_user_recs(user_id, compare_model, top_k, cluster_id, obs_events)
            cmp_metrics = compute_user_metrics(cmp_hits, len(gt_list), top_k)
            compare_payload = {
                "model": compare_model,
                "recommendations": cmp_recs,
                "summary": cmp_metrics,
            }

        profile = {
            **base_profile,
            **c_info,
            "obs_events": obs_events,
            "obs_unique_items": len(obs_items_set),
            "activity_bucket": assign_activity_bucket(obs_events, cold_start_threshold=3),
        }

        summary = {
            **metrics,
            "n_rules": len(act_rules),
            "n_rules_hit": sum(1 for r in act_rules if r["hits_topk"]),
            "n_seq": len(act_seq),
            "n_seq_hit": sum(1 for s in act_seq if s["hits_topk"]),
        }

        return {
            "model": model,
            "top_k": top_k,
            "profile": profile,
            "summary": summary,
            "observed_history": obs_list,
            "recommendations": recs_list,
            "ground_truth": gt_enriched,
            "activated_rules": act_rules,
            "activated_seq": act_seq,
            "compare": compare_payload,
        }

    def health(self) -> dict[str, Any]:
        ready = sum(1 for item in self.contract_status if item["ok"])
        return {
            "status": "ok" if ready == len(self.contract_status) else "partial",
            "ready_count": ready,
            "total_count": len(self.contract_status),
            "load_time_ms": self.load_time_ms,
            "models": self.models,
            "test_users": self.test_users_count,
            "rules_count": self.rules_count,
            "seq_count": self.seq_count,
            "files": self.contract_status,
        }

    def overview(self) -> dict[str, Any]:
        return self.overview_payload

    def rules(self, cluster_id: int, level: str = "all", min_lift: float = 1.0, limit: int = 50) -> dict[str, Any]:
        all_c_rules = self.rules_by_cluster.get(cluster_id, [])
        filtered = [
            r
            for r in all_c_rules
            if r["lift"] >= min_lift and (level == "all" or r["rule_level"] == level)
        ]

        def _strip_internal(r: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in r.items() if not k.startswith("_")}

        table_rules = [_strip_internal(r) for r in filtered[:limit]]
        bubble_rules = [_strip_internal(r) for r in filtered[:150]]
        seq_list = self.seq_by_cluster.get(cluster_id, [])
        cluster_counts = [
            {
                "cluster_id": cid,
                "label_vi": CLUSTER_VI_LABELS.get(cid, f"Cụm {cid}"),
                "rules_count": len(self.rules_by_cluster.get(cid, [])),
                "seq_count": len(self.seq_by_cluster.get(cid, [])),
            }
            for cid in sorted(set(list(self.rules_by_cluster.keys()) + list(self.seq_by_cluster.keys())))
        ]
        max_lift = max((r["lift"] for r in all_c_rules), default=2.0)
        return {
            "cluster_id": cluster_id,
            "label_vi": CLUSTER_VI_LABELS.get(cluster_id, f"Cụm {cluster_id}"),
            "total_matching_rules": len(filtered),
            "total_seq_in_cluster": len(seq_list),
            "max_lift": round(max_lift, 2),
            "cluster_counts": cluster_counts,
            "rules": table_rules,
            "bubble_rules": bubble_rules,
            "seq_patterns": seq_list[:limit],
        }

    def benchmark(self, user_group: str = "all", k: int = 10) -> dict[str, Any]:
        suffix = f"@{k}"
        sub = [r for r in self.eval_metrics_rows if r["user_group"] == user_group and r["metric"].endswith(suffix)]
        metrics_order = [f"HitRate@{k}", f"NDCG@{k}", f"Precision@{k}", f"Recall@{k}"]
        present_metrics = [m for m in metrics_order if any(r["metric"] == m for r in sub)]
        extra_metrics = sorted({r["metric"] for r in sub if r["metric"] not in present_metrics})
        all_metrics = present_metrics + extra_metrics

        models_set = sorted({r["model_name"] for r in sub})
        matrix: dict[str, dict[str, float]] = {m: {} for m in models_set}
        for r in sub:
            matrix[r["model_name"]][r["metric"]] = r["score"]

        leaders: dict[str, dict[str, Any]] = {}
        lgbm_vs_pop: dict[str, dict[str, Any]] = {}
        for metric in all_metrics:
            scores = [(m, matrix[m][metric]) for m in models_set if metric in matrix[m]]
            if not scores:
                continue
            max_score = max(s for _, s in scores)
            tied_leaders = sorted(m for m, s in scores if abs(s - max_score) <= 1e-9)
            leaders[metric] = {
                "leader_models": tied_leaders,
                "leader_score": round(max_score, 6),
                "is_tie": len(tied_leaders) > 1,
            }
            lgbm_score = matrix.get("lightgbm", {}).get(metric)
            pop_score = matrix.get("popularity", {}).get(metric)
            if lgbm_score is not None and pop_score is not None:
                delta_abs = lgbm_score - pop_score
                delta_pct = ((delta_abs / pop_score) * 100.0) if pop_score > 0 else 0.0
                lgbm_vs_pop[metric] = {
                    "lightgbm_score": round(lgbm_score, 6),
                    "popularity_score": round(pop_score, 6),
                    "delta_abs": round(delta_abs, 6),
                    "delta_pct": round(delta_pct, 2),
                }

        return {
            "user_group": user_group,
            "k": k,
            "user_groups": self.user_groups,
            "k_choices": self.k_choices,
            "models": models_set,
            "metrics": all_metrics,
            "rows": sub,
            "matrix": [{"model_name": m, **matrix[m]} for m in models_set],
            "leaders": leaders,
            "lgbm_vs_pop": lgbm_vs_pop,
            "error_summary": self.error_summary_rows,
            "showcase_cases": self.showcase_cases_rows,
        }


store = DataStore()
app = FastAPI(title="eCom Data Mining Demo Dashboard", version="1.0.0")

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index() -> Any:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"status": "api_only", "message": "app/web/index.html chưa được tạo."})
    return FileResponse(str(index_path))


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return store.health()


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    return store.overview()


@app.get("/api/rules")
def api_rules(
    cluster_id: int = Query(default=3),
    level: str = Query(default="all"),
    min_lift: float = Query(default=1.0, ge=0.0),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    if level not in {"all", "item", "category"}:
        raise HTTPException(status_code=400, detail="Tham số level phải là all, item hoặc category.")
    return store.rules(cluster_id=cluster_id, level=level, min_lift=min_lift, limit=limit)


@app.get("/api/benchmark")
def api_benchmark(
    user_group: str = Query(default="all"),
    k: int = Query(default=10),
) -> dict[str, Any]:
    if store.user_groups and user_group not in store.user_groups:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy user_group '{user_group}'.")
    if store.k_choices and k not in store.k_choices:
        raise HTTPException(status_code=400, detail=f"Giá trị K phải thuộc {store.k_choices}.")
    return store.benchmark(user_group=user_group, k=k)


@app.get("/api/backtest/meta")
def api_backtest_meta(top_k: int = Query(default=10, ge=5, le=20)) -> dict[str, Any]:
    return store.backtest_meta(top_k=top_k)


@app.get("/api/backtest/random")
def api_backtest_random(
    model: str = Query(default="lightgbm"),
    cluster: str = Query(default="all"),
    only_hit: bool = Query(default=False),
    top_k: int = Query(default=10, ge=5, le=20),
    exclude_uid: int | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return store.random_user(
            model=model,
            cluster=cluster,
            only_hit=only_hit,
            top_k=top_k,
            exclude_uid=exclude_uid,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/backtest/user")
def api_backtest_user(
    user_id: str = Query(...),
    model: str = Query(default="lightgbm"),
    top_k: int = Query(default=10, ge=5, le=20),
    compare_model: str | None = Query(default=None),
) -> dict[str, Any]:
    raw_uid = user_id.strip()
    if not raw_uid or not raw_uid.isdigit():
        raise HTTPException(status_code=404, detail=f"User ID '{user_id}' không hợp lệ (chỉ nhập chữ số).")
    try:
        return store.backtest_user(
            user_id=int(raw_uid),
            model=model,
            top_k=top_k,
            compare_model=(compare_model.strip() if compare_model else None),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(
        f"[eCom Demo] Loaded {store.health()['ready_count']}/{store.health()['total_count']} datasets "
        f"in {store.load_time_ms} ms -> http://127.0.0.1:{port}"
    )
    uvicorn.run(app, host="127.0.0.1", port=port, reload=False)
