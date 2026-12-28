from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.server import app, compute_user_metrics, find_activated_rules, store  # noqa: E402

client = TestClient(app)


def test_health_reports_all_contract_files() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["ready_count"] == 11
    assert body["total_count"] == 11
    assert body["test_users"] == 27069
    assert body["rules_count"] == 1261
    assert body["seq_count"] == 2927
    assert sorted(body["models"]) == ["als", "hybrid", "item_cf", "lightgbm", "popularity"]
    assert body["load_time_ms"] >= 0


def test_overview_counts_and_unknown_exclusion() -> None:
    res = client.get("/api/overview")
    assert res.status_code == 200
    body = res.json()
    assert body["kpis"]["unique_users"] > 0
    assert body["kpis"]["products"] == 74675
    assert body["kpis"]["train_sessions"] > 0
    assert body["kpis"]["interactions_total"] == 999931

    top_cats = body["top_categories"]
    assert len(top_cats) == 8
    assert all(c["category_code"] != "unknown" for c in top_cats)
    assert body["unknown_events_excluded"] > 0

    cluster_ids = [c["cluster_id"] for c in body["clusters"]]
    assert cluster_ids == [0, 1, 2, 3]
    by_cid = {c["cluster_id"]: c for c in body["clusters"]}
    assert by_cid[0]["label_vi"] == "Ghé nhanh lướt ít"
    assert by_cid[2]["label_vi"] == "Do dự bỏ giỏ cao (~96%)"


def test_rules_filters_and_enrichment() -> None:
    res = client.get("/api/rules?cluster_id=3&level=all&min_lift=1.2&limit=50")
    assert res.status_code == 200
    body = res.json()
    assert body["cluster_id"] == 3
    assert len(body["rules"]) > 0
    assert len(body["rules"]) <= 50
    for r in body["rules"]:
        assert r["cluster_id"] == 3
        assert r["lift"] >= 1.2
        if r["rule_level"] == "item":
            assert r["antecedents_desc"]
            assert r["consequents_desc"]
    assert all(s["source_item"] != s["target_item"] for s in body["seq_patterns"])


def test_benchmark_dynamic_leaders_and_honest_delta() -> None:
    res_all = client.get("/api/benchmark?user_group=all&k=10")
    assert res_all.status_code == 200
    b_all = res_all.json()
    assert b_all["leaders"]["Recall@10"]["leader_models"] == ["popularity"]
    assert b_all["lgbm_vs_pop"]["Recall@10"]["delta_pct"] < 0
    assert b_all["leaders"]["NDCG@10"]["leader_models"] == ["lightgbm"]
    assert b_all["lgbm_vs_pop"]["NDCG@10"]["delta_pct"] > 0
    assert len(b_all["error_summary"]) == 25
    assert len(b_all["showcase_cases"]) == 20

    res_zh = client.get("/api/benchmark?user_group=zero_history&k=10")
    assert res_zh.status_code == 200
    b_zh = res_zh.json()
    assert b_zh["leaders"]["HitRate@10"]["is_tie"] is True
    assert sorted(b_zh["leaders"]["HitRate@10"]["leader_models"]) == [
        "hybrid",
        "lightgbm",
        "popularity",
    ]
    assert b_zh["lgbm_vs_pop"]["HitRate@10"]["delta_pct"] == 0.0


def test_multi_antecedent_rule_requires_all_left_items() -> None:
    fake_rules = {
        3: [
            {
                "rule_id": "R_TEST_MULTI",
                "cluster_id": 3,
                "rule_level": "item",
                "antecedents": "101, 102",
                "consequents": "201",
                "antecedents_desc": "101 (a), 102 (b)",
                "consequents_desc": "201 (c)",
                "support": 0.05,
                "confidence": 0.6,
                "lift": 3.2,
                "_ants": ["101", "102"],
                "_cons": ["201"],
            }
        ]
    }
    act_partial, _ = find_activated_rules(
        rules_by_cluster=fake_rules,
        seq_by_cluster={},
        cluster_id=3,
        obs_items={101},
        obs_cats=set(),
        rec_items={201},
        rec_cats=set(),
    )
    assert act_partial == []

    act_full, _ = find_activated_rules(
        rules_by_cluster=fake_rules,
        seq_by_cluster={},
        cluster_id=3,
        obs_items={101, 102},
        obs_cats=set(),
        rec_items={201},
        rec_cats=set(),
    )
    assert len(act_full) == 1
    assert act_full[0]["hits_topk"] is True
    assert act_full[0]["trigger_items"] == [101, 102]
    assert act_full[0]["target_items"] == [201]


def test_backtest_meta_enriches_quick_cases() -> None:
    res = client.get("/api/backtest/meta")
    assert res.status_code == 200
    body = res.json()
    assert len(body["quick_cases"]) == 6
    assert sorted(body["models"]) == ["als", "hybrid", "item_cf", "lightgbm", "popularity"]
    for qc in body["quick_cases"]:
        assert "user_id" in qc
        assert "model" in qc
        assert "short_label" in qc
        assert "story" in qc
        assert "cluster_id" in qc
        assert "hits" in qc
        assert "gt_count" in qc
        assert "ndcg_at_k" in qc
    filter_ids = [f["value"] for f in body["cluster_filters"]]
    assert filter_ids == ["all", "3", "2", "1", "0", "-1"]


def test_backtest_user_vip_with_trace_and_battle() -> None:
    res = client.get("/api/backtest/user?user_id=513315832&model=lightgbm&top_k=10&compare_model=popularity")
    assert res.status_code == 200
    body = res.json()
    assert body["profile"]["user_id"] == 513315832
    assert body["profile"]["cluster_id"] == 3
    assert len(body["recommendations"]) == 10
    assert body["summary"]["hits"] == 2
    assert body["summary"]["gt_count"] == 2
    assert len(body["ground_truth"]) == 2
    for rec in body["recommendations"]:
        assert "reason_badge" in rec
        assert "raw_explanation" in rec
        assert isinstance(rec["matched_rule_ids"], list)
        assert isinstance(rec["matched_seq_keys"], list)
    assert body["compare"] is not None
    assert body["compare"]["model"] == "popularity"
    assert len(body["compare"]["recommendations"]) == 10
    assert "ndcg_at_k" in body["compare"]["summary"]


def test_backtest_user_zero_history_fallback_badge() -> None:
    res = client.get("/api/backtest/user?user_id=513230435&model=lightgbm&top_k=10")
    assert res.status_code == 200
    body = res.json()
    assert body["profile"]["cluster_id"] == -1
    assert body["observed_history"] == []
    assert body["activated_rules"] == []
    assert body["activated_seq"] == []
    assert len(body["recommendations"]) == 10
    for rec in body["recommendations"]:
        assert rec["reason_badge"] == "Fallback (Zero-History)"
        assert rec["raw_explanation"]


def test_backtest_user_invalid_returns_404() -> None:
    res_missing = client.get("/api/backtest/user?user_id=999999999999&model=lightgbm&top_k=10")
    assert res_missing.status_code == 404
    assert "Không tìm thấy" in res_missing.json()["detail"]

    res_nonnum = client.get("/api/backtest/user?user_id=abc&model=lightgbm&top_k=10")
    assert res_nonnum.status_code == 404
    assert "không hợp lệ" in res_nonnum.json()["detail"]


def test_random_user_filters_and_empty_pool() -> None:
    res = client.get("/api/backtest/random?model=lightgbm&cluster=3&only_hit=true&top_k=10")
    assert res.status_code == 200
    body = res.json()
    uid = body["user_id"]
    assert body["pool_size"] > 0
    u_res = client.get(f"/api/backtest/user?user_id={uid}&model=lightgbm&top_k=10")
    assert u_res.status_code == 200
    u_body = u_res.json()
    assert u_body["profile"]["cluster_id"] == 3
    assert u_body["summary"]["hits"] >= 1

    res_empty = client.get("/api/backtest/random?model=lightgbm&cluster=99&only_hit=true&top_k=10")
    assert res_empty.status_code == 404
    assert "Không có user" in res_empty.json()["detail"]


def test_compute_user_metrics_zero_gt() -> None:
    m = compute_user_metrics([False, True, False], gt_count=0, top_k=10)
    assert m["recall_at_k"] == 0.0
    assert m["ndcg_at_k"] == 0.0
    assert m["hit_rate"] == 1.0
    assert m["hits"] == 1
