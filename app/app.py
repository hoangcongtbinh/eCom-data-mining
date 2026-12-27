"""
Step 7 — Streamlit Backtesting & Analytics Dashboard (Final)
eCommerce Data Mining & Hybrid Recommender System

Run:
    streamlit run app/app.py
"""

from __future__ import annotations

import html
import json
import random
import time
from pathlib import Path

import altair as alt
import pandas as pd
import polars as pl
import streamlit as st


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EDA_SUMMARY_PATH = ROOT / "report" / "step1_3_eda" / "eda_summary.json"
WEEKDAY_LABELS = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}

# Nhãn hành vi chuẩn tiếng Việt đối chiếu theo Slide 6 & số liệu RFM/abandon thực tế.
# Giữ nguyên cột `cluster_name` gốc từ Parquet để bảo toàn DATA_CONTRACT.md.
CLUSTER_VI_LABELS = {
    -1: "Khách mới (Zero-History)",
    0: "Ghé nhanh lướt ít",
    1: "Dạo xem nhiều, chưa bỏ giỏ",
    2: "Do dự bỏ giỏ cao (~96%)",
    3: "VIP mua đều, chi tiêu cao",
}

# Các Case Study tiêu biểu để mở nhanh ở Tab 4 (mặc định: VIP 513315832 — Slide 14).
QUICK_SHOWCASE_CASES = [
    ("⭐ Slide 14 — VIP 513315832 (lightgbm, Cụm 3, 2/2 HIT)", "lightgbm", 513315832),
    ("💎 VIP 514703624 (lightgbm, Cụm 3, 2/2 HIT)", "lightgbm", 514703624),
    ("👀 Dạo xem 514708239 (lightgbm, Cụm 1, 2/2 HIT)", "lightgbm", 514708239),
    ("🏆 Item-CF 562640691 (item_cf, 4/4 HIT)", "item_cf", 562640691),
    ("🆕 Cold-Start 513230435 (lightgbm, Cụm -1, 2/2 HIT Fallback)", "lightgbm", 513230435),
    ("⚠️ Error Miss 291107595 (lightgbm, Cụm -1, 0/1 MISS)", "lightgbm", 291107595),
    ("— Tự chọn thủ công —", None, None),
]

PATHS = {
    "products_meta": DATA_DIR / "processed" / "products_meta.parquet",
    "users_features": DATA_DIR / "processed" / "users_features.parquet",
    "sessions_baskets": DATA_DIR / "processed" / "sessions_baskets.parquet",
    "interactions_split": DATA_DIR / "processed" / "interactions_split.parquet",
    "user_clusters": DATA_DIR / "clustering" / "user_clusters.parquet",
    "rules_by_cluster": DATA_DIR / "rules" / "rules_by_cluster.parquet",
    "seq_patterns": DATA_DIR / "rules" / "seq_patterns_by_cluster.parquet",
    "recs_output": DATA_DIR / "recs" / "recs_output.parquet",
    "eval_metrics": DATA_DIR / "recs" / "eval_metrics.parquet",
    "error_summary": DATA_DIR / "recs" / "error_analysis_summary.parquet",
    "showcase_cases": DATA_DIR / "recs" / "showcase_cases.parquet",
}


st.set_page_config(
    page_title="Demo Khai phá dữ liệu",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_parquet_if_exists(path_str: str) -> pd.DataFrame | None:
    """Đọc Parquet chỉ-đọc với cache_resource để tránh copy lại 2.7M dòng mỗi lần click."""
    path = Path(path_str)
    if not path.exists():
        return None
    return pl.read_parquet(path).to_pandas()


@st.cache_resource(show_spinner=False)
def build_product_label_map(_products: pd.DataFrame | None) -> dict[int, str]:
    """Tạo từ điển product_id -> 'brand · ngành_ngắn' để giải nghĩa luật FP-Growth."""
    if _products is None or _products.empty:
        return {}
    label_map: dict[int, str] = {}
    for row in _products[["product_id", "brand", "category_code"]].itertuples(index=False):
        pid = int(row.product_id)
        brand = str(row.brand) if pd.notna(row.brand) else ""
        cat = str(row.category_code) if pd.notna(row.category_code) else ""
        short_cat = cat.split(".")[-1] if cat and cat != "unknown" else ""
        parts = [p for p in (brand if brand and brand != "unknown" else "", short_cat) if p]
        label_map[pid] = " · ".join(parts) if parts else "unknown"
    return label_map


def format_rule_items(raw_val: object, rule_level: str, prod_map: dict[int, str]) -> str:
    """Diễn giải danh sách mã sản phẩm (kể cả luật nhiều vế) sang brand · ngành."""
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


@st.cache_resource(show_spinner=False)
def get_recs_index(_recs: pd.DataFrame) -> tuple[list[str], dict[str, pd.DataFrame], dict[str, list[int]]]:
    """Tạo chỉ mục recs theo model_name một lần duy nhất để đổi user/model tức thì."""
    models = sorted(_recs["model_name"].unique().tolist())
    by_model: dict[str, pd.DataFrame] = {}
    all_users: dict[str, list[int]] = {}
    for m in models:
        sub = _recs[_recs["model_name"] == m]
        by_model[m] = sub
        all_users[m] = sorted(sub["user_id"].unique().tolist())
    return models, by_model, all_users


@st.cache_resource(show_spinner=False)
def get_test_cluster_map(_clusters: pd.DataFrame | None) -> dict[int, int]:
    """Ánh xạ user_id -> cluster_id trên tập test để lọc Random User theo nhóm."""
    if _clusters is None or _clusters.empty:
        return {}
    tc = _clusters[_clusters["split"] == "test"]
    return {int(u): int(c) for u, c in zip(tc["user_id"], tc["cluster_id"])}


@st.cache_resource(show_spinner=False)
def get_test_slice(_interactions: pd.DataFrame) -> pd.DataFrame:
    """Lọc sẵn tập test (341k dòng thay vì 999k) cho Tab 4."""
    return _interactions[_interactions["split"] == "test"]


@st.cache_resource(show_spinner=False)
def get_hit_uid_set(_model_recs: pd.DataFrame, model_name: str, top_k: int) -> set[int]:
    """Cache tập user có ít nhất 1 HIT theo (model_name, top_k) để bấm Random tức thì."""
    return set(
        _model_recs.loc[(_model_recs["is_hit"]) & (_model_recs["rank"] <= top_k), "user_id"].unique().tolist()
    )


def filter_candidate_pool(
    all_users: list[int],
    model_recs: pd.DataFrame,
    model_name: str,
    cluster_map: dict[int, int],
    cluster_filter: int | str | None,
    only_hit: bool,
    top_k: int,
) -> list[int]:
    """Lọc bể user để Random theo cụm và điều kiện có ít nhất 1 HIT ở Top-K."""
    pool = all_users
    if cluster_filter not in (None, "all") and cluster_map:
        target_cid = int(cluster_filter)
        pool = [u for u in pool if cluster_map.get(u) == target_cid]
    if only_hit:
        hit_set = get_hit_uid_set(model_recs, model_name, top_k)
        pool = [u for u in pool if u in hit_set]
    return pool


def render_kpi_card(label: str, value: str, subtext: str = "") -> str:
    """Thẻ KPI HTML gọn, không bị cắt chữ (...) và tự đồng bộ chiều cao trong grid."""
    safe_label = html.escape(label)
    # Chèn <wbr> sau dấu chấm để ngành hàng dạng 'electronics.smartphone' xuống dòng gọn thay vì cắt giữa từ.
    safe_value = html.escape(value).replace(".", ".<wbr>")
    sub_html = (
        f'<div class="kpi-sub">{html.escape(subtext)}</div>'
        if subtext
        else '<div class="kpi-sub"></div>'
    )
    return (
        '<div class="kpi-card">'
        f'<div><div class="kpi-label">{safe_label}</div>'
        f'<div class="kpi-value">{safe_value}</div></div>'
        f"{sub_html}</div>"
    )


def render_kpi_grid(cards: list[tuple[str, str, str]]) -> str:
    """Render 4 thẻ KPI trên cùng một CSS Grid để luôn cao bằng nhau tuyệt đối."""
    inner = "".join(render_kpi_card(lbl, val, sub) for lbl, val, sub in cards)
    return f'<div class="kpi-grid">{inner}</div>'


@st.cache_data(show_spinner=False)
def load_json_if_exists(path_str: str) -> dict | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_datasets() -> tuple[dict[str, pd.DataFrame | None], float]:
    t0 = time.perf_counter()
    data = {name: load_parquet_if_exists(str(p)) for name, p in PATHS.items()}
    elapsed = time.perf_counter() - t0
    return data, elapsed


def find_activated_rules(
    rules_df: pd.DataFrame | None,
    seq_df: pd.DataFrame | None,
    cluster_id: int | None,
    obs_items: set[int],
    obs_cats: set[str],
    rec_items: set[int],
    rec_cats: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Tìm các luật FP-Growth và chuỗi chuyển tiếp tuần tự được kích hoạt
    bởi lịch sử quan sát (01–24/10, observed_history) của user trong đúng cụm của họ.
    Luật nhiều vế trái chỉ được tính kích hoạt khi TẤT CẢ vế trái đều xuất hiện.
    """
    empty_rules = pd.DataFrame(
        columns=["rule_id", "rule_level", "antecedents", "consequents", "support", "confidence", "lift", "match_status"]
    )
    empty_seq = pd.DataFrame(
        columns=["source_item", "target_item", "transition_prob", "count", "match_status"]
    )
    if cluster_id is None or not obs_items:
        return empty_rules, empty_seq, 0

    clean_obs_cats = {c for c in obs_cats if c and c != "unknown"}
    clean_rec_cats = {c for c in rec_cats if c and c != "unknown"}
    obs_item_strs = {str(int(x)) for x in obs_items}
    rec_item_strs = {str(int(x)) for x in rec_items}

    matched_rules: list[dict] = []
    if rules_df is not None and not rules_df.empty:
        c_rules = rules_df[rules_df["cluster_id"] == cluster_id]
        for row in c_rules.itertuples(index=False):
            level = str(row.rule_level)
            ants = [x.strip() for x in str(row.antecedents).split(",") if x.strip()]
            cons = [x.strip() for x in str(row.consequents).split(",") if x.strip()]
            if not ants or not cons:
                continue

            if level == "item":
                triggered = all(a in obs_item_strs for a in ants)
                hits_topk = any(c in rec_item_strs for c in cons)
            elif level == "category":
                triggered = all(a in clean_obs_cats for a in ants)
                hits_topk = any(c in clean_rec_cats for c in cons)
            else:
                continue

            if triggered:
                matched_rules.append(
                    {
                        "rule_id": row.rule_id,
                        "rule_level": level,
                        "antecedents": row.antecedents,
                        "consequents": row.consequents,
                        "support": round(float(row.support), 5),
                        "confidence": round(float(row.confidence), 4),
                        "lift": round(float(row.lift), 4),
                        "match_status": "🎯 Khớp Top-K" if hits_topk else "Kích hoạt từ lịch sử",
                        "_hits": 1 if hits_topk else 0,
                    }
                )

    if matched_rules:
        act_rules = (
            pd.DataFrame(matched_rules)
            .sort_values(["_hits", "lift", "confidence"], ascending=[False, False, False])
            .drop(columns=["_hits"])
            .reset_index(drop=True)
        )
    else:
        act_rules = empty_rules

    self_loop_count = 0
    if seq_df is not None and not seq_df.empty:
        c_seq = seq_df[(seq_df["cluster_id"] == cluster_id) & (seq_df["source_item"].isin(obs_items))].copy()
        self_loop_mask = c_seq["source_item"] == c_seq["target_item"]
        self_loop_count = int(self_loop_mask.sum())
        c_seq = c_seq[~self_loop_mask]
        if not c_seq.empty:
            c_seq["_hits"] = c_seq["target_item"].isin(rec_items).astype(int)
            c_seq["match_status"] = c_seq["_hits"].map({1: "🎯 Khớp Top-K", 0: "Kích hoạt từ lịch sử"})
            act_seq = (
                c_seq.sort_values(["_hits", "transition_prob", "count"], ascending=[False, False, False])[
                    ["source_item", "target_item", "transition_prob", "count", "match_status"]
                ]
                .reset_index(drop=True)
            )
        else:
            act_seq = empty_seq
    else:
        act_seq = empty_seq

    return act_rules, act_seq, self_loop_count


def render_sidebar(data: dict[str, pd.DataFrame | None], load_time: float) -> int:
    st.sidebar.title("eCom RecSys Dashboard")
    st.sidebar.caption(f"Data load time: **{load_time:.3f}s**")

    top_k = st.sidebar.slider("Top-K gợi ý (Tab 4)", min_value=5, max_value=20, value=10, step=1)

    st.sidebar.subheader("Trạng thái Data Contract")
    labels = {
        "products_meta": "Step 1-3: products_meta",
        "users_features": "Step 1-3: users_features",
        "sessions_baskets": "Step 1-3: sessions_baskets",
        "interactions_split": "Step 1-3: interactions_split",
        "user_clusters": "Step 4: user_clusters",
        "rules_by_cluster": "Step 5: rules_by_cluster",
        "seq_patterns": "Step 5: seq_patterns",
        "recs_output": "Step 6: recs_output",
        "eval_metrics": "Step 6: eval_metrics",
        "error_summary": "Step 6: error_analysis_summary",
        "showcase_cases": "Step 6: showcase_cases",
    }
    for key, label in labels.items():
        ok = data[key] is not None
        icon = "✅" if ok else "⏳"
        st.sidebar.markdown(f"{icon} `{label}`")

    if st.sidebar.button("Làm mới Cache"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    return top_k


def render_tab1_overview_and_clusters(data: dict[str, pd.DataFrame | None]) -> None:
    st.header("Tab 1: Tổng quan Dữ liệu & Chân dung Cụm Khách hàng")

    products = data["products_meta"]
    users = data["users_features"]
    sessions = data["sessions_baskets"]
    interactions = data["interactions_split"]
    clusters = data["user_clusters"]

    if products is None or users is None or sessions is None or interactions is None:
        st.error("Thiếu dữ liệu `data/processed/*.parquet`. Hãy chạy ETL hoặc `python scripts/generate_mock_data.py`.")
        return

    eda_summary = load_json_if_exists(str(EDA_SUMMARY_PATH))
    train_sessions_cnt = int((sessions["split"] == "train").sum()) if "split" in sessions.columns else len(sessions)
    train_users_cnt = int((users["split"] == "train").sum()) if "split" in users.columns else users["user_id"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Tổng Users (duy nhất)",
        f"{users['user_id'].nunique():,}",
        help=f"Tổng dòng user-split: {len(users):,} (Train: {train_users_cnt:,}, Val/Test có user lặp lại từ Train).",
    )
    c2.metric("Tổng Sản phẩm", f"{len(products):,}")
    c3.metric(
        "Tổng Phiên (>30p, Train)",
        f"{train_sessions_cnt:,}",
        help=(
            f"Chỉ tính tập Train (01–17/10) để khớp Slide 4. "
            f"Tổng cả 3 split trong bảng sessions_baskets là {len(sessions):,} dòng "
            f"do lịch sử quan sát Val/Test giao nhau với Train."
        ),
    )
    c4.metric(
        "Cặp Tương tác (3 split)",
        f"{len(interactions):,}",
        help="Tổng số dòng (user_id, product_id, split, split_part) qua Train/Val/Test.",
    )
    st.caption(
        f"Lưu ý phạm vi đếm: `sessions_baskets` có {len(sessions):,} dòng trên 3 split "
        f"(Train 01–17/10: **{train_sessions_cnt:,}** phiên; Val/Test chứa lại lịch sử quan sát của khách quen). "
        f"KPI Users hiển thị số user duy nhất (**{users['user_id'].nunique():,}** / {len(users):,} dòng user-split)."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Phễu chuyển đổi")
        funnel_options = ["Mẫu EDA 80k users (Slide 4)", "Tập Train (products_meta)"]
        has_eda_funnel = bool(eda_summary and "funnel" in eda_summary)
        funnel_src = st.radio(
            "Nguồn số liệu phễu",
            options=funnel_options,
            index=0 if has_eda_funnel else 1,
            horizontal=True,
            label_visibility="collapsed",
        )
        if funnel_src == funnel_options[0] and has_eda_funnel:
            stage_map = {"view": "View", "cart": "Cart", "purchase": "Purchase"}
            funnel_df = pd.DataFrame(
                [
                    {"Giai đoạn": stage_map.get(item["event_type"], item["event_type"]), "Số lượt": int(item["event_count"])}
                    for item in eda_summary["funnel"]
                ]
            )
            st.caption("Nguồn: `eda_summary.json` (mẫu 80k users, ~1.08M lượt view — khớp Slide 4).")
        else:
            funnel_df = pd.DataFrame(
                {
                    "Giai đoạn": ["View", "Cart", "Purchase"],
                    "Số lượt": [
                        int(products["total_views"].sum()),
                        int(products["total_carts"].sum()),
                        int(products["total_purchases"].sum()),
                    ],
                }
            )
            st.caption("Nguồn: `products_meta.parquet` (chỉ tính tổng hợp trên tập Train 01–17/10).")

        chart_funnel = (
            alt.Chart(funnel_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Số lượt:Q"),
                y=alt.Y("Giai đoạn:N", sort=["View", "Cart", "Purchase"]),
                color=alt.Color("Giai đoạn:N", legend=None),
                tooltip=["Giai đoạn", "Số lượt"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_funnel, width="stretch")

    with col_right:
        st.subheader("Top 8 Ngành hàng (đã lọc 'unknown')")
        prod_with_events = products.assign(
            total_events=products["total_views"] + products["total_carts"] + products["total_purchases"]
        )
        unknown_events = int(
            prod_with_events.loc[
                prod_with_events["category_code"].isna() | (prod_with_events["category_code"] == "unknown"),
                "total_events",
            ].sum()
        )
        st.caption(f"Đã loại **{unknown_events:,}** lượt tương tác thuộc nhãn `unknown` để tránh che lấp ngành thật.")
        cat_df = (
            prod_with_events.loc[
                prod_with_events["category_code"].notna() & (prod_with_events["category_code"] != "unknown")
            ]
            .groupby("category_code", as_index=False)["total_events"]
            .sum()
            .sort_values("total_events", ascending=False)
            .head(8)
        )
        chart_cat = (
            alt.Chart(cat_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#2563eb")
            .encode(
                x=alt.X("total_events:Q", title="Tổng tương tác"),
                y=alt.Y(
                    "category_code:N",
                    sort="-x",
                    title="Ngành hàng",
                    axis=alt.Axis(labelLimit=280),
                ),
                tooltip=["category_code", "total_events"],
            )
            .properties(height=310)
        )
        st.altair_chart(chart_cat, width="stretch")

    st.divider()
    st.subheader("Phân bố Thời gian (Giờ & Ngày trong tuần)")
    col_hr, col_wd = st.columns(2)

    if eda_summary and "time_distribution" in eda_summary:
        hour_df = pd.DataFrame(eda_summary["time_distribution"]["by_hour"]).rename(columns={"len": "events"})
        wd_df = pd.DataFrame(eda_summary["time_distribution"]["by_weekday"]).rename(columns={"len": "events"})
        wd_df["day_name"] = wd_df["weekday"].map(WEEKDAY_LABELS)
        time_metric_label = "Số event (UTC)"
    else:
        st.caption("Không tìm thấy `report/step1_3_eda/eda_summary.json`; đang tính tạm theo `session_start`.")
        sess_ts = pd.to_datetime(sessions["session_start"], utc=True)
        hour_df = sess_ts.dt.hour.value_counts().sort_index().rename_axis("hour").reset_index(name="events")
        wd_df = sess_ts.dt.dayofweek.add(1).value_counts().sort_index().rename_axis("weekday").reset_index(name="events")
        wd_df["day_name"] = wd_df["weekday"].map(WEEKDAY_LABELS)
        time_metric_label = "Số phiên (UTC)"

    with col_hr:
        chart_hr = (
            alt.Chart(hour_df)
            .mark_bar(color="#2563eb", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("hour:O", title="Giờ trong ngày (UTC)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("events:Q", title=time_metric_label),
                tooltip=["hour", "events"],
            )
            .properties(height=290, title="Phân bố theo giờ")
        )
        st.altair_chart(chart_hr, width="stretch")

    with col_wd:
        chart_wd = (
            alt.Chart(wd_df)
            .mark_bar(color="#0f766e", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("day_name:N", sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], title="Ngày trong tuần", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("events:Q", title=time_metric_label),
                tooltip=["day_name", "events"],
            )
            .properties(height=290, title="Phân bố theo ngày trong tuần")
        )
        st.altair_chart(chart_wd, width="stretch")

    st.divider()
    st.subheader("So sánh Session gốc (`user_session`) vs Session tái định nghĩa (`> 30` phút, tập Train)")
    if eda_summary and "session_comparison" in eda_summary:
        old_s = eda_summary["session_comparison"]["original_user_session"]
        new_s = eda_summary["session_comparison"]["tv1_sessionization"]

        comp_table = pd.DataFrame(
            [
                ("Số lượng session", f"{old_s['session_count']:,}", f"{new_s['session_count']:,}"),
                ("Tỷ lệ session có purchase", f"{old_s['purchase_session_rate']:.2%}", f"{new_s['purchase_session_rate']:.2%}"),
                ("Session chỉ 1 event", f"{old_s['one_event_session_count']:,} ({old_s['one_event_session_rate']:.2%})", f"{new_s['one_event_session_count']:,} ({new_s['one_event_session_rate']:.2%})"),
                ("Event / session trung bình", f"{old_s['events_per_session']['mean']:.2f}", f"{new_s['events_per_session']['mean']:.2f}"),
                ("Duration trung bình (giây)", f"{old_s['duration_seconds']['mean']:.2f}", f"{new_s['duration_seconds']['mean']:.2f}"),
                ("Duration Median / P75 (giây)", f"{old_s['duration_seconds']['median']:.0f} / {old_s['duration_seconds']['p75']:.0f}", f"{new_s['duration_seconds']['median']:.0f} / {new_s['duration_seconds']['p75']:.0f}"),
            ],
            columns=["Chỉ tiêu", "Original user_session", "Session > 30 phút (TV1)"],
        )
        st.dataframe(comp_table, width="stretch", hide_index=True)

        sc_left, sc_right = st.columns(2)
        with sc_left:
            cnt_df = pd.DataFrame(
                {
                    "Phương pháp": ["Original user_session", "Session > 30 phút"],
                    "Số session": [old_s["session_count"], new_s["session_count"]],
                }
            )
            chart_sc_cnt = (
                alt.Chart(cnt_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Phương pháp:N", title="", axis=alt.Axis(labelAngle=0, labelLimit=200)),
                    y=alt.Y("Số session:Q", title="Số lượng session"),
                    color=alt.Color("Phương pháp:N", legend=None),
                    tooltip=["Phương pháp", "Số session"],
                )
                .properties(height=300, title="So sánh số lượng session (Train)")
            )
            st.altair_chart(chart_sc_cnt, width="stretch")

        with sc_right:
            dur_df = pd.DataFrame(
                [
                    {"Chỉ số": "Median (P50)", "Phương pháp": "Original user_session", "Giây": old_s["duration_seconds"]["median"]},
                    {"Chỉ số": "Median (P50)", "Phương pháp": "Session > 30 phút", "Giây": new_s["duration_seconds"]["median"]},
                    {"Chỉ số": "P75", "Phương pháp": "Original user_session", "Giây": old_s["duration_seconds"]["p75"]},
                    {"Chỉ số": "P75", "Phương pháp": "Session > 30 phút", "Giây": new_s["duration_seconds"]["p75"]},
                    {"Chỉ số": "Mean", "Phương pháp": "Original user_session", "Giây": round(old_s["duration_seconds"]["mean"], 2)},
                    {"Chỉ số": "Mean", "Phương pháp": "Session > 30 phút", "Giây": round(new_s["duration_seconds"]["mean"], 2)},
                ]
            )
            chart_sc_dur = (
                alt.Chart(dur_df)
                .mark_bar()
                .encode(
                    x=alt.X("Chỉ số:N", sort=["Median (P50)", "P75", "Mean"], title="", axis=alt.Axis(labelAngle=0, labelLimit=160)),
                    y=alt.Y("Giây:Q", title="Thời lượng (giây)"),
                    color=alt.Color("Phương pháp:N", title="Cách tạo session"),
                    xOffset="Phương pháp:N",
                    tooltip=["Chỉ số", "Phương pháp", "Giây"],
                )
                .properties(height=300, title="So sánh thời lượng session (Train)")
            )
            st.altair_chart(chart_sc_dur, width="stretch")
    else:
        st.info("Chạy `python scripts/eda_step1_3.py` để sinh `report/step1_3_eda/eda_summary.json` và hiển thị so sánh session gốc vs >30 phút.")

    st.divider()
    st.subheader("Chân dung các Cụm Khách hàng (Step 4 — Clustering)")
    if clusters is None:
        st.info(
            "Chưa có file `data/clustering/user_clusters.parquet` (Công Anh - TV2 bàn giao ở Step 4). "
            "Khi có file, bảng thống kê RFM và biểu đồ phân bố cụm sẽ tự động hiển thị tại đây."
        )
        return

    train_users = users[users["split"] == "train"]
    train_clusters = clusters[clusters["split"] == "train"]
    merged = train_users.merge(
        train_clusters[["user_id", "split", "cluster_id", "cluster_name"]],
        on=["user_id", "split"],
        how="inner",
    )
    profile = (
        merged.groupby(["cluster_id", "cluster_name"], as_index=False)
        .agg(
            users=("user_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_sessions=("frequency_sessions", "mean"),
            avg_monetary=("monetary_total", "mean"),
            avg_abandon_rate=("cart_abandonment_rate", "mean"),
        )
        .sort_values("cluster_id")
        .round(2)
    )
    profile["label_vi"] = profile["cluster_id"].map(CLUSTER_VI_LABELS).fillna(profile["cluster_name"])
    profile["chart_label"] = profile.apply(lambda r: f"C{int(r['cluster_id'])}: {r['label_vi']}", axis=1)

    display_profile = profile[
        ["cluster_id", "label_vi", "cluster_name", "users", "avg_recency_days", "avg_sessions", "avg_monetary", "avg_abandon_rate"]
    ].rename(
        columns={
            "cluster_id": "ID",
            "label_vi": "Nhãn hành vi (Slide 6)",
            "cluster_name": "cluster_name (gốc)",
            "avg_recency_days": "recency (d)",
            "avg_sessions": "sessions",
            "avg_monetary": "monetary ($)",
            "avg_abandon_rate": "abandon",
        }
    )
    st.dataframe(
        display_profile,
        width="stretch",
        hide_index=True,
        column_config={
            "ID": st.column_config.NumberColumn("ID", format="%d", width=45),
            "Nhãn hành vi (Slide 6)": st.column_config.TextColumn("Nhãn hành vi (Slide 6)", width=210),
            "cluster_name (gốc)": st.column_config.TextColumn("cluster_name (gốc)", width=180),
            "users": st.column_config.NumberColumn("users", format="%d", width=70),
            "recency (d)": st.column_config.NumberColumn("recency (d)", format="%.2f", width=85),
            "sessions": st.column_config.NumberColumn("sessions", format="%.2f", width=75),
            "monetary ($)": st.column_config.NumberColumn("monetary ($)", format="%.2f", width=95),
            "abandon": st.column_config.NumberColumn("abandon", format="%.2f", width=75),
        },
    )
    st.caption(
        "Ghi chú: Tên cột `cluster_name (gốc)` được giữ nguyên theo `DATA_CONTRACT.md` (không sửa file `.parquet`). "
        "Trong dữ liệu thực tế, Cụm 0 có `avg_abandon_rate = 0.00` (ghé nhanh lướt ít) còn Cụm 2 có "
        "`avg_abandon_rate = 0.96` (do dự bỏ giỏ cao) — xem cột **Nhãn hành vi (Slide 6)** để đọc đúng bản chất."
    )

    chart_cluster = (
        alt.Chart(profile)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "chart_label:N",
                sort=profile["chart_label"].tolist(),
                title="Cụm khách hàng (theo Slide 6)",
                axis=alt.Axis(labelAngle=-12, labelLimit=240),
            ),
            y=alt.Y("users:Q", title="Số lượng User (Train)"),
            color=alt.Color("chart_label:N", legend=None),
            tooltip=["cluster_id", "label_vi", "cluster_name", "users", "avg_recency_days", "avg_sessions", "avg_monetary", "avg_abandon_rate"],
        )
        .properties(height=350)
    )
    _, chart_mid, _ = st.columns([1, 8, 1])
    with chart_mid:
        st.altair_chart(chart_cluster, width="stretch")


def render_tab2_rules(data: dict[str, pd.DataFrame | None]) -> None:
    st.header("Tab 2: Tra cứu Luật kết hợp & Chuỗi hành vi theo Cụm (Step 5)")

    rules = data["rules_by_cluster"]
    seq = data["seq_patterns"]
    products = data["products_meta"]

    if rules is None and seq is None:
        st.info(
            "Chưa có file `data/rules/rules_by_cluster.parquet` và `seq_patterns_by_cluster.parquet` "
            "(Huy Hoàng - TV3 bàn giao ở Step 5). Khi có file, bộ lọc tra cứu luật FP-Growth & PrefixSpan sẽ hiển thị tại đây."
        )
        return

    prod_map = build_product_label_map(products)
    cluster_ids: list[int] = []
    if rules is not None:
        cluster_ids.extend(rules["cluster_id"].unique().tolist())
    if seq is not None:
        cluster_ids.extend(seq["cluster_id"].unique().tolist())
    cluster_ids = sorted(set(int(x) for x in cluster_ids))

    sel_cluster = st.selectbox(
        "Chọn Cluster ID (áp dụng cho cả bảng FP-Growth và bảng Chuỗi A → B)",
        options=cluster_ids,
        format_func=lambda cid: f"Cụm {cid} — {CLUSTER_VI_LABELS.get(cid, '')}".rstrip(" — "),
    )

    if rules is not None:
        st.subheader(f"Luật kết hợp FP-Growth — Cụm {sel_cluster} ({CLUSTER_VI_LABELS.get(sel_cluster, '')})")
        c2, c3 = st.columns(2)
        levels = ["Tất cả"] + sorted(rules["rule_level"].unique().tolist())
        sel_level = c2.selectbox("Cấp độ luật", options=levels)
        min_lift = c3.slider("Lift tối thiểu", min_value=1.0, max_value=float(max(rules["lift"].max(), 2.0)), value=1.2, step=0.1)

        filtered = rules[(rules["cluster_id"] == sel_cluster) & (rules["lift"] >= min_lift)]
        if sel_level != "Tất cả":
            filtered = filtered[filtered["rule_level"] == sel_level]
        filtered = filtered.sort_values("lift", ascending=False).head(50).copy()

        if not filtered.empty:
            filtered["antecedents_desc"] = [
                format_rule_items(a, str(lv), prod_map)
                for a, lv in zip(filtered["antecedents"], filtered["rule_level"])
            ]
            filtered["consequents_desc"] = [
                format_rule_items(c, str(lv), prod_map)
                for c, lv in zip(filtered["consequents"], filtered["rule_level"])
            ]
            cols_order = [
                "rule_id",
                "rule_level",
                "antecedents_desc",
                "consequents_desc",
                "support",
                "confidence",
                "lift",
                "antecedents",
                "consequents",
            ]
            st.caption(f"Hiển thị **{len(filtered)}** luật lift cao nhất (đã nối `brand · ngành` cho luật cấp sản phẩm).")
            st.dataframe(
                filtered[cols_order],
                width="stretch",
                hide_index=True,
                column_config={
                    "antecedents_desc": st.column_config.TextColumn("Vế trái (đã giải nghĩa)", width="large"),
                    "consequents_desc": st.column_config.TextColumn("Vế phải (đã giải nghĩa)", width="large"),
                    "support": st.column_config.NumberColumn("support", format="%.5f"),
                    "confidence": st.column_config.NumberColumn("confidence", format="%.4f"),
                    "lift": st.column_config.NumberColumn("lift", format="%.2f"),
                },
            )

            scatter_src = rules[(rules["cluster_id"] == sel_cluster) & (rules["lift"] >= min_lift)]
            if sel_level != "Tất cả":
                scatter_src = scatter_src[scatter_src["rule_level"] == sel_level]
            scatter_src = scatter_src.sort_values("lift", ascending=False).head(100)
            scatter = (
                alt.Chart(scatter_src)
                .mark_circle(opacity=0.75)
                .encode(
                    x=alt.X("support:Q", title="Support"),
                    y=alt.Y("confidence:Q", title="Confidence"),
                    size=alt.Size("lift:Q", title="Lift"),
                    color=alt.Color("rule_level:N", title="Level"),
                    tooltip=["rule_id", "antecedents", "consequents", "support", "confidence", "lift"],
                )
                .properties(height=380, title=f"Phân bố Support vs Confidence — Cụm {sel_cluster} (kích thước theo Lift)")
            )
            _, scatter_mid, _ = st.columns([1, 8, 1])
            with scatter_mid:
                st.altair_chart(scatter, width="stretch")
        else:
            st.info("Không có luật FP-Growth nào khớp bộ lọc hiện tại.")

    if seq is not None:
        st.divider()
        st.subheader(f"Chuỗi chuyển tiếp sản phẩm (A → B) — Cụm {sel_cluster}")
        seq_cluster = seq[seq["cluster_id"] == sel_cluster]
        st.caption(
            f"Đã lọc theo **Cụm {sel_cluster}**: có **{len(seq_cluster):,}** chuỗi chuyển tiếp "
            f"(hiển thị Top 50 theo `transition_prob`)."
        )
        seq_view = seq_cluster.sort_values(["transition_prob", "count"], ascending=[False, False]).head(50)
        if products is not None and not seq_view.empty:
            prod_lookup = products[["product_id", "category_code", "brand"]]
            seq_view = (
                seq_view.merge(prod_lookup, left_on="source_item", right_on="product_id", how="left")
                .rename(columns={"category_code": "source_cat", "brand": "source_brand"})
                .drop(columns=["product_id"])
                .merge(prod_lookup, left_on="target_item", right_on="product_id", how="left")
                .rename(columns={"category_code": "target_cat", "brand": "target_brand"})
                .drop(columns=["product_id"])
            )
        st.dataframe(seq_view, width="stretch", hide_index=True)


def render_tab3_benchmark(data: dict[str, pd.DataFrame | None]) -> None:
    st.header("Tab 3: Bảng tổng hợp Benchmark Các Mô hình RecSys (Step 6)")

    metrics = data["eval_metrics"]
    if metrics is None:
        st.warning("Chưa có `data/recs/eval_metrics.parquet`. Chạy `python -m src.evaluate` để sinh kết quả Baseline.")
        return

    c1, c2 = st.columns(2)
    groups = sorted(metrics["user_group"].unique().tolist())
    sel_group = c1.selectbox("Nhóm khách hàng (user_group)", options=groups, index=0)

    k_choices = sorted({int(m.split("@")[1]) for m in metrics["metric"].unique() if "@" in m})
    sel_k = c2.selectbox("Ngưỡng đánh giá K", options=k_choices, index=min(1, len(k_choices) - 1))

    sub = metrics[(metrics["user_group"] == sel_group) & (metrics["metric"].str.endswith(f"@{sel_k}"))]
    if sub.empty:
        st.info("Không có dữ liệu cho bộ lọc hiện tại.")
        return

    pivot = sub.pivot(index="model_name", columns="metric", values="score").reset_index()
    st.dataframe(pivot, width="stretch", hide_index=True)

    chart = (
        alt.Chart(sub)
        .mark_bar()
        .encode(
            x=alt.X("metric:N", title="Thước đo", axis=alt.Axis(labelAngle=0, labelLimit=160)),
            y=alt.Y("score:Q", title="Điểm số"),
            color=alt.Color("model_name:N", title="Mô hình"),
            xOffset="model_name:N",
            tooltip=["model_name", "metric", "score"],
        )
        .properties(height=370, title=f"So sánh mô hình tại K={sel_k} (nhóm: {sel_group})")
    )
    _, bench_mid, _ = st.columns([1, 8, 1])
    with bench_mid:
        st.altair_chart(chart, width="stretch")

    error_summary = data.get("error_summary")
    showcase_cases = data.get("showcase_cases")
    if error_summary is not None:
        st.divider()
        st.subheader("Phân tích Lỗi & Cold-Start (Error & Activity-Bucket Analysis)")
        st.dataframe(error_summary, width="stretch", hide_index=True)

        hit_col = next((c for c in error_summary.columns if c.startswith("HitRate@")), None)
        if hit_col:
            err_chart = (
                alt.Chart(error_summary)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "activity_bucket:N",
                        title="Nhóm mức độ tương tác (observed_history)",
                        axis=alt.Axis(labelAngle=-25, labelLimit=180, titlePadding=10),
                    ),
                    y=alt.Y(f"{hit_col}:Q", title=hit_col),
                    color=alt.Color("model_name:N", title="Mô hình"),
                    xOffset="model_name:N",
                    tooltip=list(error_summary.columns),
                )
                .properties(height=350, title=f"{hit_col} theo nhóm Cold-start vs Active")
            )
            _, err_mid, _ = st.columns([1, 8, 1])
            with err_mid:
                st.altair_chart(err_chart, width="stretch")

    if showcase_cases is not None:
        with st.expander("Gợi ý Test User tiêu biểu cho Live Demo (Tab 4) & Error Cases"):
            st.dataframe(showcase_cases, width="stretch", hide_index=True)


@st.fragment
def render_tab4_backtesting(data: dict[str, pd.DataFrame | None], top_k: int) -> None:
    st.header("Tab 4: User Backtesting (01–24/10 → Gợi ý → Ground Truth 25–31/10)")
    st.caption(
        "Thiết kế cắt theo mốc thời gian toàn cục **17/7/7** (**0% cắt đôi phiên**): "
        "dùng lịch sử quan sát `01–24/10/2019` để dự đoán tương tác tuần tương lai `25–31/10/2019`."
    )

    interactions = data["interactions_split"]
    products = data["products_meta"]
    users = data["users_features"]
    recs = data["recs_output"]
    clusters = data["user_clusters"]

    if interactions is None or products is None or users is None or recs is None:
        st.warning("Cần đủ `data/processed/*.parquet` và `data/recs/recs_output.parquet` để chạy Backtesting.")
        return

    models, recs_by_model, all_users_by_model = get_recs_index(recs)
    cluster_map = get_test_cluster_map(clusters)
    default_model = "lightgbm" if "lightgbm" in models else models[0]
    default_user = 513315832

    if "tab4_model" not in st.session_state or st.session_state["tab4_model"] not in models:
        st.session_state["tab4_model"] = default_model
    if "tab4_user" not in st.session_state:
        st.session_state["tab4_user"] = default_user
    if "tab4_manual_uid" not in st.session_state:
        st.session_state["tab4_manual_uid"] = str(st.session_state["tab4_user"])

    case_labels = [item[0] for item in QUICK_SHOWCASE_CASES]
    cluster_filter_options: list[int | str] = ["all", 3, 2, 1, 0, -1] if cluster_map else ["all"]

    def _format_cluster_filter(cid: int | str) -> str:
        if cid == "all":
            return "Tất cả Test Users"
        return f"Cụm {cid} — {CLUSTER_VI_LABELS.get(int(cid), '')}"

    def _on_quick_case_change() -> None:
        chosen = st.session_state.get("tab4_quick_case")
        for lbl, m_name, uid in QUICK_SHOWCASE_CASES:
            if lbl == chosen and m_name is not None and uid is not None:
                if m_name in models:
                    st.session_state["tab4_model"] = m_name
                st.session_state["tab4_user"] = uid
                st.session_state["tab4_manual_uid"] = str(uid)
                st.session_state["tab4_only_hit"] = False
                st.session_state["tab4_cluster_filter"] = "all"
                break

    def _on_manual_uid_change() -> None:
        raw = str(st.session_state.get("tab4_manual_uid", "")).strip()
        cur_model = st.session_state.get("tab4_model", default_model)
        valid_set = set(all_users_by_model[cur_model])
        if raw.isdigit() and int(raw) in valid_set:
            st.session_state["tab4_user"] = int(raw)
            st.session_state["tab4_uid_error"] = ""
        elif raw:
            st.session_state["tab4_uid_error"] = f"Không tìm thấy Test User ID `{raw}` trong mô hình `{cur_model}`."

    if "tab4_only_hit" not in st.session_state:
        st.session_state["tab4_only_hit"] = False
    if "tab4_cluster_filter" not in st.session_state or st.session_state["tab4_cluster_filter"] not in cluster_filter_options:
        st.session_state["tab4_cluster_filter"] = "all"

    cur_model = st.session_state["tab4_model"]
    cur_cluster_filter = st.session_state["tab4_cluster_filter"]
    cur_only_hit = bool(st.session_state["tab4_only_hit"])
    model_recs = recs_by_model[cur_model]
    candidate_pool = filter_candidate_pool(
        all_users=all_users_by_model[cur_model],
        model_recs=model_recs,
        model_name=cur_model,
        cluster_map=cluster_map,
        cluster_filter=cur_cluster_filter,
        only_hit=cur_only_hit,
        top_k=top_k,
    )

    def _on_random_click() -> None:
        if not candidate_pool:
            return
        cur_uid = st.session_state.get("tab4_user")
        choices = [u for u in candidate_pool if u != cur_uid] if len(candidate_pool) > 1 else candidate_pool
        picked = random.choice(choices)
        st.session_state["tab4_user"] = picked
        st.session_state["tab4_manual_uid"] = str(picked)
        st.session_state["tab4_uid_error"] = ""

    with st.container(border=True):
        r1_case, r1_model, r1_cluster = st.columns([1.95, 0.78, 1.25])
        r1_case.selectbox(
            "Case Study tiêu biểu",
            options=case_labels,
            index=0,
            key="tab4_quick_case",
            on_change=_on_quick_case_change,
        )
        sel_model = r1_model.selectbox("Mô hình RecSys", options=models, key="tab4_model")
        r1_cluster.selectbox(
            "Nhóm khách",
            options=cluster_filter_options,
            format_func=_format_cluster_filter,
            key="tab4_cluster_filter",
        )

        r2_uid, r2_hit, r2_btn = st.columns([1.15, 0.95, 1.15], vertical_alignment="bottom")
        r2_uid.text_input(
            "Tra cứu ID",
            key="tab4_manual_uid",
            on_change=_on_manual_uid_change,
            placeholder="Ví dụ: 513315832",
        )
        r2_hit.checkbox("Chỉ lấy ≥ 1 HIT", key="tab4_only_hit")
        r2_btn.button(
            f"🎲 Random ({len(candidate_pool):,} users)",
            type="primary",
            width="stretch",
            disabled=not candidate_pool,
            on_click=_on_random_click,
        )

    if not candidate_pool:
        st.warning("Không có user nào khớp bộ lọc nhóm + HIT hiện tại; giữ nguyên user đang xem.")

    if st.session_state.get("tab4_uid_error"):
        st.warning(st.session_state["tab4_uid_error"])

    valid_all = all_users_by_model[sel_model]
    if st.session_state["tab4_user"] not in valid_all:
        st.session_state["tab4_user"] = default_user if default_user in valid_all else valid_all[0]

    sel_user = int(st.session_state["tab4_user"])
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

    # User profile banner (strictly split == 'test' under composite key (user_id, split))
    u_match = users[(users["user_id"] == sel_user) & (users["split"] == "test")]
    u_row = u_match.iloc[0] if not u_match.empty else users[users["user_id"] == sel_user].iloc[0]
    cluster_id: int | None = None
    cluster_title = "Chưa có (Chờ Step 4)"
    cluster_sub = ""
    if clusters is not None:
        c_match = clusters[(clusters["user_id"] == sel_user) & (clusters["split"] == "test")]
        if not c_match.empty:
            cluster_id = int(c_match.iloc[0]["cluster_id"])
            raw_cname = str(c_match.iloc[0]["cluster_name"])
            cluster_title = f"Cụm {cluster_id} — {CLUSTER_VI_LABELS.get(cluster_id, raw_cname)}"
            cluster_sub = raw_cname

    st.markdown(
        render_kpi_grid(
            [
                ("Cụm dự đoán", cluster_title, cluster_sub),
                ("Số phiên (01–24/10)", f"{int(u_row['frequency_sessions']):,}", "Chuẩn nghỉ > 30 phút"),
                ("Chi tiêu (01–24/10)", f"${u_row['monetary_total']:,.2f}", "Tổng purchase quan sát"),
                ("Ngành hàng chính", str(u_row["top_category"]), f"Test User ID: {sel_user}"),
            ]
        ),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Split user's observed_history & target_future
    test_interactions = get_test_slice(interactions)
    u_inter = test_interactions[test_interactions["user_id"] == sel_user]
    obs_df = (
        u_inter[u_inter["split_part"] == "observed_history"]
        .merge(products[["product_id", "category_code", "brand", "price"]], on="product_id", how="left")
        .sort_values("last_event_time", ascending=False)
    )
    gt_df = (
        u_inter[u_inter["split_part"] == "target_future"]
        .merge(products[["product_id", "category_code", "brand", "price"]], on="product_id", how="left")
        .sort_values("interaction_score", ascending=False)
    )

    user_topk = (
        model_recs[(model_recs["user_id"] == sel_user) & (model_recs["rank"] <= top_k)]
        .merge(products[["product_id", "category_code", "brand", "price"]], on="product_id", how="left")
        .sort_values("rank")
    )

    # Activated rules & sequential transitions for selected user's cluster
    obs_items_set = set(obs_df["product_id"].dropna().astype(int).tolist())
    obs_cats_set = set(obs_df["category_code"].dropna().astype(str).tolist())
    rec_items_set = set(user_topk["product_id"].dropna().astype(int).tolist())
    rec_cats_set = set(user_topk["category_code"].dropna().astype(str).tolist())

    act_rules_df, act_seq_df, self_loops_skipped = find_activated_rules(
        rules_df=data.get("rules_by_cluster"),
        seq_df=data.get("seq_patterns"),
        cluster_id=cluster_id,
        obs_items=obs_items_set,
        obs_cats=obs_cats_set,
        rec_items=rec_items_set,
        rec_cats=rec_cats_set,
    )
    n_rules_hit = int((act_rules_df["match_status"] == "🎯 Khớp Top-K").sum()) if not act_rules_df.empty else 0
    n_seq_hit = int((act_seq_df["match_status"] == "🎯 Khớp Top-K").sum()) if not act_seq_df.empty else 0

    with st.expander(
        f"🔗 Luật kích hoạt theo cụm ({len(act_rules_df)} FP-Growth · {n_rules_hit} khớp Top-K | "
        f"{len(act_seq_df)} chuỗi A→B · {n_seq_hit} khớp Top-K)",
        expanded=True,
    ):
        if cluster_id is None:
            st.info("Chưa có thông tin cụm (`user_clusters.parquet`) cho user này.")
        elif data.get("rules_by_cluster") is None and data.get("seq_patterns") is None:
            st.info("Chưa có dữ liệu luật Step 5 (`rules_by_cluster.parquet` / `seq_patterns_by_cluster.parquet`).")
        elif not obs_items_set:
            st.info("User thuộc nhóm `zero_history` (chưa có lịch sử quan sát trước 25/10) nên không kích hoạt luật cụm.")
        else:
            r_col, s_col = st.columns(2, vertical_alignment="bottom")
            with r_col:
                st.caption("Luật FP-Growth (khớp đủ vế trái, 01–24/10)")
                if act_rules_df.empty:
                    st.write("Không có luật FP-Growth nào khớp với lịch sử user trong cụm này.")
                else:
                    st.dataframe(act_rules_df.head(30), width="stretch", hide_index=True, height=220)
            with s_col:
                seq_note = "Chuỗi A → B (đã loại self-loop A → A"
                if self_loops_skipped > 0:
                    seq_note += f": {self_loops_skipped} dòng"
                seq_note += ")"
                st.caption(seq_note)
                if act_seq_df.empty:
                    st.write("Không có chuỗi chuyển tiếp A → B (khác item) nào khớp với lịch sử user.")
                else:
                    st.dataframe(act_seq_df.head(30), width="stretch", hide_index=True, height=220)

    hits_count = int(user_topk["is_hit"].sum())
    gt_count = len(gt_df)

    # Xếp dọc toàn chiều ngang để trên máy chiếu 1280px hiện đủ brand, price, explanation không cần kéo ngang.
    st.subheader(f"1. Lịch sử quan sát 01–24/10 ({len(obs_df)} sản phẩm)")
    obs_height = min(320, 35 * max(len(obs_df), 1) + 40) if not obs_df.empty else 110
    st.dataframe(
        obs_df[["product_id", "category_code", "brand", "price", "interaction_score", "event_counts"]],
        width="stretch",
        hide_index=True,
        height=obs_height,
        column_config={
            "price": st.column_config.NumberColumn("price ($)", format="%.2f"),
            "interaction_score": st.column_config.NumberColumn("interaction_score", format="%.2f"),
        },
    )

    st.subheader(f"2. Top-{top_k} Gợi ý ({sel_model}) — Trúng {hits_count}/{gt_count} món")
    display_recs = user_topk.copy()
    display_recs["status"] = display_recs["is_hit"].map({True: "✅ HIT", False: "—"})

    def highlight_hit(row: pd.Series) -> list[str]:
        if row["status"] == "✅ HIT":
            return ["background-color: #dcfce7; color: #166534; font-weight: 600"] * len(row)
        return [""] * len(row)

    cols_show = ["rank", "status", "product_id", "category_code", "brand", "price", "final_score", "explanation"]
    styled = display_recs[cols_show].style.apply(highlight_hit, axis=1)
    st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
        height=35 * max(len(display_recs), 1) + 40,
        column_config={
            "rank": st.column_config.NumberColumn("#", format="%d", width=36),
            "status": st.column_config.TextColumn("KQ", width=68),
            "product_id": st.column_config.NumberColumn("product_id", format="%d", width=80),
            "category_code": st.column_config.TextColumn("category_code", width=168),
            "brand": st.column_config.TextColumn("brand", width=68),
            "price": st.column_config.NumberColumn("price ($)", format="%.2f", width=70),
            "final_score": st.column_config.NumberColumn("score", format="%.4f", width=64),
            "explanation": st.column_config.TextColumn("explanation", width=350),
        },
    )

    st.subheader(f"3. Đối chiếu Ground Truth tuần 25–31/10 ({gt_count} sản phẩm)")
    gt_view = gt_df.copy()
    rec_pids = set(user_topk["product_id"].tolist())
    gt_view["model_predicted"] = gt_view["product_id"].apply(lambda pid: "✅ Đoán trúng" if pid in rec_pids else "❌ Bỏ lỡ")
    st.dataframe(
        gt_view[["product_id", "model_predicted", "category_code", "brand", "price", "interaction_score", "event_counts"]],
        width="stretch",
        hide_index=True,
        column_config={
            "price": st.column_config.NumberColumn("price ($)", format="%.2f"),
            "interaction_score": st.column_config.NumberColumn("interaction_score", format="%.2f"),
        },
    )


def main() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2.2rem;
            padding-left: 1.8rem;
            padding-right: 1.8rem;
            max-width: 1220px;
            margin-left: auto;
            margin-right: auto;
        }
        [data-testid="stVegaLiteChart"],
        .stVegaLiteChart {
            max-width: 820px;
            margin-left: auto;
            margin-right: auto;
        }
        div[data-testid="stCheckbox"] {
            min-height: 40px;
            display: flex;
            align-items: center;
            transform: translateY(8px);
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            align-items: stretch;
        }
        .kpi-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 12px 14px;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.79rem;
            color: #475569;
            font-weight: 500;
            margin-bottom: 5px;
            line-height: 1.3;
        }
        .kpi-value {
            font-size: 1.06rem;
            color: #0f172a;
            font-weight: 700;
            line-height: 1.3;
            overflow-wrap: anywhere;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748b;
            margin-top: 8px;
            line-height: 1.25;
        }
        @media (max-width: 900px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    data, load_time = load_all_datasets()
    top_k = render_sidebar(data, load_time)

    st.title("Demo Khai phá hành vi mua sắm trực tuyến & hệ khuyến nghị hybrid theo cụm khách hàng")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Tổng quan & Cụm",
            "🔗 Luật kết hợp & Chuỗi",
            "🏆 Benchmark Mô hình",
            "🎯 User Backtesting (Core Demo)",
        ]
    )

    with tab1:
        render_tab1_overview_and_clusters(data)
    with tab2:
        render_tab2_rules(data)
    with tab3:
        render_tab3_benchmark(data)
    with tab4:
        render_tab4_backtesting(data, top_k=top_k)


if __name__ == "__main__":
    main()
