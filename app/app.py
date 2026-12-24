"""
Step 7 — Streamlit Backtesting & Analytics Dashboard (Final)
eCommerce Data Mining & Hybrid Recommender System

Run:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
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
    page_title="eCom RecSys Backtesting Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_parquet_if_exists(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return pl.read_parquet(path).to_pandas()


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
    bởi lịch sử quan sát (70% đầu) của user trong đúng cụm của họ.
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

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng Users", f"{users['user_id'].nunique():,}")
    c2.metric("Tổng Sản phẩm", f"{len(products):,}")
    c3.metric("Tổng Phiên (>30p)", f"{len(sessions):,}")
    c4.metric("Cặp Tương tác", f"{len(interactions):,}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Phễu chuyển đổi (Train)")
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
        chart_funnel = (
            alt.Chart(funnel_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Số lượt:Q"),
                y=alt.Y("Giai đoạn:N", sort=["View", "Cart", "Purchase"]),
                color=alt.Color("Giai đoạn:N", legend=None),
                tooltip=["Giai đoạn", "Số lượt"],
            )
            .properties(height=240)
        )
        st.altair_chart(chart_funnel, width="stretch")

    with col_right:
        st.subheader("Top 8 Ngành hàng (Tổng tương tác)")
        cat_df = (
            products.assign(
                total_events=products["total_views"] + products["total_carts"] + products["total_purchases"]
            )
            .groupby("category_code", as_index=False)["total_events"]
            .sum()
            .sort_values("total_events", ascending=False)
            .head(8)
        )
        chart_cat = (
            alt.Chart(cat_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("total_events:Q", title="Tổng tương tác"),
                y=alt.Y("category_code:N", sort="-x", title="Ngành hàng"),
                tooltip=["category_code", "total_events"],
            )
            .properties(height=240)
        )
        st.altair_chart(chart_cat, width="stretch")

    st.divider()
    st.subheader("Phân bố Thời gian (Giờ & Ngày trong tuần)")
    eda_summary = load_json_if_exists(str(EDA_SUMMARY_PATH))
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
                x=alt.X("hour:O", title="Giờ trong ngày (UTC)"),
                y=alt.Y("events:Q", title=time_metric_label),
                tooltip=["hour", "events"],
            )
            .properties(height=250, title="Phân bố theo giờ")
        )
        st.altair_chart(chart_hr, width="stretch")

    with col_wd:
        chart_wd = (
            alt.Chart(wd_df)
            .mark_bar(color="#0f766e", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("day_name:N", sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], title="Ngày trong tuần"),
                y=alt.Y("events:Q", title=time_metric_label),
                tooltip=["day_name", "events"],
            )
            .properties(height=250, title="Phân bố theo ngày trong tuần")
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
                    x=alt.X("Phương pháp:N", title=""),
                    y=alt.Y("Số session:Q", title="Số lượng session"),
                    color=alt.Color("Phương pháp:N", legend=None),
                    tooltip=["Phương pháp", "Số session"],
                )
                .properties(height=250, title="So sánh số lượng session (Train)")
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
                    x=alt.X("Chỉ số:N", sort=["Median (P50)", "P75", "Mean"], title=""),
                    y=alt.Y("Giây:Q", title="Thời lượng (giây)"),
                    color=alt.Color("Phương pháp:N", title="Cách tạo session"),
                    xOffset="Phương pháp:N",
                    tooltip=["Chỉ số", "Phương pháp", "Giây"],
                )
                .properties(height=250, title="So sánh thời lượng session (Train)")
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
        .round(2)
    )
    st.dataframe(profile, width="stretch", hide_index=True)

    chart_cluster = (
        alt.Chart(profile)
        .mark_bar()
        .encode(
            x=alt.X("cluster_name:N", title="Cụm khách hàng"),
            y=alt.Y("users:Q", title="Số lượng User"),
            color="cluster_name:N",
            tooltip=list(profile.columns),
        )
        .properties(height=280)
    )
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

    if rules is not None:
        st.subheader("Luật kết hợp FP-Growth theo Cụm")
        c1, c2, c3 = st.columns(3)
        cluster_ids = sorted(rules["cluster_id"].unique().tolist())
        sel_cluster = c1.selectbox("Chọn Cluster ID", options=cluster_ids)
        levels = ["Tất cả"] + sorted(rules["rule_level"].unique().tolist())
        sel_level = c2.selectbox("Cấp độ luật", options=levels)
        min_lift = c3.slider("Lift tối thiểu", min_value=1.0, max_value=float(max(rules["lift"].max(), 2.0)), value=1.2, step=0.1)

        filtered = rules[(rules["cluster_id"] == sel_cluster) & (rules["lift"] >= min_lift)]
        if sel_level != "Tất cả":
            filtered = filtered[filtered["rule_level"] == sel_level]
        filtered = filtered.sort_values("lift", ascending=False)

        st.dataframe(filtered.head(50), width="stretch", hide_index=True)

        if not filtered.empty:
            scatter = (
                alt.Chart(filtered.head(100))
                .mark_circle(opacity=0.75)
                .encode(
                    x=alt.X("support:Q", title="Support"),
                    y=alt.Y("confidence:Q", title="Confidence"),
                    size=alt.Size("lift:Q", title="Lift"),
                    color=alt.Color("rule_level:N", title="Level"),
                    tooltip=["rule_id", "antecedents", "consequents", "support", "confidence", "lift"],
                )
                .properties(height=300, title="Phân bố Support vs Confidence (kích thước theo Lift)")
            )
            st.altair_chart(scatter, width="stretch")

    if seq is not None:
        st.divider()
        st.subheader("Chuỗi chuyển tiếp sản phẩm (Sequential Pattern A → B)")
        seq_view = seq.sort_values("transition_prob", ascending=False).head(50)
        if products is not None:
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
            x=alt.X("metric:N", title="Thước đo"),
            y=alt.Y("score:Q", title="Điểm số"),
            color=alt.Color("model_name:N", title="Mô hình"),
            xOffset="model_name:N",
            tooltip=["model_name", "metric", "score"],
        )
        .properties(height=340, title=f"So sánh mô hình tại K={sel_k} (nhóm: {sel_group})")
    )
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
                    x=alt.X("activity_bucket:N", title="Nhóm mức độ tương tác (observed_history)"),
                    y=alt.Y(f"{hit_col}:Q", title=hit_col),
                    color=alt.Color("model_name:N", title="Mô hình"),
                    xOffset="model_name:N",
                    tooltip=list(error_summary.columns),
                )
                .properties(height=300, title=f"{hit_col} theo nhóm Cold-start vs Active")
            )
            st.altair_chart(err_chart, width="stretch")

    if showcase_cases is not None:
        with st.expander("Gợi ý Test User tiêu biểu cho Live Demo (Tab 4) & Error Cases"):
            st.dataframe(showcase_cases, width="stretch", hide_index=True)


def render_tab4_backtesting(data: dict[str, pd.DataFrame | None], top_k: int) -> None:
    st.header("Tab 4: User Backtesting (70% Lịch sử → Gợi ý → 30% Ground Truth)")

    interactions = data["interactions_split"]
    products = data["products_meta"]
    users = data["users_features"]
    recs = data["recs_output"]
    clusters = data["user_clusters"]

    if interactions is None or products is None or users is None or recs is None:
        st.warning("Cần đủ `data/processed/*.parquet` và `data/recs/recs_output.parquet` để chạy Backtesting.")
        return

    test_recs = recs.copy()
    models = sorted(test_recs["model_name"].unique().tolist())

    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    sel_model = c1.selectbox("Chọn Mô hình RecSys", options=models)
    only_hit_users = c3.checkbox("Chỉ lọc User có ít nhất 1 HIT", value=False)

    model_recs = test_recs[test_recs["model_name"] == sel_model]
    if only_hit_users:
        hit_uids = sorted(model_recs[(model_recs["is_hit"]) & (model_recs["rank"] <= top_k)]["user_id"].unique().tolist())
        candidate_users = hit_uids if hit_uids else sorted(model_recs["user_id"].unique().tolist())
        if not hit_uids:
            st.info("Không có user nào đạt HIT với bộ lọc hiện tại; đang hiển thị toàn bộ Test Users.")
    else:
        candidate_users = sorted(model_recs["user_id"].unique().tolist())

    sel_user = c2.selectbox("Chọn Test User ID", options=candidate_users)

    # User profile banner (strictly split == 'test' under composite key (user_id, split))
    u_match = users[(users["user_id"] == sel_user) & (users["split"] == "test")]
    u_row = u_match.iloc[0] if not u_match.empty else users[users["user_id"] == sel_user].iloc[0]
    cluster_id: int | None = None
    cluster_label = "Chưa có (Chờ Step 4)"
    if clusters is not None:
        c_match = clusters[(clusters["user_id"] == sel_user) & (clusters["split"] == "test")]
        if not c_match.empty:
            cluster_id = int(c_match.iloc[0]["cluster_id"])
            cluster_label = f"Cụm {cluster_id} — {c_match.iloc[0]['cluster_name']}"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cụm dự đoán", cluster_label)
    m2.metric("Số phiên (01–24/10)", int(u_row["frequency_sessions"]))
    m3.metric("Chi tiêu (01–24/10)", f"${u_row['monetary_total']:,.2f}")
    m4.metric("Ngành hàng chính", str(u_row["top_category"]))

    # Split user's observed_history & target_future
    u_inter = interactions[(interactions["user_id"] == sel_user) & (interactions["split"] == "test")]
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
            r_col, s_col = st.columns(2)
            with r_col:
                st.caption("Luật FP-Growth (chỉ kích hoạt khi **đủ toàn bộ vế trái** xuất hiện trong lịch sử 01–24/10)")
                if act_rules_df.empty:
                    st.write("Không có luật FP-Growth nào khớp với lịch sử user trong cụm này.")
                else:
                    st.dataframe(act_rules_df.head(30), width="stretch", hide_index=True, height=220)
            with s_col:
                seq_note = "Chuỗi chuyển tiếp tuần tự A → B (đã loại self-loop A → A"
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

    left, right = st.columns(2)
    with left:
        st.subheader(f"1. 70% Lịch sử quan sát ({len(obs_df)} sản phẩm)")
        st.dataframe(
            obs_df[["product_id", "category_code", "brand", "price", "interaction_score", "event_counts"]],
            width="stretch",
            hide_index=True,
            height=340,
        )

    with right:
        st.subheader(f"2. Top-{top_k} Gợi ý ({sel_model}) — Trúng {hits_count}/{gt_count} món")
        display_recs = user_topk.copy()
        display_recs["status"] = display_recs["is_hit"].map({True: "✅ HIT", False: "—"})

        def highlight_hit(row: pd.Series) -> list[str]:
            if row["status"] == "✅ HIT":
                return ["background-color: #dcfce7; color: #166534; font-weight: 600"] * len(row)
            return [""] * len(row)

        cols_show = ["rank", "status", "product_id", "category_code", "brand", "price", "final_score", "explanation"]
        styled = display_recs[cols_show].style.apply(highlight_hit, axis=1)
        st.dataframe(styled, width="stretch", hide_index=True, height=340)

    st.subheader(f"3. Đối chiếu 30% Ground Truth Tương lai ({gt_count} sản phẩm)")
    gt_view = gt_df.copy()
    rec_pids = set(user_topk["product_id"].tolist())
    gt_view["model_predicted"] = gt_view["product_id"].apply(lambda pid: "✅ Đoán trúng" if pid in rec_pids else "❌ Bỏ lỡ")
    st.dataframe(
        gt_view[["product_id", "model_predicted", "category_code", "brand", "price", "interaction_score", "event_counts"]],
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    data, load_time = load_all_datasets()
    top_k = render_sidebar(data, load_time)

    st.title("eCommerce Behavior Mining & Hybrid Recommender Backtesting")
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
