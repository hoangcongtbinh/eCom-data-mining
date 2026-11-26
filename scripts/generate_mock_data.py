"""
Generate deterministic mock Parquet datasets (~1,000 users) matching docs/DATA_CONTRACT.md.
Allows team members (Step 4, Step 5, Step 6, Step 7) to develop and test pipelines
before the full 5.67 GB 2019-Oct.csv ETL is delivered.

Usage:
    python scripts/generate_mock_data.py
    python scripts/generate_mock_data.py --num-users 1000 --num-products 500 --out-dir data/processed
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl


CATEGORIES = [
    ("electronics.smartphone", 2053013555631882655, ["apple", "samsung", "xiaomi", "huawei"], (250.0, 1200.0)),
    ("electronics.audio.headphone", 2053013554658804075, ["apple", "sony", "jbl", "samsung"], (30.0, 350.0)),
    ("electronics.clocks", 2053013553341792533, ["apple", "samsung", "garmin", "xiaomi"], (50.0, 500.0)),
    ("computers.notebook", 2053013558920217191, ["apple", "lenovo", "asus", "hp"], (450.0, 2200.0)),
    ("appliances.kitchen.refrigerators", 2053013563911439225, ["lg", "samsung", "bosch", "indesit"], (300.0, 1500.0)),
    ("appliances.environment.vacuum", 2053013565228450757, ["dyson", "xiaomi", "lg", "philips"], (80.0, 650.0)),
    ("apparel.shoes", 2053013563173241677, ["nike", "adidas", "puma", "unknown"], (40.0, 220.0)),
    ("furniture.living_room.sofa", 2053013557024391701, ["ikea", "unknown"], (200.0, 950.0)),
    ("auto.accessories.player", 2053013564918072245, ["pioneer", "sony", "jbl", "unknown"], (45.0, 300.0)),
    ("unknown", 2053013552385491165, ["unknown", "generic"], (10.0, 100.0)),
]

# Archetypes to ensure Clustering (Step 4) and Rules (Step 5) find distinct patterns
USER_ARCHETYPES = [
    {
        "name": "tech_vip",
        "weight": 0.25,
        "fav_cats": [0, 1, 2, 3],
        "sessions_range": (5, 14),
        "events_per_sess": (3, 7),
        "cart_prob": 0.28,
        "purchase_prob": 0.14,
    },
    {
        "name": "home_shopper",
        "weight": 0.25,
        "fav_cats": [4, 5, 7],
        "sessions_range": (3, 9),
        "events_per_sess": (2, 6),
        "cart_prob": 0.22,
        "purchase_prob": 0.10,
    },
    {
        "name": "casual_browser",
        "weight": 0.30,
        "fav_cats": [0, 6, 8, 9],
        "sessions_range": (2, 6),
        "events_per_sess": (2, 5),
        "cart_prob": 0.10,
        "purchase_prob": 0.02,
    },
    {
        "name": "fashion_active",
        "weight": 0.20,
        "fav_cats": [6, 1, 2, 9],
        "sessions_range": (4, 11),
        "events_per_sess": (3, 6),
        "cart_prob": 0.25,
        "purchase_prob": 0.09,
    },
]

EVENT_WEIGHTS = {"view": 1.0, "cart": 2.5, "purchase": 5.0}


def generate_products(rng: np.random.Generator, num_products: int) -> list[dict]:
    products = []
    for idx in range(num_products):
        cat_idx = idx % len(CATEGORIES)
        cat_code, cat_id, brands, (p_min, p_max) = CATEGORIES[cat_idx]
        brand = str(rng.choice(brands))
        price = round(float(rng.uniform(p_min, p_max)), 2)
        products.append(
            {
                "product_id": 1_000_000 + idx,
                "category_id": int(cat_id),
                "category_code": cat_code,
                "brand": brand,
                "price": price,
                "cat_idx": cat_idx,
            }
        )
    return products


def simulate_user_events(
    rng: np.random.Generator,
    user_id: int,
    split: str,
    archetype: dict,
    products_by_cat: dict[int, list[dict]],
    all_products: list[dict],
    base_start: datetime,
    base_end: datetime,
) -> list[dict]:
    """Generate chronological events grouped into >30m-separated sessions for one user."""
    n_sessions = int(rng.integers(archetype["sessions_range"][0], archetype["sessions_range"][1] + 1))
    total_span_secs = int((base_end - base_start).total_seconds()) - 3600

    # Pick session start times at least 45 minutes apart
    raw_offsets = sorted(rng.integers(0, total_span_secs, size=n_sessions))
    session_starts = []
    last_end = -3600
    for off in raw_offsets:
        start_sec = max(int(off), last_end + 2700)  # >= 45 min gap
        if start_sec >= total_span_secs:
            break
        session_starts.append(start_sec)
        last_end = start_sec + 1800

    events: list[dict] = []
    for sess_start_sec in session_starts:
        n_ev = int(rng.integers(archetype["events_per_sess"][0], archetype["events_per_sess"][1] + 1))
        # Co-occurrence bias: pick 1-2 anchor products in fav_cats, plus occasional other items
        fav_cat = int(rng.choice(archetype["fav_cats"]))
        pool = products_by_cat[fav_cat]
        anchor_prod = pool[int(rng.integers(0, len(pool)))]

        cur_sec = sess_start_sec
        for step in range(n_ev):
            if step == 0:
                prod = anchor_prod
            elif rng.random() < 0.65:
                # Co-occurring item from same or another fav category
                c_idx = int(rng.choice(archetype["fav_cats"]))
                c_pool = products_by_cat[c_idx]
                prod = c_pool[int(rng.integers(0, len(c_pool)))]
            else:
                prod = all_products[int(rng.integers(0, len(all_products)))]

            r = rng.random()
            if r < archetype["purchase_prob"]:
                ev_type = "purchase"
            elif r < archetype["purchase_prob"] + archetype["cart_prob"]:
                ev_type = "cart"
            else:
                ev_type = "view"

            events.append(
                {
                    "user_id": user_id,
                    "split": split,
                    "product_id": prod["product_id"],
                    "category_code": prod["category_code"],
                    "price": prod["price"],
                    "event_type": ev_type,
                    "event_time": base_start + timedelta(seconds=cur_sec),
                }
            )
            cur_sec += int(rng.integers(20, 300))

    # Guarantee Active User >= 5 events
    while len(events) < 5:
        prod = products_by_cat[int(rng.choice(archetype["fav_cats"]))][0]
        last_t = events[-1]["event_time"] if events else base_start
        events.append(
            {
                "user_id": user_id,
                "split": split,
                "product_id": prod["product_id"],
                "category_code": prod["category_code"],
                "price": prod["price"],
                "event_type": "view",
                "event_time": last_t + timedelta(seconds=60),
            }
        )

    events.sort(key=lambda e: e["event_time"])
    return events


def sessionize_events(events: list[dict]) -> list[dict]:
    """Group sorted user events into sessions (>30 min gap starts a new session)."""
    if not events:
        return []
    sessions: list[list[dict]] = [[events[0]]]
    for ev in events[1:]:
        gap = (ev["event_time"] - sessions[-1][-1]["event_time"]).total_seconds()
        if gap > 1800:
            sessions.append([ev])
        else:
            sessions[-1].append(ev)

    rows = []
    for idx, sess in enumerate(sessions, start=1):
        uid = sess[0]["user_id"]
        split = sess[0]["split"]
        start_t = sess[0]["event_time"]
        end_t = sess[-1]["event_time"]
        dur = float((end_t - start_t).total_seconds())
        item_seq = [e["product_id"] for e in sess]
        items_basket = list(dict.fromkeys(item_seq))
        cats_basket = list(dict.fromkeys(e["category_code"] for e in sess))
        has_purchase = any(e["event_type"] == "purchase" for e in sess)
        rows.append(
            {
                "session_id": f"{uid}_{idx}",
                "user_id": uid,
                "split": split,
                "session_start": start_t,
                "session_end": end_t,
                "duration_seconds": dur,
                "items_basket": items_basket,
                "categories_basket": cats_basket,
                "item_sequence": item_seq,
                "has_purchase": has_purchase,
            }
        )
    return rows


def build_user_feature_row(
    user_id: int,
    split: str,
    obs_events: list[dict],
    obs_sessions: list[dict],
    period_end: datetime,
) -> dict:
    last_ev_t = obs_events[-1]["event_time"]
    recency_days = max(0.0, (period_end - last_ev_t).total_seconds() / 86400.0)
    view_cnt = sum(1 for e in obs_events if e["event_type"] == "view")
    cart_cnt = sum(1 for e in obs_events if e["event_type"] == "cart")
    purch_cnt = sum(1 for e in obs_events if e["event_type"] == "purchase")
    monetary = sum(e["price"] for e in obs_events if e["event_type"] == "purchase")
    abandon_rate = float(np.clip((cart_cnt - purch_cnt) / max(cart_cnt, 1), 0.0, 1.0))
    avg_dur_mins = float(np.mean([s["duration_seconds"] / 60.0 for s in obs_sessions])) if obs_sessions else 0.0
    unique_items = len({e["product_id"] for e in obs_events})

    cat_counts: dict[str, int] = {}
    for e in obs_events:
        c = e["category_code"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
    top_cat = max(cat_counts.items(), key=lambda x: x[1])[0]

    return {
        "user_id": user_id,
        "split": split,
        "recency_days": round(recency_days, 4),
        "frequency_sessions": len(obs_sessions),
        "monetary_total": round(float(monetary), 2),
        "total_events": len(obs_events),
        "view_count": view_cnt,
        "cart_count": cart_cnt,
        "purchase_count": purch_cnt,
        "cart_abandonment_rate": round(abandon_rate, 4),
        "avg_session_duration_mins": round(avg_dur_mins, 4),
        "unique_items_count": unique_items,
        "top_category": top_cat,
    }


def aggregate_interactions(events: list[dict], split: str, split_part: str) -> list[dict]:
    grouped: dict[tuple[int, int], list[dict]] = {}
    for e in events:
        key = (e["user_id"], e["product_id"])
        grouped.setdefault(key, []).append(e)

    rows = []
    for (uid, pid), evs in grouped.items():
        score = sum(EVENT_WEIGHTS[e["event_type"]] for e in evs)
        score = float(min(score, 10.0))
        last_t = max(e["event_time"] for e in evs)
        rows.append(
            {
                "user_id": uid,
                "product_id": pid,
                "split": split,
                "split_part": split_part,
                "interaction_score": round(score, 4),
                "event_counts": len(evs),
                "last_event_time": last_t,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate mock Parquet files matching DATA_CONTRACT.md")
    parser.add_argument("--num-users", type=int, default=1000, help="Total mock users (default: 1000)")
    parser.add_argument("--num-products", type=int, default=500, help="Total mock products (default: 500)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out-dir", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_start = datetime(2019, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
    base_end = datetime(2019, 10, 31, 23, 59, 59, tzinfo=timezone.utc)

    products = generate_products(rng, args.num_products)
    products_by_cat: dict[int, list[dict]] = {}
    for p in products:
        products_by_cat.setdefault(p["cat_idx"], []).append(p)

    # 80% train / 10% val / 10% test
    user_ids = [500_000_000 + i for i in range(args.num_users)]
    rng.shuffle(user_ids)
    n_train = int(args.num_users * 0.8)
    n_val = int(args.num_users * 0.1)

    splits_map: dict[int, str] = {}
    for idx, uid in enumerate(user_ids):
        if idx < n_train:
            splits_map[uid] = "train"
        elif idx < n_train + n_val:
            splits_map[uid] = "val"
        else:
            splits_map[uid] = "test"

    arch_weights = [a["weight"] for a in USER_ARCHETYPES]

    user_feature_rows: list[dict] = []
    session_rows: list[dict] = []
    interaction_rows: list[dict] = []
    train_product_stats: dict[int, dict[str, int]] = {
        p["product_id"]: {"view": 0, "cart": 0, "purchase": 0} for p in products
    }

    for uid in sorted(user_ids):
        split = splits_map[uid]
        arch = USER_ARCHETYPES[int(rng.choice(len(USER_ARCHETYPES), p=arch_weights))]
        events = simulate_user_events(
            rng, uid, split, arch, products_by_cat, products, base_start, base_end
        )

        if split == "train":
            for e in events:
                train_product_stats[e["product_id"]][e["event_type"]] += 1
            sess = sessionize_events(events)
            session_rows.extend(sess)
            user_feature_rows.append(build_user_feature_row(uid, split, events, sess, base_end))
            interaction_rows.extend(aggregate_interactions(events, split, "full"))
        else:
            # 70% observed_history / 30% target_future (anti-leakage)
            cut_idx = max(1, int(len(events) * 0.7))
            if cut_idx >= len(events):
                cut_idx = len(events) - 1
            obs_events = events[:cut_idx]
            fut_events = events[cut_idx:]

            obs_end = obs_events[-1]["event_time"]
            obs_sess = sessionize_events(obs_events)
            session_rows.extend(obs_sess)
            user_feature_rows.append(build_user_feature_row(uid, split, obs_events, obs_sess, obs_end))
            interaction_rows.extend(aggregate_interactions(obs_events, split, "observed_history"))
            interaction_rows.extend(aggregate_interactions(fut_events, split, "target_future"))

    # 1. products_meta.parquet
    prod_rows = []
    for p in products:
        st = train_product_stats[p["product_id"]]
        prod_rows.append(
            {
                "product_id": p["product_id"],
                "category_id": p["category_id"],
                "category_code": p["category_code"],
                "brand": p["brand"],
                "price": p["price"],
                "total_views": st["view"],
                "total_carts": st["cart"],
                "total_purchases": st["purchase"],
            }
        )
    df_products = pl.DataFrame(
        prod_rows,
        schema={
            "product_id": pl.Int64,
            "category_id": pl.Int64,
            "category_code": pl.String,
            "brand": pl.String,
            "price": pl.Float64,
            "total_views": pl.Int64,
            "total_carts": pl.Int64,
            "total_purchases": pl.Int64,
        },
    )
    df_products.write_parquet(out_dir / "products_meta.parquet", compression="snappy")

    # 2. users_features.parquet
    df_users = pl.DataFrame(
        user_feature_rows,
        schema={
            "user_id": pl.Int64,
            "split": pl.String,
            "recency_days": pl.Float64,
            "frequency_sessions": pl.Int64,
            "monetary_total": pl.Float64,
            "total_events": pl.Int64,
            "view_count": pl.Int64,
            "cart_count": pl.Int64,
            "purchase_count": pl.Int64,
            "cart_abandonment_rate": pl.Float64,
            "avg_session_duration_mins": pl.Float64,
            "unique_items_count": pl.Int64,
            "top_category": pl.String,
        },
    )
    df_users.write_parquet(out_dir / "users_features.parquet", compression="snappy")

    # 3. sessions_baskets.parquet
    df_sessions = pl.DataFrame(
        session_rows,
        schema={
            "session_id": pl.String,
            "user_id": pl.Int64,
            "split": pl.String,
            "session_start": pl.Datetime("us", "UTC"),
            "session_end": pl.Datetime("us", "UTC"),
            "duration_seconds": pl.Float64,
            "items_basket": pl.List(pl.Int64),
            "categories_basket": pl.List(pl.String),
            "item_sequence": pl.List(pl.Int64),
            "has_purchase": pl.Boolean,
        },
    )
    df_sessions.write_parquet(out_dir / "sessions_baskets.parquet", compression="snappy")

    # 4. interactions_split.parquet
    df_interactions = pl.DataFrame(
        interaction_rows,
        schema={
            "user_id": pl.Int64,
            "product_id": pl.Int64,
            "split": pl.String,
            "split_part": pl.String,
            "interaction_score": pl.Float64,
            "event_counts": pl.Int32,
            "last_event_time": pl.Datetime("us", "UTC"),
        },
    )
    df_interactions.write_parquet(out_dir / "interactions_split.parquet", compression="snappy")

    print(f"[OK] Generated mock dataset in '{out_dir}':")
    print(f"  - products_meta.parquet      : {df_products.height:,} rows")
    print(f"  - users_features.parquet     : {df_users.height:,} rows")
    print(f"  - sessions_baskets.parquet   : {df_sessions.height:,} rows")
    print(f"  - interactions_split.parquet : {df_interactions.height:,} rows")


if __name__ == "__main__":
    main()
