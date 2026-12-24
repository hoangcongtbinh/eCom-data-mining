"""
Module: rule_scorer.py
Author: Huy Hoàng (Thành viên 3 - Step 5)
Mục đích:
  Cung cấp hàm chấm điểm ứng viên candidate_items dựa trên luật kết hợp (Lift)
  và chuỗi chuyển tiếp tuần tự (Transition Probability) theo cụm khách hàng.
  Được import trực tiếp bởi Step 6 (Tầng 1 Hybrid & Tầng 2 Reranker).

Tuân thủ nghiêm ngặt DATA_CONTRACT.md:
  Signature:
    def score_candidates_by_rules(
        observed_items: list[int], 
        candidate_items: list[int], 
        cluster_id: int
    ) -> dict[int, float]:
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl


class RuleScorer:
    """
    Class quản lý cache luật FP-Growth và ma trận Sequential Transition
    để tra cứu siêu tốc trong quá trình tính điểm khuyến nghị.
    """
    _instance: RuleScorer | None = None

    def __init__(
        self,
        rules_path: str = "data/rules/rules_by_cluster.parquet",
        seq_path: str = "data/rules/seq_patterns_by_cluster.parquet",
        products_meta_path: str = "data/processed/products_meta.parquet",
    ) -> None:
        self.rules_path = rules_path
        self.seq_path = seq_path
        self.products_meta_path = products_meta_path

        # Cache cấu trúc
        # 1. Item category mapping: product_id -> category_code
        self.item_to_category: dict[int, str] = {}
        # 2. Sequential transitions: (cluster_id, source_item, target_item) -> transition_prob
        self.seq_transitions: dict[tuple[int, int, int], float] = {}
        # 3. Item-level rules: (cluster_id, consequent_item) -> list[(antecedents_frozenset, lift)]
        self.item_rules: dict[tuple[int, int], list[tuple[frozenset[int], float]]] = {}
        # 4. Category-level rules: (cluster_id, consequent_cat) -> list[(antecedents_frozenset, lift)]
        self.category_rules: dict[tuple[int, str], list[tuple[frozenset[str], float]]] = {}

        self._load_data()

    def _load_data(self) -> None:
        # 1. Load products_meta
        p_path = Path(self.products_meta_path)
        if p_path.exists():
            meta_df = pl.read_parquet(p_path).select(["product_id", "category_code"])
            for row in meta_df.iter_rows():
                pid, cat = row[0], row[1]
                if pid is not None:
                    self.item_to_category[int(pid)] = str(cat) if cat else "unknown"

        # 2. Load seq_patterns_by_cluster
        s_path = Path(self.seq_path)
        if s_path.exists():
            seq_df = pl.read_parquet(s_path)
            for row in seq_df.iter_rows(named=True):
                cid = int(row["cluster_id"])
                src = int(row["source_item"])
                tgt = int(row["target_item"])
                prob = float(row["transition_prob"])
                self.seq_transitions[(cid, src, tgt)] = max(self.seq_transitions.get((cid, src, tgt), 0.0), prob)

        # 3. Load rules_by_cluster
        r_path = Path(self.rules_path)
        if r_path.exists():
            rules_df = pl.read_parquet(r_path)
            for row in rules_df.iter_rows(named=True):
                cid = int(row["cluster_id"])
                lift = float(row["lift"])
                level = str(row["rule_level"])
                ant_str = str(row["antecedents"])
                con_str = str(row["consequents"])

                ants = [x.strip() for x in ant_str.split(",") if x.strip()]
                cons = [x.strip() for x in con_str.split(",") if x.strip()]

                if level == "item":
                    try:
                        ant_set = frozenset(int(a) for a in ants)
                        con_ids = [int(c) for c in cons]
                    except ValueError:
                        continue
                    if not ant_set:
                        continue
                    for c_id in con_ids:
                        self.item_rules.setdefault((cid, c_id), []).append((ant_set, lift))
                elif level == "category":
                    ant_set = frozenset(a for a in ants if a != "unknown")
                    if not ant_set:
                        continue
                    for c in cons:
                        if c != "unknown":
                            self.category_rules.setdefault((cid, c), []).append((ant_set, lift))

    @classmethod
    def get_instance(
        cls,
        rules_path: str = "data/rules/rules_by_cluster.parquet",
        seq_path: str = "data/rules/seq_patterns_by_cluster.parquet",
    ) -> RuleScorer:
        if (
            cls._instance is None
            or cls._instance.rules_path != rules_path
            or cls._instance.seq_path != seq_path
        ):
            cls._instance = RuleScorer(rules_path=rules_path, seq_path=seq_path)
        return cls._instance

    def score(
        self,
        observed_items: list[int],
        candidate_items: list[int],
        cluster_id: int,
        alpha_seq: float = 0.5,
        alpha_item_rule: float = 0.35,
        alpha_cat_rule: float = 0.15,
    ) -> dict[int, float]:
        """
        Tính điểm boost kết hợp giữa Sequential Transition và FP-Growth Lift.
        """
        if not candidate_items:
            return {}

        if not observed_items:
            return {int(cand): 0.0 for cand in candidate_items}

        cid = int(cluster_id)
        scores: dict[int, float] = {}

        # Lấy tập hợp observed items và category để kiểm tra điều kiện đủ (issubset) cho luật nhiều vế
        observed_set = {int(obs) for obs in observed_items}
        observed_cats = {self.item_to_category.get(obs, "unknown") for obs in observed_set}
        observed_cats.discard("unknown")
        # Lấy item gần nhất trong lịch sử cho sequential
        last_observed_item = int(observed_items[-1]) if observed_items else None

        for cand in candidate_items:
            cand_id = int(cand)
            cand_cat = self.item_to_category.get(cand_id, "unknown")

            # 1. Điểm Sequential Transition: Ưu tiên bước chuyển từ item cuối cùng hoặc max từ bất kỳ observed item
            seq_score = 0.0
            if last_observed_item is not None:
                seq_score = self.seq_transitions.get((cid, last_observed_item, cand_id), 0.0)
            # Nếu chưa có, check max trong toàn bộ observed_items
            if seq_score == 0.0:
                for obs in observed_items:
                    trans = self.seq_transitions.get((cid, obs, cand_id), 0.0)
                    if trans > seq_score:
                        seq_score = trans

            # 2. Điểm Item-level Rule Lift (bắt buộc user có ĐỦ toàn bộ item ở vế trái: ant_set.issubset(observed_set))
            item_lift = 0.0
            for ant_set, lift in self.item_rules.get((cid, cand_id), ()):
                if ant_set.issubset(observed_set) and lift > item_lift:
                    item_lift = lift

            # 3. Điểm Category-level Rule Lift (bắt buộc user có ĐỦ toàn bộ category ở vế trái)
            cat_lift = 0.0
            if cand_cat != "unknown":
                for ant_set, lift in self.category_rules.get((cid, cand_cat), ()):
                    if ant_set.issubset(observed_cats) and lift > cat_lift:
                        cat_lift = lift

            # Tổng hợp điểm rule boost: chuẩn hóa tuyến tính phần lift vượt trội max(0.0, lift - 1.0)
            norm_item_lift = max(0.0, item_lift - 1.0) if item_lift > 1.0 else 0.0
            norm_cat_lift = max(0.0, cat_lift - 1.0) if cat_lift > 1.0 else 0.0

            total_boost = (
                alpha_seq * seq_score
                + alpha_item_rule * norm_item_lift
                + alpha_cat_rule * norm_cat_lift
            )

            scores[cand_id] = round(float(total_boost), 5)

        return scores


def score_candidates_by_rules(
    observed_items: list[int],
    candidate_items: list[int],
    cluster_id: int,
    rules_path: str = "data/rules/rules_by_cluster.parquet",
    seq_path: str = "data/rules/seq_patterns_by_cluster.parquet",
) -> dict[int, float]:
    """
    Signature hàm chuẩn theo DATA_CONTRACT.md Mục 2.8:
    Trả về dict {product_id: rule_boost_score} dựa trên Lift và Transition Probability
    của cluster_id tương ứng.
    (Cho phép truyền tùy chọn rules_path / seq_path với default giữ nguyên tương thích.)
    """
    scorer = RuleScorer.get_instance(rules_path=rules_path, seq_path=seq_path)
    return scorer.score(observed_items, candidate_items, cluster_id)


if __name__ == "__main__":
    print("[*] Testing rule_scorer.py...")
    # Test mẫu
    test_obs = [1000000, 1000001]
    test_cands = [1000002, 1000003, 1000004]
    test_cid = 0
    scores = score_candidates_by_rules(test_obs, test_cands, test_cid)
    print(f"Sample scores for cluster {test_cid}:")
    print(scores)
