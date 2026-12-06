# Báo cáo Tiến độ Tuần 3 — Step 5: Production & Integration (TV3 - Huy Hoàng)

**Trạng thái:** Hoàn thành 100% Pipeline Step 5 trên dữ liệu thật (80,000 users, 165,342 phiên `train`), đạt chuẩn `DATA_CONTRACT.md` (`verify_schema.py --stage rules` PASS).

---

## 1. Kết quả phân cụm thật (`data/clustering/user_clusters.parquet`)
Đã chạy `src/clustering.py` trên 80,000 users thật, thu được 4 cụm:
- **Cluster 0 (`Casual_Window_Shoppers`):** 22,625 users
- **Cluster 1 (`VIP_High_Spenders`):** 7,369 users
- **Cluster 2 (`Cart_Hesitant_Explorers`):** 46,202 users
- **Cluster 3 (`Regular_Active_Buyers`):** 3,804 users

---

## 2. Kết quả khai phá luật theo cụm (`src/mine_rules.py`)
Đã tối ưu `TransactionEncoder(..., sparse=True)`, lọc `Frequent Item` (`Top-300`), `min_support_item = 0.003`, `min_confidence_item = 0.1`, giới hạn 15 item gần nhất cho chuỗi tuần tự `A -> B` (`count >= 5`), và gọi `gc.collect()` sau mỗi cụm. Tổng thời gian chạy: **24 giây**.

| `cluster_id` | Tên cụm | Luật Category | Luật Item | Tổng luật kết hợp | Cặp tuần tự (`count >= 5`) |
|---:|:---|---:|---:|---:|---:|
| 0 | `Casual_Window_Shoppers` | 6 | 141 | 147 | 6,133 |
| 1 | `VIP_High_Spenders` | 2 | 78 | 80 | 4,184 |
| 2 | `Cart_Hesitant_Explorers` | 2 | 3 | 5 | 841 |
| 3 | `Regular_Active_Buyers` | 1 | 1,000 | 1,001 | 1,546 |
| **Tổng** | | **11** | **1,222** | **1,233** | **12,704** |

- **Output files:**
  - `data/rules/rules_by_cluster.parquet` (1,233 dòng, 8 cột chuẩn `DATA_CONTRACT.md`)
  - `data/rules/seq_patterns_by_cluster.parquet` (12,704 dòng, 5 cột chuẩn `DATA_CONTRACT.md`)

---

## 3. Kiểm thử tích hợp `src/rule_scorer.py` trên tập Validation thật
- **Mẫu kiểm thử:** 100 users thật từ tập `val` (`split == 'val'`, `split_part == 'observed_history'`), chấm điểm trên Top-100 sản phẩm phổ biến.
- **Tốc độ:** `75.73 ms` cho 100 users (**`0.757 ms/user`**).
- **Coverage (tỷ lệ user có `rule_boost_score > 0`):** **`52/100` (`52.0%`)**.
- **Edge cases:**
  - `observed_items = []` (`zero_history`): trả về dict điểm `0.0` cho mọi ứng viên, không lỗi.
  - `cluster_id = 999` (cụm lạ): trả về dict điểm `0.0` cho mọi ứng viên, không lỗi.

---

## 4. Hướng dẫn tích hợp cho TV4 (Minh Huy - Step 6)

### 4.1. Import và gọi `score_candidates_by_rules`
```python
from src.rule_scorer import score_candidates_by_rules

# observed_items: list[int] từ observed_history của user
# candidate_items: list[int] các ứng viên từ Item-CF / ALS
# cluster_id: int từ data/clustering/user_clusters.parquet
rule_scores: dict[int, float] = score_candidates_by_rules(
    observed_items=observed_items,
    candidate_items=candidate_items,
    cluster_id=cluster_id,
)
```

### 4.2. Đọc trực tiếp 2 file Parquet (nếu cần phân tích/hiển thị)
```python
import polars as pl

rules_df = pl.read_parquet("data/rules/rules_by_cluster.parquet")
seq_df = pl.read_parquet("data/rules/seq_patterns_by_cluster.parquet")
```
