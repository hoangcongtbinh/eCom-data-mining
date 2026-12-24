# Kế hoạch Chuyển đổi sang Global Time Split (`17 / 7 / 7` ngày) — Không Cắt Ngang Phiên & Phương án 3

Tài liệu này mô tả chi tiết hợp đồng dữ liệu mới và toàn bộ vị trí mã nguồn cần cập nhật để chuyển pipeline `eCom-data-mining` từ **User-based Split (`80/10/10` + cắt `70/30` theo event)** sang **Global Time Split thuần kiểu Shopee (`17 / 7 / 7` ngày)** với 3 nguyên tắc cốt lõi:

1. **Triệt tiêu hoàn toàn *Global Temporal Leakage*** (Val/Test chỉ nhìn sự kiện trước mốc cắt toàn cục).
2. **Cấm cắt ngang phiên tuyệt đối (*Zero Mid-session Split*):** Phiên (`> 30` phút) được tái định nghĩa trên toàn bộ dòng thời gian của mỗi user *trước* khi chia mốc; các phiên vắt qua ranh giới `00:00 UTC` (`session_start < T <= session_end`, chỉ ~6 phiên / 206,007 phiên ≈ `0.003%`) được loại bỏ khỏi split tương ứng để đồng thời bảo toàn **0% cắt ngang phiên** và **ranh giới thời gian tuyệt đối `max(observed) < T <= min(target)`**.
3. **Phương án 3 cho Catalog Tầng 1:** Đưa **100% sản phẩm đã xuất hiện trong Train (`train_interactions >= 1`, gồm cả `Frequent` và `Rare`, chỉ loại `Unseen Item`)** vào `Item-CF` / `ALS` / `Popularity`, kết hợp **Shrinkage Cosine** ($\text{sim}(i,j) = \frac{n_{ij}}{n_{ij}+\lambda}\cdot\text{cosine}(i,j)$, mặc định $\lambda = 15.0$) trong `Item-CF` để chặn triệt để hiện tượng tương đồng ảo (`Cosine = 1.0`) của sản phẩm ít tương tác, đồng thời giữ nguyên cờ `eligible_for_training` (`train_interactions >= 10`) và `item_status` để đánh giá song song **Full-target** vs **Warm-item** và kiểm định chất lượng gợi ý nhóm `Rare`.

---

## 1. Thiết kế Mốc Thời gian (`17 / 7 / 7` ngày — `2019-Oct.csv`)

Toàn bộ log tháng 10/2019 (`2019-10-01 00:00:00` → `2019-10-31 23:59:59` UTC) của mẫu `80,000` non-bot users (lấy mẫu xác định theo hash `user_id`, `seed = 42`) được chia theo 2 mốc thời gian toàn cục:

- `T_TRAIN_END = 2019-10-18 00:00:00 UTC`
- `T_VAL_END   = 2019-10-25 00:00:00 UTC`

| Split | Cửa sổ mục tiêu (`target_future`) | Lịch sử quan sát (`observed_history` / `full`) | Đối tượng user trong split | Mốc tính `recency_days` |
| :--- | :--- | :--- | :--- | :--- |
| **`train`** | — | Phiên kết thúc `< 18/10` (`01–17/10`, `split_part = "full"`) | Mọi user có $\ge 1$ phiên hoàn chỉnh trong `01–17/10` | `2019-10-18 00:00:00` |
| **`val`** | Phiên nằm trọn trong `[18/10, 25/10)` (7 ngày, tròn 1 tuần) | Phiên kết thúc `< 18/10` (17 ngày) | Mọi user có $\ge 1$ phiên hoàn chỉnh trong `18–24/10` | `2019-10-18 00:00:00` |
| **`test`** | Phiên nằm trọn trong `>= 25/10` (7 ngày, tròn 1 tuần) | Phiên kết thúc `< 25/10` (24 ngày) | Mọi user có $\ge 1$ phiên hoàn chỉnh trong `25–31/10` | `2019-10-25 00:00:00` |

### Quy tắc bất biến chống rò rỉ (Anti-Leakage Invariants)
1. **Cùng 1 `user_id` được phép xuất hiện ở cả `train`, `val`, `test`**, nhưng tại mỗi mốc chỉ nhìn thấy các phiên kết thúc **nghiêm ngặt trước mốc cắt** của split đó.
2. **Không cắt ngang phiên (Session-atomic Split):** Session (`> 30` phút) được gán trên toàn bộ dòng thời gian của từng user trước khi cắt mốc. Bất kỳ phiên nào vắt qua mốc `T_TRAIN_END` hoặc `T_VAL_END` đều không bị chặt đôi (được loại khỏi split có mốc ranh giới đó và ghi thống kê vào `step1_3_pipeline_summary.json`).
3. **User mới tinh (Cold/New User):** User có mặt ở `val` (`18–24/10`) nhưng chưa từng có phiên `< 18/10` (hoặc có mặt ở `test` `25–31/10` nhưng chưa từng có phiên `< 25/10`) vẫn được giữ nguyên với `observed_history = 0` (`activity_group = "zero_history"`).
4. **`products_meta` chống rò rỉ:** Mọi cột thống kê (`train_interactions`, `train_unique_users`, `total_views/carts/purchases`, `item_status`, `eligible_for_training`) chỉ tính trên `split == "train"`. Thuộc tính catalog (`price`, `category_code`, `brand`) ưu tiên tính trên `split == "train"`, chỉ fallback sang phần sau cho các `Unseen Item`.
5. **Ranh giới thời gian tuyệt đối trên `interactions_split` & `sessions_baskets`:**
   - `train`: mọi `last_event_time < T_TRAIN_END` và mọi `session_end < T_TRAIN_END`.
   - `val`: `observed_history < T_TRAIN_END <= target_future < T_VAL_END`; `sessions_baskets` của `val` chỉ chứa `session_end < T_TRAIN_END`.
   - `test`: `observed_history < T_VAL_END <= target_future`; `sessions_baskets` của `test` chỉ chứa `session_end < T_VAL_END`.

---

## 2. Thay đổi Hợp đồng Dữ liệu (Data Contract Delta)

| Bảng Parquet | Khóa chính cũ | Khóa chính mới | Thay đổi chính |
| :--- | :--- | :--- | :--- |
| `products_meta.parquet` | `product_id` | `product_id` *(không đổi)* | Thống kê & thuộc tính ưu tiên tính trên `train` (`< 2019-10-18`); giữ `Unseen Item` với thống kê `0` |
| `users_features.parquet` | `user_id` | **`(user_id, split)`** | 1 user có thể có tối đa 3 dòng (`train`, `val`, `test`) phản ánh RFM tại từng mốc cutoff |
| `sessions_baskets.parquet` | `session_id` | `session_id` *(prefix `{split}_`)* | Format `"{split}_{user_id}_{global_sess_idx}"`; không phiên nào vắt qua mốc cắt |
| `interactions_split.parquet` | `(user_id, product_id, split, split_part)` | `(user_id, product_id, split, split_part)` *(không đổi)* | Chia theo mốc thời gian toàn cục ở cấp độ phiên hoàn chỉnh |
| `user_clusters.parquet` | `user_id` | **`(user_id, split)`** | Fit K-Means trên `split == "train"` (warm), predict cho từng `(user_id, split)`; `zero_history` nhận `cluster_id = -1` |
| `candidates_val_test.parquet` | `(user_id, product_id, split)` | `(user_id, product_id, split)` *(không đổi)* | Catalog Tầng 1 dùng toàn bộ Train items (`>= 1`, có Shrinkage Cosine ở Item-CF) |
| `recs_output.parquet` | `(user_id, model_name, rank)` | `(user_id, model_name, rank)` *(không đổi)* | Xuất Top-20 cho toàn bộ Test users (`25–31/10`) |

---

## 3. Danh sách Các File & Thay đổi Mã nguồn

### 3.1. TV1 — Step 1–3, Verify, QA & EDA
- **`scripts/build_step1_3.py`:**
  - Thêm tham số CLI `--train-end` (mặc định `2019-10-18`) và `--val-end` (mặc định `2019-10-25`).
  - Lấy mẫu deterministic `80,000` non-bot users theo hash `user_id` (`seed = 42`).
  - Tính phiên (`> 30` phút) trên toàn bộ dòng thời gian của mỗi user **trước** khi chia mốc, xác định `(session_start, session_end)`.
  - Dựng 3 khung sự kiện `train`, `val`, `test` ở cấp độ phiên hoàn chỉnh (loại các phiên biên vắt qua mốc cắt của từng split), đặt `session_id = "{split}_{user_id}_{global_sess_idx}"`.
  - `build_user_features`: `group_by(["user_id", "split"])` cho cả `aggregates` và `session_features`, join theo `["user_id", "split"]`, tính `recency_days` theo mốc cutoff (`T_TRAIN_END` cho `train`/`val`, `T_VAL_END` cho `test`).
  - `build_products`: ưu tiên lấy `category_id`, `category_code`, `brand`, `price` từ `train` (`< T_TRAIN_END`), fallback sang toàn bộ `events` cho các `Unseen Item`; thống kê chỉ tính trên `split == "train"`.
- **`scripts/verify_step1_3.py`:**
  - Đổi check PK `users_features` sang `(user_id, split)` và check FK của `interactions_split` / `sessions_baskets` sang cặp `(user_id, split)`.
  - Thay check user-disjoint bằng check **ranh giới thời gian toàn cục** và **không có phiên nào vắt qua mốc cắt** (`train < T1`, `val obs < T1 <= val tgt < T2`, `test obs < T2 <= test tgt`).
- **`scripts/qa_downstream.py`:**
  - `check_clusters`: check trùng khóa `(user_id, split)` và join theo `["user_id", "split"]`.
  - `check_candidates`: check khóa `(user_id, split)` nằm trong Val/Test `users_features`.
  - `check_feature_target_independence`: check `is_hit` bằng 3-tuple `(user_id, product_id, split)`.
- **`scripts/eda_step1_3.py`:**
  - Lọc `train_events` theo đúng `event_time < T_TRAIN_END` (thay vì lấy cả tháng của `train_user_ids`).

### 3.2. TV2 — Step 4 Clustering & Step 6 LightGBM Reranker
- **`src/clustering.py`:**
  - Tính `profile_summary` trên `split == "train"` để không đếm lặp cùng 1 user ở 3 split.
  - Biểu đồ `05_silhouette_and_split_stability.png` so sánh tỷ lệ 4 cụm trên nhóm warm (`cluster_id >= 0`) để không bị méo bởi cột `zero_history` (`-1`).
- **`src/reranker_lgbm.py`:**
  - `build_reranker_features`: merge `users_df` và `clusters_df` theo `["user_id", "split"]`; tính `user_max_hybrid`, `user_mean_hybrid` theo `["user_id", "split"]`; group/merge toàn bộ `observed_interactions_df` (`user_total_obs`, `ucat`, `ubrand`, `uitem`) kèm `"split"`; tính `is_hit` bằng 3-tuple `(user_id, product_id, split)`.

### 3.3. TV3 — Step 5 Rules & Ablation
- **`src/mine_rules.py`:** Lọc `clusters_df` theo `pl.col("split") == "train"` trước khi join với phiên Train.
- **`scripts/eval_step5_ablation.py`:** Lọc `clusters_df` theo `pl.col("split") == split_name` trong `evaluate_split`.
- **`scripts/plot_step5_figures.py`:** Lọc `clusters_df` theo `pl.col("split") == "train"` khi vẽ phân bố cụm.

### 3.4. TV4 — Step 6 Tầng 1 & Hybrid Retrieval (Phương án 3)
- **`src/cf_als_retrieval.py`:**
  - Đổi `load_user_clusters` trả về `dict[tuple[int, str], int]` và tra cứu theo `(uid_int, split)` ở mọi điểm gọi.
  - **Phương án 3:** Thêm tham số `--min-train-interactions` (mặc định `1` → đưa toàn bộ sản phẩm đã xuất hiện trong Train `01–17/10`, gồm `Frequent` + `Rare`, vào ma trận CF/ALS/Popularity; vẫn loại 100% `Unseen Item`).
  - **Shrinkage Cosine cho `ItemCFModel`:** Thêm tham số `--cf-shrinkage` (mặc định `15.0`) tính $\text{sim}(i, j) = \frac{n_{ij}}{n_{ij} + \lambda}\cdot\text{cosine}(i, j)$ để chặn tương đồng ảo trên nhóm `Rare`.
  - Tối ưu `HybridRetriever.retrieve_for_user` tránh gọi `score_all()` 2 lần mỗi user và cập nhật chuỗi giải thích ALS.

### 3.5. Leader — Evaluation, Error Analysis & Streamlit App
- **`src/evaluate.py`:**
  - Mở rộng phân nhóm user trong `eval_metrics.parquet` gồm `all`, `warm_users` (`obs > 0`), `zero_history` (`obs == 0`), `cold_start` (`<= 3`), `active_users` (`> 3`), đồng thời in bảng đối chiếu **Full-target** vs **Warm-item (`eligible_for_training`)** và thống kê tỷ lệ gợi ý `Rare Item` (kiểm tra chống "hoang tưởng").
- **`src/error_analysis.py`:** Tách rõ nhóm `0. Zero-history (0)` và `1. Few-shot (1-3)` để không gộp chung user mới tinh với user ít tương tác.
- **`app/app.py`:**
  - Tab 1: hiển thị `users["user_id"].nunique()`, merge `users` với `clusters` sau khi lọc `split == "train"` trên `["user_id", "split"]` (tránh tích Descartes nhân 9 dòng).
  - Tab 4: lọc `split == "test"` khi tra `users` và `clusters`, cập nhật nhãn UI sang *"Lịch sử quan sát (01–24/10)"*.

---

## 4. Thứ tự Chạy lại Pipeline & Kiểm chứng

```powershell
# 1. Step 1-3: Tái tạo 4 bảng Parquet theo Global Time Split 17/7/7 (0% cắt ngang phiên)
python scripts/build_step1_3.py --overwrite --train-end 2019-10-18 --val-end 2019-10-25
python scripts/verify_step1_3.py --train-end 2019-10-18 --val-end 2019-10-25

# 2. Step 4: Phân cụm K-Means (fit trên Train 01-17/10, gán nhãn cho Train/Val/Test)
python -m src.clustering

# 3. Step 5: Khai phá luật FP-Growth & chuỗi chuyển tiếp (chỉ trên Train)
python -m src.mine_rules

# 4. Step 6 Tầng 1: Retrieval + Hybrid (Phương án 3: toàn bộ Train items + Shrinkage Cosine)
$env:OPENBLAS_NUM_THREADS="1"
python -u -m src.cf_als_retrieval --export --min-train-interactions 1 --cf-shrinkage 15.0

# 5. Step 6 Tầng 2: LightGBM Reranker
python -m src.reranker_lgbm

# 6. Đánh giá, phân tích lỗi & kiểm định QA toàn tuyến
python -m src.evaluate --recs-input data/recs/recs_output.parquet
python -m src.error_analysis
python scripts/verify_schema.py --stage all
python scripts/qa_downstream.py --require-downstream
python scripts/repro_check.py --require-downstream
```
