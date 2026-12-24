# Báo cáo Kỹ thuật Module Step 6 (Tầng 2): Hệ khuyến nghị LightGBM Reranker Đa đặc trưng

**Người thực hiện:** Nguyễn Công Anh (Thành viên 2 — TV2)  
**Đầu vào:** `data/recs/candidates_val_test.parquet`, `data/processed/users_features.parquet`, `data/clustering/user_clusters.parquet`, `data/processed/products_meta.parquet`, `data/processed/interactions_split.parquet`  
**Đầu ra:** `data/recs/recs_lgbm.parquet`, cập nhật duy nhất `model_name == 'lightgbm'` trong `data/recs/recs_output.parquet`, `data/recs/lgbm_reranker.pkl`, bộ biểu đồ tại `data/recs/figures/`

---

## 1. Động lực & Kiến trúc Hệ Khuyến nghị Đa tầng (Two-Stage Recommender Architecture)

Trong các hệ thống khuyến nghị thương mại điện tử quy mô lớn, các mô hình Truy xuất Tầng 1 (Stage-1 Retrieval như Item-based Collaborative Filtering, Alternating Least Squares — ALS, hoặc luật kết hợp FP-Growth) có ưu điểm tốc độ nhanh trên không gian hàng chục nghìn sản phẩm nhưng bị giới hạn bởi biểu diễn tích vô hướng tuyến tính và chưa khai thác được các tương tác phi tuyến phức tạp giữa:
- Chân dung hành vi RFM và cụm khách hàng (`cluster_id`, `distance_to_center` từ Step 4),
- Đặc trưng chuyển đổi và phân khúc giá của sản phẩm (`price`, `item_purchase_to_cart_rate`),
- Mức độ gắn kết của người dùng với ngành hàng và thương hiệu cụ thể (`user_cat_affinity`, `user_brand_affinity`).

Để giải quyết hạn chế này, **Tầng 2 (Stage-2 LightGBM Reranker)** nhận danh sách Top-50 ứng viên tiềm năng nhất từ Tầng 1 (`candidates_val_test.parquet`), xây dựng không gian **36 đặc trưng** đa chiều và xếp hạng lại (rerank) để chọn ra **Top-20 sản phẩm tối ưu nhất** cho từng người dùng tập Test.

---

## 2. Thiết kế Bảng 36 Đặc trưng Đa tầng & Cơ chế Chống Data Leakage

Toàn bộ **36 đặc trưng** được trích xuất nghiêm ngặt từ tập `train` và 70% lịch sử quan sát đầu (`split_part == 'observed_history'`) của tập `val` / `test`. Kết quả kiểm định tự động `scripts/qa_downstream.py --require-downstream` trên dữ liệu thật 80,000 users xác nhận `feature_target_independence = true` (`changed_features = []`), tuyệt đối không có thông tin nào từ 30% `target_future` lọt vào vector đặc trưng:

| Nhóm đặc trưng | Số lượng | Danh sách đặc trưng chi tiết | Ý nghĩa Kỹ thuật & Kinh doanh |
| :--- | :---: | :--- | :--- |
| **1. Điểm Tầng 1 & Tương quan Thứ hạng** | 9 | `retrieval_rank`, `item_cf_score`, `als_score`, `rule_boost_score`, `hybrid_score`, `cf_als_ratio`, `score_gap_from_top1`, `score_ratio_to_user_mean`, `rule_x_hybrid` | Đo độ mạnh tuyệt đối và độ chênh lệch tương đối của ứng viên so với ứng viên số 1 và mức trung bình trong danh sách Top-50 của cùng User. |
| **2. Ái lực Lịch sử Quan sát 70% (`observed_history`)** | 5 | `user_cat_affinity`, `user_brand_affinity`, `user_previously_interacted`, `user_item_prev_score`, `is_user_top_category` | Đo tỷ trọng điểm tương tác của User đối với ngành hàng (`category_code`), thương hiệu (`brand`) và sản phẩm đó trong 70% lịch sử đầu. |
| **3. Chân dung RFM & Cụm Khách hàng (Step 4)** | 13 | `recency_days`, `frequency_sessions`, `monetary_total`, `total_events`, `view_count`, `cart_count`, `purchase_count`, `cart_abandonment_rate`, `avg_session_duration_mins`, `unique_items_count`, `user_purchase_per_session`, `cluster_id`, `distance_to_center` | Phản ánh sức mua, tần suất hoạt động, xu hướng bỏ giỏ và vị trí của khách hàng trong cụm hành vi từ Step 4. |
| **4. Sản phẩm & Độ lệch Giá theo Cụm** | 9 | `price`, `total_views`, `total_carts`, `total_purchases`, `item_cart_to_view_rate`, `item_purchase_to_cart_rate`, `item_popularity_log`, `price_to_user_monetary_ratio`, `price_diff_from_cluster_mean` | Đo sức hút nội tại của sản phẩm trên sàn và độ tương thích giữa giá sản phẩm với mức chi tiêu của khách hàng / cụm khách hàng (`cluster_mean_price` chỉ ước lượng trên tập `val`, không gộp `test`). |

---

## 3. Chiến lược Huấn luyện Tổ hợp & Các Cải tiến Kiểm định (`AUDIT.md`)

1. **Chiến lược 5-Fold 3-Way `GroupKFold` theo `user_id` (60% Train / 20% Early-Stopping / 20% Unseen Calibration):**
   - Để tránh rò rỉ khi chọn hệ số phối hợp $\alpha$ mà vẫn tận dụng đủ 100% user của tập `val`, danh sách `user_id` được chia thành 5 fold rời rạc (tự hạ xuống 3 fold nếu số user `< 10`).
   - Ở mỗi vòng `f`: 1 fold làm tập hiệu chỉnh độc lập (`calib_idx`, hoàn toàn không dùng để fit hay early stopping), 1 fold khác làm `eval_set` cho early stopping (`es_idx`), và 3 fold còn lại dùng để huấn luyện (`tr_idx`).
   - Dự đoán `oof_calib_preds` thu được trên toàn bộ 100% user tập `val` từ đúng mô hình chưa từng nhìn thấy user đó, dùng để chọn `best_alpha`.
2. **Kết hợp Hàm mục tiêu Xếp hạng (`LambdaRank`) và Phân loại Nhị phân (`Binary Logloss`):**
   - `LGBMRanker(objective="lambdarank", metric="ndcg", eval_at=[5, 10, 20])`: Tối ưu trực tiếp thứ tự tương đối giữa các sản phẩm trong cùng một truy vấn `user_id`.
   - `LGBMClassifier(objective="binary", class_weight="balanced")`: Ước lượng xác suất tương tác tuyệt đối.
   - Cây quyết định được kiểm soát độ phức tạp chặt chẽ (`max_depth=3`, `num_leaves=7`, `min_child_samples=25`, `reg_alpha=1.0`, `reg_lambda=2.0`, `early_stopping=25`) để chống quá khớp.
3. **Chuẩn hóa Điểm đồng nhất theo từng User & Bảo toàn Benchmark TV4:**
   - Hàm `_score_fold()` chuẩn hóa `rank_pred` bằng min-max **theo từng `user_id`** thống nhất cho cả `val` calibration và `test` (thay vì chuẩn hóa toàn cục trên `test` và theo fold trên `val` như bản trước).
   - `cf_als_ratio` dùng `np.maximum(als_score, 0.0) + 1e-6` để an toàn khi tích vô hướng ALS âm.
   - Ba thành phần `lgbm_norm_score`, `als_norm_score`, `hybrid_norm_score` đều được chuẩn hóa về `[0, 1]` theo từng User, và `stage1_norm_score` được chuẩn hóa lại min-max theo từng User sau khi trộn để tránh co biên độ ở nhóm `zero_history` (nơi `als_score = 0.0`):
     $$S_{\text{stage1}}^{\text{raw}}(u, i) = 0.35 \cdot \tilde{S}_{\text{ALS}}(u, i) + 0.65 \cdot \tilde{S}_{\text{Hybrid}}(u, i), \quad S_{\text{stage1}} = \text{minmax}_u(S_{\text{stage1}}^{\text{raw}})$$
     $$S_{\text{final}}(u, i) = \alpha \cdot \tilde{S}_{\text{LGBM}}(u, i) + (1 - \alpha) \cdot S_{\text{stage1}}(u, i)$$
   - Thống kê `cluster_mean_price` chỉ được tính trên `val` (hoặc truyền vào từ ngoài), không gộp chung `val` và `test`.
   - Khi ghi `data/recs/recs_output.parquet`, `src/reranker_lgbm.py` **chỉ cập nhật/append dòng `model_name == 'lightgbm'`**, giữ nguyên kết quả độc lập của `popularity`, `item_cf`, `als`, `hybrid` do Leader và TV4 xuất ra.

---

## 4. Kết quả Thực nghiệm

### 4.1. Kết quả chính thức trên Tập dữ liệu Thật 80,000 Users (8,000 Test Users)
Nguồn: `AUDIT.md` & `report/final_report.tex` (đánh giá tại $K=10$ qua `src/evaluate.py`, trước khi áp dụng các chỉnh sửa tách `val_calib`/chuẩn hóa lại thang điểm):

| Nhóm user | Mô hình | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`all` (8,000)** | **`lightgbm`** | **0.0198** | **0.0924** | **0.0611** | **0.1655** |
| `all` (8,000) | `hybrid` | 0.0185 | 0.0871 | 0.0573 | 0.1548 |
| `all` (8,000) | `als` | 0.0161 | 0.0765 | 0.0502 | 0.1355 |
| `all` (8,000) | `item_cf` | 0.0145 | 0.0724 | 0.0477 | 0.1244 |
| `all` (8,000) | `popularity` | 0.0114 | 0.0579 | 0.0367 | 0.1018 |
| **`cold_start` ($\le 3$, 4,373)** | **`lightgbm`** | **0.0125** | **0.1098** | **0.0632** | **0.1214** |
| `cold_start` ($\le 3$, 4,373) | `hybrid` | 0.0118 | 0.1048 | 0.0598 | 0.1148 |
| `cold_start` ($\le 3$, 4,373) | `popularity` | 0.0084 | 0.0768 | 0.0437 | 0.0832 |
| **`active_users` ($>3$, 3,627)** | **`lightgbm`** | **0.0285** | **0.0714** | **0.0587** | **0.2186** |
| `active_users` ($>3$, 3,627) | `hybrid` | 0.0266 | 0.0657 | 0.0542 | 0.2029 |
| `active_users` ($>3$, 3,627) | `popularity` | 0.0151 | 0.0350 | 0.0283 | 0.1241 |

*Ghi chú: Trên dữ liệu thật 80k users, `lightgbm` cải thiện **+66.4% `NDCG@10`** và **+62.7% `HitRate@10`** so với `popularity`, đồng thời sinh ra **6,039** dòng giải thích theo mẫu `"Luật cụm ..."`. Sau khi nhận lại `candidates_val_test.parquet` mới từ TV4 (trên bộ 80k), cần chạy lại `src/reranker_lgbm.py` để cập nhật bảng điểm mới nhất sau các sửa đổi `AUDIT.md`.*

### 4.2. Kiểm thử Pipeline trên Dữ liệu Mock Cục bộ (1,000 Users)
Trên môi trường cục bộ chưa có 4 file `.parquet` 80k thật, pipeline `src/reranker_lgbm.py` được kiểm chứng chạy xanh trên bộ mock 1,000 users (100 Test users) bằng `scripts/verify_schema.py --stage recs` và `check_feature_target_independence` (đạt `feature_count = 36`, `feature_target_independence = True`, `changed_features = []`).

---

## 5. Giải thích Mô hình (Feature Importance & Explainable Recommendations)

1. **Nhóm đặc trưng quan trọng nhất:** Kết quả trích xuất Feature Importance (`data/recs/figures/01_lgbm_feature_importance.png`) cho thấy các đặc trưng đóng góp lớn nhất gồm:
   - Ái lực lịch sử và tương tác trước đó (`user_item_prev_score`, `user_cat_affinity`, `user_brand_affinity`),
   - Tín hiệu Tầng 1 và tương quan trong Top-50 (`als_score`, `hybrid_score`, `score_gap_from_top1`, `cf_als_ratio`),
   - Tín hiệu phân cụm và độ lệch giá (`distance_to_center`, `price_diff_from_cluster_mean`, `price_to_user_monetary_ratio`).
2. **Tự động sinh lời giải thích (`explanation`) cho Streamlit UI (Step 7):** Mỗi gợi ý trong `recs_lgbm.parquet` và `recs_output.parquet` được gán nhãn giải thích tường minh (ví dụ: *"Luật cụm VIP_High_Spenders (Rule=0.82)"*, *"Khớp ngành hàng ưa thích (electronics.smartphone)"*, *"Lọc cộng tác ALS + Cụm Regular_Active_Buyers"*).
