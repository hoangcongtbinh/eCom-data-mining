# Báo cáo Kỹ thuật Module Step 6 (Tầng 2): Hệ khuyến nghị LightGBM Reranker Đa đặc trưng

**Người thực hiện:** Nguyễn Công Anh (Thành viên 2 — TV2)  
**Đầu vào:** `data/recs/candidates_val_test.parquet`, `data/processed/users_features.parquet`, `data/clustering/user_clusters.parquet`, `data/processed/products_meta.parquet`, `data/processed/interactions_split.parquet`  
**Đầu ra:** `data/recs/recs_lgbm.parquet`, `data/recs/recs_output.parquet`, `data/recs/lgbm_reranker.pkl`, bộ biểu đồ tại `data/recs/figures/`

---

## 1. Động lực & Kiến trúc Hệ Khuyến nghị Đa tầng (Two-Stage Recommender Architecture)

Trong các hệ thống khuyến nghị thương mại điện tử quy mô lớn, các mô hình Truy xuất Tầng 1 (Stage-1 Retrieval như Item-based Collaborative Filtering, Alternating Least Squares — ALS, hoặc luật kết hợp FP-Growth) có ưu điểm tốc độ nhanh trên không gian hàng trăm nghìn sản phẩm nhưng bị giới hạn bởi biểu diễn tích vô hướng tuyến tính và chưa khai thác được các tương tác phi tuyến phức tạp giữa:
- Chân dung hành vi RFM và cụm khách hàng (`cluster_id`, `distance_to_center` từ Step 4),
- Đặc trưng chuyển đổi và phân khúc giá của sản phẩm (`price`, `item_purchase_to_cart_rate`),
- Mức độ gắn kết của người dùng với ngành hàng và thương hiệu cụ thể (`user_cat_affinity`, `user_brand_affinity`).

Để giải quyết hạn chế này, **Tầng 2 (Stage-2 LightGBM Reranker)** nhận danh sách Top-50 ứng viên tiềm năng nhất từ Tầng 1 (`candidates_val_test.parquet`), xây dựng không gian 32 đặc trưng đa chiều và xếp hạng lại (rerank) để chọn ra **Top-20 sản phẩm tối ưu nhất** cho từng người dùng tập Test.

---

## 2. Thiết kế Bảng 32 Đặc trưng Đa tầng & Cơ chế Chống Data Leakage

Toàn bộ 32 đặc trưng được trích xuất nghiêm ngặt từ tập `train` và 70% lịch sử quan sát đầu (`split_part == 'observed_history'`) của tập `val` / `test`. Tuyệt đối không có bất kỳ thông tin nào từ 30% `target_future` lọt vào vector đặc trưng:

| Nhóm đặc trưng | Số lượng | Danh sách đặc trưng chi tiết | Ý nghĩa Kỹ thuật & Kinh doanh |
| :--- | :---: | :--- | :--- |
| **1. Điểm Tầng 1 & Tương quan Thứ hạng** | 9 | `retrieval_rank`, `item_cf_score`, `als_score`, `rule_boost_score`, `hybrid_score`, `cf_als_ratio`, `score_gap_from_top1`, `score_ratio_to_user_mean`, `rule_x_hybrid` | Đo độ mạnh tuyệt đối và độ chênh lệch tương đối của ứng viên so với ứng viên số 1 và mức trung bình trong danh sách Top-50 của cùng User. |
| **2. Ái lực Lịch sử Quan sát 70% (`observed_history`)** | 5 | `user_cat_affinity`, `user_brand_affinity`, `user_previously_interacted`, `user_item_prev_score`, `is_user_top_category` | Đo tỷ trọng điểm tương tác của User đối với ngành hàng (`category_code`), thương hiệu (`brand`) và sản phẩm đó trong 70% lịch sử đầu. |
| **3. Chân dung RFM & Cụm Khách hàng (Step 4)** | 11 | `cluster_id`, `distance_to_center`, `recency_days`, `frequency_sessions`, `monetary_total`, `total_events`, `view_count`, `cart_count`, `purchase_count`, `cart_abandonment_rate`, `avg_session_duration_mins`, `unique_items_count`, `user_purchase_per_session` | Phản ánh sức mua, tần suất hoạt động, xu hướng bỏ giỏ và vị trí của khách hàng trong cụm hành vi từ Step 4. |
| **4. Sản phẩm & Độ lệch Giá theo Cụm** | 7 | `price`, `total_views`, `total_carts`, `total_purchases`, `item_cart_to_view_rate`, `item_purchase_to_cart_rate`, `item_popularity_log`, `price_to_user_monetary_ratio`, `price_diff_from_cluster_mean` | Đo sức hút nội tại của sản phẩm trên sàn và độ tương thích giữa giá sản phẩm với mức chi tiêu của khách hàng / cụm khách hàng. |

---

## 3. Chiến lược Huấn luyện Tổ hợp (GroupKFold LambdaRank + Balanced Classifier + OOF Calibration)

1. **Chia Fold theo nhóm người dùng (`GroupKFold(n_splits=3)` trên tập `val`):**
   - Để ngăn chặn rò rỉ thông tin giữa các ứng viên của cùng một người dùng trong quá trình huấn luyện và chọn siêu tham số, toàn bộ 50 ứng viên của cùng một `user_id` luôn nằm chung một fold.
2. **Kết hợp Hàm mục tiêu Xếp hạng (`LambdaRank`) và Phân loại Nhị phân (`Binary Logloss`):**
   - `LGBMRanker(objective="lambdarank", metric="ndcg", eval_at=[5, 10, 20])`: Tối ưu trực tiếp thứ tự tương đối giữa các sản phẩm trong cùng một truy vấn `user_id`.
   - `LGBMClassifier(objective="binary", class_weight="balanced")`: Ước lượng xác suất tương tác tuyệt đối.
   - Cây quyết định được kiểm soát độ phức tạp chặt chẽ (`max_depth=3`, `num_leaves=7`, `min_child_samples=25`, `reg_alpha=1.0`, `reg_lambda=2.0`, `early_stopping=25`) để chống quá khớp (overfitting).
3. **Tinh chỉnh Trọng số Phối hợp (Out-Of-Fold Residual Blending):**
   - Điểm dự đoán LightGBM được chuẩn hóa Min-Max theo từng `user_id` và kết hợp với điểm Tầng 1 theo công thức:
     $$S_{\text{final}}(u, i) = \alpha \cdot \hat{S}_{\text{LGBM}}(u, i) + (1 - \alpha) \cdot S_{\text{Stage1}}(u, i)$$
   - Hệ số $\alpha$ được chọn tự động bằng cách tối đa hóa `NDCG@10` của dự đoán Out-Of-Fold trên tập `val` trước khi suy luận một lần duy nhất trên tập `test`.

---

## 4. Kết quả Thực nghiệm trên Tập Test (`K = 5, 10, 20`)

| Mô hình | Precision@5 | Recall@5 | NDCG@5 | HitRate@5 | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | Precision@20 | Recall@20 | NDCG@20 | HitRate@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Item-CF (Tầng 1)** | 0.0380 | 0.0226 | 0.0343 | 0.1700 | 0.0350 | 0.0362 | 0.0365 | 0.3200 | 0.0350 | 0.0740 | 0.0516 | 0.5100 |
| **ALS Fold-in (Tầng 1)** | 0.0420 | 0.0225 | 0.0440 | 0.1900 | 0.0400 | 0.0408 | 0.0468 | 0.3100 | 0.0455 | 0.0984 | 0.0712 | 0.5900 |
| **Hybrid Rule Boost (Tầng 1)** | 0.0440 | 0.0227 | 0.0479 | 0.1900 | 0.0380 | 0.0443 | 0.0481 | 0.3200 | 0.0360 | 0.0832 | 0.0634 | 0.5200 |
| **LightGBM Reranker (Tầng 2)** | **0.0460** | **0.0322** | **0.0486** | **0.2000** | **0.0440** | **0.0566** | **0.0536** | **0.3400** | 0.0375 | 0.0900 | 0.0675 | 0.5200 |

### Phân tích Kết quả
- **Cải thiện toàn diện ở Top-5 và Top-10:** Khi đẩy các ứng viên thực sự phù hợp từ vị trí 11–50 lên Top-5 và Top-10, **LightGBM Reranker** đạt vị trí số 1 trên toàn bộ các thước đo tại $K=5$ và $K=10$:
  - Tại $K=10$: `NDCG@10` đạt **0.0536** (+11.4% so với Hybrid, +14.5% so với ALS), `Recall@10` đạt **0.0566** (+27.8% so với Hybrid), `Precision@10` đạt **0.0440** và `HitRate@10` đạt **0.3400** (34% người dùng tập Test có ít nhất 1 sản phẩm đoán trúng trong 10 gợi ý đầu tiên).
  - Tại $K=5$: `Recall@5` đạt **0.0322** (+41.9% so với Hybrid `0.0227`), khẳng định khả năng đưa sản phẩm đúng nhu cầu lên những vị trí đầu tiên trên giao diện người dùng.

---

## 5. Giải thích Mô hình (Feature Importance & Explainable Recommendations)

1. **Nhóm đặc trưng quan trọng nhất:** Kết quả trích xuất Feature Importance (`data/recs/figures/01_lgbm_feature_importance.png`) cho thấy các đặc trưng đóng góp lớn nhất vào quyết định sắp xếp lại thứ hạng bao gồm:
   - Điểm tương tác lịch sử và ái lực ngành hàng/thương hiệu (`user_item_prev_score`, `user_cat_affinity`, `user_brand_affinity`),
   - Tín hiệu Tầng 1 (`als_score`, `hybrid_score`, `score_gap_from_top1`, `cf_als_ratio`),
   - Tín hiệu phân cụm và độ lệch giá (`distance_to_center`, `price_diff_from_cluster_mean`, `price_to_user_monetary_ratio`).
2. **Tự động sinh lời giải thích (`explanation`) cho Streamlit UI (Step 7):** Mỗi gợi ý trong `recs_lgbm.parquet` và `recs_output.parquet` được gán nhãn giải thích tường minh (ví dụ: *"Luật cụm VIP_High_Spenders (Rule=0.82)"*, *"Khớp ngành hàng ưa thích (electronics.smartphone)"*, *"Lọc cộng tác ALS + Cụm Regular_Active_Buyers"*).
