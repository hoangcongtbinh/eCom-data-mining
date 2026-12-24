# Tài liệu Thuyết trình & Bộ Câu hỏi Bảo vệ Chuyên sâu (TV2 — Nguyễn Công Anh)

**Phạm vi phụ trách (20% Tổng trọng số Dự án):**
1. **Step 4 (10%):** Tiền xử lý RFM + So sánh K-Means / GMM / DBSCAN + Chọn $K$ tối ưu + Cluster Profiling + Tách riêng nhóm `zero_history` + Gán nhãn cụm cho tập Val/Test (`data/clustering/user_clusters.parquet`).
2. **Step 6 — Tầng 2 (7%):** Thiết kế **36 đặc trưng đa tầng** & Huấn luyện **LightGBM Reranker** (`data/recs/recs_lgbm.parquet`, cập nhật `model_name == 'lightgbm'` trong `data/recs/recs_output.parquet`).
3. **Báo cáo Kỹ thuật Step 4 & LightGBM (3%):** `report/step4_clustering_report.md` và `report/step6_lgbm_reranker_report.md`.

---

## Phần 1: Kịch bản Thuyết trình Cá nhân (Thời lượng ~3.5 – 4 phút)

### Slide 1: Phân cụm Khách hàng & Phác họa Chân dung (Step 4)
- **Vấn đề:** Dữ liệu hành vi eCommerce có độ lệch phải rất lớn (một số ít khách VIP chi tiêu gấp hàng trăm lần khách vãng lai), ranh giới nghiêm ngặt giữa Train và Val/Test, và nhóm `zero_history` (RFM toàn 0 ở Val/Test).
- **Giải pháp Kỹ thuật:**
  - Tách riêng người dùng `zero_history` (`total_events <= 0`, `has_observed_history == False`, hoặc `activity_group == 'zero_history'`) sang `cluster_id = -1`, `cluster_name = 'Zero_History_Cold_Start'`, `distance_to_center = 0.0` trước khi huấn luyện và suy luận cụm.
  - Biến đổi $\ln(1+x)$ cho 9 đặc trưng đếm/tiền tệ lệch phải; chuẩn hóa `StandardScaler` **chỉ `fit` trên 80% Train Users** có lịch sử hoạt động để chống Data Leakage tuyệt đối.
  - So sánh 3 họ thuật toán **K-Means**, **GMM** và **DBSCAN** qua 5 chỉ số: Inertia, Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz và độ đồng thuận ARI/NMI.
  - Trên bộ dữ liệu thật **80,000 users** (tham chiếu `AUDIT.md` / `final_report.tex` trước khi tách riêng `zero_history`):
    1. `Cart_Hesitant_Explorers` (46,491 users — 58.11%; gồm 1,863 val + 1,799 test `zero_history` đã được tách riêng trong bản code mới),
    2. `Casual_Window_Shoppers` (22,257 users — 27.82%),
    3. `VIP_High_Spenders` (7,470 users — 9.34%),
    4. `Regular_Active_Buyers` (3,782 users — 4.73%).

### Slide 2: Hệ Khuyến nghị Tầng 2 — LightGBM Reranker (Step 6)
- **Động lực:** Tầng 1 (ALS, Item-CF, Hybrid Rule) rút gọn hàng chục nghìn sản phẩm xuống Top-50 ứng viên, nhưng chỉ dùng tổ hợp tuyến tính đơn giản.
- **Thiết kế 36 Đặc trưng Đa tầng:** Kết hợp Điểm Tầng 1 (9 đặc trưng: `als_score`, `hybrid_score`, `score_gap_from_top1`...) + Ái lực 70% lịch sử quan sát (5 đặc trưng: `user_cat_affinity`, `user_brand_affinity`, `user_item_prev_score`...) + Chân dung RFM & Ngữ cảnh Cụm Step 4 (13 đặc trưng: `cluster_id`, `distance_to_center`...) + Sản phẩm & Độ lệch giá theo cụm (9 đặc trưng: `item_purchase_to_cart_rate`, `price_diff_from_cluster_mean` chỉ tính trên `val`...).
- **Huấn luyện & Kết quả:**
  - Dùng **5-Fold 3-Way `GroupKFold`** theo `user_id` trên tập `val` (mỗi vòng: 60% Train / 20% Early-Stopping / 20% Unseen Calibration) để chọn `best_alpha` độc lập trên 100% user tập `val`.
  - Chuẩn hóa per-user min-max `[0, 1]` đồng nhất cho `rank_pred`, `als_score`, `hybrid_score` và chuẩn hóa lại `stage1_norm_score` về `[0, 1]` (an toàn cho cả `zero_history`); chỉ cập nhật dòng `model_name == 'lightgbm'` trong `recs_output.parquet` để giữ nguyên benchmark toàn catalog của TV4.
  - Trên **8,000 Test users thật** (`AUDIT.md` / `final_report.tex`), **LightGBM Reranker** dẫn đầu toàn bộ các chỉ số ở $K=10$: **`NDCG@10 = 0.0611`**, **`HitRate@10 = 0.1655`**, **`Precision@10 = 0.0198`**, **`Recall@10 = 0.0924`** (+66.4% `NDCG@10` và +62.7% `HitRate@10` so với `popularity`).

---

## Phần 2: Bộ Câu hỏi Giảng viên Thường Hỏi Vặn & Đáp án Bảo vệ Chuẩn

### Câu 1: "Tại sao ở Step 4 em không fit StandardScaler và K-Means trên toàn bộ 100% User rồi mới chia Train/Val/Test?"
- **Trả lời:** Nếu `fit` Scaler hoặc K-Means trên toàn bộ dữ liệu hoặc dùng 100% sự kiện của Val/Test, tâm cụm và trung bình/độ lệch chuẩn sẽ bị rò rỉ thông tin từ 30% tương lai (`target_future`) của tập Val và Test (Data Leakage). Trong thực tế triển khai (Production), khi cần gợi ý cho khách hàng tại thời điểm $t$, hệ thống chỉ được phép biết lịch sử quan sát trước thời điểm $t$ (`70% observed_history`). Vì vậy, nhóm em chỉ `fit` `StandardScaler` và `KMeans` trên tập `train` (loại bỏ các user `zero_history`), sau đó dùng `.transform()` và `.predict()` để gán nhãn cụm cho `val` và `test` dựa trên 70% lịch sử đầu.

### Câu 2: "Tại sao phải tách riêng nhóm `zero_history` thành `cluster_id = -1`?"
- **Trả lời:** Ở tập Val/Test thật có 1,863 val và 1,799 test users chỉ có 1 event nên toàn bộ 70% `observed_history` đều rỗng (RFM toàn 0). Nếu đưa thẳng vào K-Means, toàn bộ 3,662 user này bị dồn chung vào Cụm 0 (`Cart_Hesitant_Explorers`), làm méo thống kê và hồ sơ hành vi của Cụm 0. Tách riêng sang `cluster_id = -1` (`Zero_History_Cold_Start`, `distance_to_center = 0.0`) giữ nguyên schema Data Contract nhưng phản ánh đúng bản chất cold-start.

### Câu 3: "Tại sao em huấn luyện LightGBM Reranker trên tập `val` (5-Fold 3-Way `GroupKFold`) mà không huấn luyện trên tập `train`?"
- **Trả lời:** Tập `train` đã được sử dụng để huấn luyện các mô hình Tầng 1 (Item-CF, ALS, FP-Growth Rules) và thống kê sản phẩm (`products_meta.parquet`). Nếu lấy chính tập `train` để sinh điểm `als_score`, `item_cf_score` và nhãn `is_hit`, các điểm Tầng 1 sẽ cao thiên lệch (in-sample overfitting). Tập `val` có cấu trúc giống hệt `test` (70% `observed_history` → 30% `target_future`). Nhóm em chia `val` theo **5-Fold 3-Way `GroupKFold`** theo `user_id` (mỗi vòng tách riêng 60% Train / 20% Early-Stopping / 20% Unseen Calibration) để dự đoán `oof_calib_preds` hoàn toàn ngoài mẫu khi hiệu chỉnh hệ số phối hợp `best_alpha`, đồng thời chỉ tính `cluster_mean_price` trên `val` để không chạm tới tập `test`.

### Câu 4: "Cột `distance_to_center` từ Step 4 đóng vai trò gì trong LightGBM Reranker ở Step 6?"
- **Trả lời:** Cột `cluster_id` chỉ cho biết khách hàng thuộc cụm nào (nhãn rời rạc), nhưng trong cùng một cụm có những khách hàng nằm ngay sát tâm cụm (rất điển hình) và có những khách hàng nằm ở vùng biên giữa hai cụm. Việc đưa `distance_to_center` (khoảng cách Euclidean trong không gian RFM chuẩn hóa tới tâm cụm) cùng với `price_diff_from_cluster_mean` vào LightGBM giúp cây quyết định biết mức độ điển hình của khách hàng trong cụm, từ đó điều chỉnh mức tin cậy vào điểm `rule_boost_score` của cụm tương ứng.

### Câu 5: "Làm sao đảm bảo so sánh giữa LightGBM Reranker và các mô hình Tầng 1 trong `recs_output.parquet` là công bằng?"
- **Trả lời:** Theo kết quả rà soát `AUDIT.md`, phiên bản mới của `src/reranker_lgbm.py` đã ngừng ghi đè các dòng `item_cf`, `als`, `hybrid` trong `recs_output.parquet`. Tầng 2 chỉ cập nhật/append đúng `model_name == 'lightgbm'`, nhờ đó kết quả benchmark toàn catalog của TV4 và Leader (`popularity`, `item_cf`, `als`, `hybrid`) được giữ nguyên hoàn toàn khi `src/evaluate.py` chấm điểm.
