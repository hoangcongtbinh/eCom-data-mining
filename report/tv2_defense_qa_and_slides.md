# Tài liệu Thuyết trình & Bộ Câu hỏi Bảo vệ Chuyên sâu (TV2 — Nguyễn Công Anh)

**Phạm vi phụ trách (20% Tổng trọng số Dự án):**
1. **Step 4 (10%):** Tiền xử lý RFM + So sánh K-Means / GMM / DBSCAN + Chọn $K$ tối ưu + Cluster Profiling + Gán nhãn cụm cho tập Val/Test (`data/clustering/user_clusters.parquet`).
2. **Step 6 — Tầng 2 (7%):** Thiết kế 32 đặc trưng đa tầng & Huấn luyện **LightGBM Reranker** (`data/recs/recs_lgbm.parquet`, `data/recs/recs_output.parquet`).
3. **Báo cáo Kỹ thuật Step 4 & LightGBM (3%):** `report/step4_clustering_report.md` và `report/step6_lgbm_reranker_report.md`.

---

## Phần 1: Kịch bản Thuyết trình Cá nhân (Thời lượng ~3.5 – 4 phút)

### Slide 1: Phân cụm Khách hàng & Phác họa Chân dung (Step 4)
- **Vấn đề:** Dữ liệu hành vi eCommerce có độ lệch phải rất lớn (một số ít khách VIP chi tiêu gấp hàng trăm lần khách vãng lai) và ranh giới nghiêm ngặt giữa tập Train và Val/Test.
- **Giải pháp Kỹ thuật:**
  - Biến đổi $\ln(1+x)$ cho 9 đặc trưng đếm/tiền tệ lệch phải; chuẩn hóa `StandardScaler` **chỉ `fit` trên 80% Train Users** để chống Data Leakage tuyệt đối.
  - So sánh 3 họ thuật toán **K-Means**, **GMM** và **DBSCAN** qua 5 chỉ số: Inertia, Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz và độ đồng thuận ARI/NMI.
  - Chọn **K-Means với $K=4$** (Davies-Bouldin cực tiểu cục bộ $1.1820$, độ đồng thuận ARI với GMM đạt $0.7840$), tách biệt rõ 4 chân dung khách hàng:
    1. `VIP_High_Spenders` (26.3% — chi tiêu TB \$3,187, ~6.22 đơn hàng),
    2. `Regular_Active_Buyers` (33.9% — khách mua đều đặn, ~2.71 đơn hàng),
    3. `Cart_Hesitant_Explorers` (23.1% — tỷ lệ bỏ giỏ 98.4%, cần kích cầu chuyển đổi),
    4. `Casual_Window_Shoppers` (16.7% — khách dạo xem ít tương tác).

### Slide 2: Hệ Khuyến nghị Tầng 2 — LightGBM Reranker (Step 6)
- **Động lực:** Tầng 1 (ALS, Item-CF, Hybrid Rule) rút gọn hàng trăm nghìn sản phẩm xuống Top-50 ứng viên, nhưng chỉ dùng tổ hợp tuyến tính đơn giản.
- **Thiết kế 32 Đặc trưng Đa tầng:** Kết hợp Điểm Tầng 1 (`als_score`, `hybrid_score`, `score_gap_from_top1`) + Ái lực 70% lịch sử quan sát (`user_cat_affinity`, `user_brand_affinity`, `user_item_prev_score`) + Ngữ cảnh Cụm Step 4 (`cluster_id`, `distance_to_center`, `price_diff_from_cluster_mean`) + Tỷ lệ chuyển đổi sản phẩm (`item_purchase_to_cart_rate`).
- **Huấn luyện & Kết quả:**
  - Dùng `GroupKFold(n_splits=3)` theo `user_id` trên tập `val`, kết hợp `LGBMRanker (LambdaRank)` và `LGBMClassifier` cùng hiệu chỉnh Out-Of-Fold.
  - Trên tập `test`, **LightGBM Reranker** dẫn đầu toàn bộ các chỉ số ở Top-5 và Top-10: nâng `NDCG@10` lên **0.0536 (+11.4% so với Hybrid)**, `Recall@10` lên **0.0566 (+27.8% so với Hybrid)** và `HitRate@10` đạt **34.0%**.

---

## Phần 2: Bộ Câu hỏi Giảng viên Thường Hỏi Vặn & Đáp án Bảo vệ Chuẩn

### Câu 1: "Tại sao ở Step 4 em không fit StandardScaler và K-Means trên toàn bộ 100% User rồi mới chia Train/Val/Test?"
- **Trả lời:** Nếu `fit` Scaler hoặc K-Means trên toàn bộ dữ liệu hoặc dùng 100% sự kiện của Val/Test, tâm cụm và trung bình/độ lệch chuẩn sẽ bị rò rỉ thông tin từ 30% tương lai (`target_future`) của tập Val và Test (Data Leakage). Trong thực tế triển khai (Production), khi cần gợi ý cho khách hàng tại thời điểm $t$, hệ thống chỉ được phép biết lịch sử quan sát trước thời điểm $t$ (`70% observed_history`). Vì vậy, nhóm em chỉ `fit` `StandardScaler` và `KMeans` trên tập `train`, sau đó dùng hàm `.transform()` và `.predict()` để gán nhãn cụm cho `val` và `test` dựa trên 70% lịch sử đầu. Chúng em cũng đã kiểm định phân phối tỷ lệ 4 cụm giữa Train, Val và Test (biểu đồ 05) để chứng minh không có hiện tượng lệch phân phối (Data Drift).

### Câu 2: "Tại sao Silhouette Score tại $K=2$ ($0.3422$) cao hơn tại $K=4$ ($0.2895$) nhưng em lại chọn $K=4$?"
- **Trả lời:** Trong bài toán phân khúc khách hàng thương mại điện tử để cá nhân hóa luật kết hợp (Step 5) và Reranker (Step 6), nếu chọn $K=2$ thì dữ liệu chỉ tách thành 2 nhóm thô là "Tương tác nhiều" và "Tương tác ít". Khi đó, nhóm khách hàng rất quan trọng về mặt kinh doanh là **`Cart_Hesitant_Explorers` (nhóm xem và bỏ vào giỏ rất nhiều nhưng tỷ lệ bỏ giỏ tới 98.4%)** bị gộp lẫn vào nhóm **`Casual_Window_Shoppers` (nhóm chỉ xem chứ không bỏ giỏ)**. Tại $K=4$, đường cong Inertia có điểm gãy Elbow rõ rệt, chỉ số Davies-Bouldin đạt cực tiểu cục bộ ($1.1820$ so với $1.2410$ ở $K=3$ và $1.2690$ ở $K=5$), đồng thời tách bạch được 4 chân dung có hành vi giỏ hàng hoàn toàn khác nhau để khai phá luật FP-Growth riêng cho từng cụm.

### Câu 3: "Tại sao em huấn luyện LightGBM Reranker trên tập `val` (bằng GroupKFold) mà không huấn luyện trên tập `train`?"
- **Trả lời:** Đây là nguyên tắc chống Overfitting kinh điển của kiến trúc Hệ khuyến nghị 2 tầng (Two-Stage Stacking/Reranking):
  - Tập `train` đã được sử dụng để huấn luyện các mô hình Tầng 1 (Item-CF, ALS, FP-Growth Rules) và tính thống kê sản phẩm (`products_meta.parquet`). Nếu lấy chính tập `train` để sinh điểm `als_score`, `item_cf_score` và nhãn `is_hit`, các điểm Tầng 1 trên `train` sẽ cao một cách thiên lệch (in-sample overfitting) so với khi dự đoán trên người dùng mới (`val`/`test`).
  - Trong khi đó, tập `val` có cấu trúc giống hệt tập `test`: dùng 70% `observed_history` để sinh ứng viên Top-50 từ Tầng 1 và dùng 30% `target_future` làm nhãn `is_hit`. Bằng cách áp dụng `GroupKFold(n_splits=3)` theo `user_id` trên tập `val`, mô hình LightGBM học được chính xác mối quan hệ giữa điểm dự đoán Tầng 1 ngoài mẫu (out-of-sample) và xác suất mua hàng thực tế ở tương lai mà không hề chạm tới tập `test`.

### Câu 4: "Cột `distance_to_center` từ Step 4 đóng vai trò gì trong LightGBM Reranker ở Step 6?"
- **Trả lời:** Cột `cluster_id` chỉ cho biết khách hàng thuộc cụm nào (nhãn rời rạc), nhưng trong cùng một cụm có những khách hàng nằm ngay sát tâm cụm (điển hình 100% cho cụm đó) và có những khách hàng nằm ở vùng biên giữa hai cụm. Việc đưa `distance_to_center` (khoảng cách Euclidean trong không gian RFM chuẩn hóa tới tâm cụm) cùng với `price_diff_from_cluster_mean` vào LightGBM giúp cây quyết định biết được mức độ "điển hình" của khách hàng trong cụm đó, từ đó điều chỉnh trọng số tin cậy vào điểm `rule_boost_score` của cụm tương ứng.
