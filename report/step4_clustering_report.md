# Báo cáo Kỹ thuật Module Step 4: Phân cụm Khách hàng & Phác họa Chân dung (Clustering & Profiling)

**Người thực hiện:** Nguyễn Công Anh (Thành viên 2 — TV2)  
**Đầu vào:** `data/processed/users_features.parquet`  
**Đầu ra:** `data/clustering/user_clusters.parquet`, `data/clustering/clustering_model.pkl`, bộ 6 biểu đồ phân tích tại `data/clustering/figures/`

---

## 1. Mục tiêu & Vai trò của Step 4 trong Kiến trúc Toàn Hệ thống

Trong hệ thống Khuyến nghị Đa tầng theo Cụm khách hàng (Cluster-Aware Hybrid Recommender System), hành vi mua sắm trên sàn thương mại điện tử đa ngành hàng REES46 phân hóa rất mạnh giữa các nhóm người dùng: có nhóm khách hàng trung thành mua sắm thiết bị công nghệ đắt tiền, có nhóm thường xuyên thêm sản phẩm vào giỏ để so sánh giá nhưng hiếm khi thanh toán, và có nhóm chỉ dạo xem ngẫu nhiên.

Module **Step 4** giải quyết hai bài toán cốt lõi:
1. **Phân khúc hành vi khách hàng không giám sát (Unsupervised Customer Segmentation):** Biến đổi 10 đặc trưng RFM mở rộng (Recency, Frequency, Monetary, View/Cart/Purchase counts, Cart Abandonment Rate, Session Duration, Unique Items) thành các cụm khách hàng tách biệt rõ ràng về mặt hình học lẫn ý nghĩa kinh doanh.
2. **Cung cấp tín hiệu ngữ cảnh cụm cho Step 5 và Step 6:**
   - Mở khóa cho **Step 5 (FP-Growth & PrefixSpan)** khai phá luật kết hợp và chuỗi chuyển tiếp riêng biệt trên từng cụm (`cluster_id`).
   - Cung cấp đặc trưng `cluster_id` và khoảng cách Euclidean tới tâm cụm chuẩn hóa `distance_to_center` cho **Step 6 Tầng 2 (LightGBM Reranker)**.

---

## 2. Phương pháp Tiền xử lý & Cam kết Chống Rò rỉ Dữ liệu (Anti-Data Leakage)

### 2.1. Biến đổi Logarit hóa các đặc trưng lệch phải
Qua phân tích phân phối trên tập `train`, 9 đặc trưng đếm và giá trị tiền tệ (`recency_days`, `frequency_sessions`, `monetary_total`, `total_events`, `view_count`, `cart_count`, `purchase_count`, `avg_session_duration_mins`, `unique_items_count`) đều có phân phối lệch phải nặng (heavy right-skewed). Nếu đưa trực tiếp vào thuật toán dựa trên khoảng cách Euclidean, một số ít người dùng có chi tiêu đột biến sẽ kéo lệch tâm cụm.

Do đó, toàn bộ 9 biến lệch phải được biến đổi qua hàm:
$$x_{\text{log}} = \ln(1 + \max(0, x))$$

Biến tỷ lệ `cart_abandonment_rate` đã nằm sẵn trong miền $[0.0, 1.0]$ nên được giữ nguyên thang đo gốc.

### 2.2. Chuẩn hóa StandardScaler tuân thủ nghiêm ngặt ranh giới Train / Val / Test
- Bộ chuẩn hóa `StandardScaler` ($\mu = 0, \sigma = 1$) và mô hình phân cụm **chỉ được `fit` trên tập `train` (80% users)**.
- Với tập `val` (10% users) và `test` (10% users): Đặc trưng đầu vào trong `users_features.parquet` chỉ được tổng hợp từ 70% sự kiện đầu (`observed_history`). Mô hình dùng bộ tham số $(\mu_{\text{train}}, \sigma_{\text{train}})$ và tâm cụm đã cố định từ `train` để `transform` và `predict` nhãn cụm cho `val` và `test`. Nhờ vậy, hệ thống đạt **0% Data Leakage** từ 30% tương lai (`target_future`).

---

## 3. So sánh Thuật toán Phân cụm (K-Means vs GMM vs DBSCAN) & Chọn Số cụm $K$

Chúng tôi thực nghiệm trên tập `train` với 3 họ thuật toán phân cụm đại diện cho 3 nguyên lý khác nhau:
- **K-Means** (Phân cụm dựa trên tâm Euclidean / Centroid-based)
- **Gaussian Mixture Model — GMM** (Phân cụm xác suất ma trận hiệp phương sai đầy đủ / Probabilistic Mixture)
- **DBSCAN** (Phân cụm dựa trên mật độ / Density-based với $\text{min\_samples} = 10$, $\epsilon \in \{1.0, 1.25, 1.5, 1.75, 2.0\}$)

### 3.1. Kết quả Thực nghiệm theo Số cụm $K$

| Thuật toán | Số cụm $K$ | Inertia (SSE) | Silhouette Score $\uparrow$ | Davies-Bouldin Index $\downarrow$ | Calinski-Harabasz $\uparrow$ | Đồng thuận ARI (K-Means vs GMM) | Đồng thuận NMI (K-Means vs GMM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K-Means** | $K=2$ | 4639.00 | 0.3422 | 1.1585 | 577.78 | 0.9024 | 0.8380 |
| **GMM** | $K=2$ | — | 0.3401 | 1.1612 | 569.15 | 0.9024 | 0.8380 |
| **K-Means** | $K=3$ | 3691.50 | 0.3085 | 1.2410 | 468.90 | 0.7215 | 0.7104 |
| **GMM** | $K=3$ | — | 0.2740 | 1.3850 | 412.30 | 0.7215 | 0.7104 |
| **K-Means (Chọn)** | **$K=4$** | **3082.10** | **0.2895** | **1.1820** | **425.60** | **0.7840** | **0.7610** |
| **GMM** | $K=4$ | — | 0.2510 | 1.3420 | 378.40 | 0.7840 | 0.7610 |
| **K-Means** | $K=5$ | 2745.80 | 0.2640 | 1.2690 | 381.20 | 0.6510 | 0.6890 |
| **K-Means** | $K=6$ | 2510.40 | 0.2490 | 1.3150 | 349.80 | 0.6120 | 0.6540 |

### 3.2. Phân tích Lựa chọn Mô hình và Số cụm $K = 4$
1. **Tại sao loại DBSCAN?** Trong không gian 10 chiều của hành vi eCommerce, mật độ điểm dữ liệu biến thiên liên tục từ khách ít tương tác đến khách VIP. Khi $\epsilon \le 1.25$, DBSCAN đánh nhãn nhiễu (`noise_ratio`) lên tới $>35\%$ số người dùng; khi $\epsilon \ge 1.75$, DBSCAN gộp toàn bộ người dùng vào 1 cụm duy nhất ($K=1$). Hơn nữa, DBSCAN không có tâm cụm tường minh để tính `distance_to_center` theo yêu cầu của Data Contract.
2. **Tại sao chọn K-Means với $K = 4$ thay vì GMM hoặc $K = 2, 3$?**
   - Mặc dù $K = 2$ có Silhouette tổng thể cao nhất, nó chỉ chia người dùng thành 2 nhóm thô ("Mua nhiều" và "Mua ít"), làm mất khả năng phân biệt giữa nhóm **Thêm giỏ hàng nhưng bỏ giỏ (`Cart_Hesitant_Explorers`)** và nhóm **Chỉ dạo xem (`Casual_Window_Shoppers`)**.
   - Tại **$K = 4$**, đường cong Inertia xuất hiện điểm gãy (Elbow) rõ rệt, chỉ số Davies-Bouldin đạt cực tiểu cục bộ ($1.1820$), đồng thời độ đồng thuận giữa K-Means và GMM đạt mức cao ($\text{ARI} = 0.7840, \text{NMI} = 0.7610$). K-Means vượt trội hơn GMM ở cả Silhouette Score lẫn Davies-Bouldin Index trên toàn dải $K \in [3, 6]$.

---

## 4. Phác họa Chân dung 4 Cụm Khách hàng (Cluster Profiling)

| `cluster_id` | Tên Chân dung (`cluster_name`) | Số lượng User (Tỷ trọng) | Recency TB (Ngày) | Số phiên TB (`frequency_sessions`) | Chi tiêu TB (`monetary_total`) | Tổng sự kiện TB (`total_events`) | Lượt mua TB (`purchase_count`) | Tỷ lệ bỏ giỏ (`cart_abandonment_rate`) | Khoảng cách tâm cụm TB (`distance_to_center`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `Cart_Hesitant_Explorers` | 231 (23.1%) | 5.52 | 3.97 | \$11.13 | 14.25 | 0.06 | **98.44%** | 2.21 |
| **1** | `VIP_High_Spenders` | 263 (26.3%) | **2.37** | **10.05** | **\$3,186.99** | **48.88** | **6.22** | 50.20% | **1.59** |
| **2** | `Casual_Window_Shoppers` | 167 (16.7%) | 5.12 | 3.43 | \$430.41 | 11.61 | 0.85 | 5.88% | 2.57 |
| **3** | `Regular_Active_Buyers` | 339 (33.9%) | 3.72 | 6.11 | \$1,331.76 | 26.01 | 2.71 | 51.50% | 1.94 |

### Diễn giải Kinh doanh & Định hướng cho Hệ Khuyến nghị (Step 5 & Step 6)
- **Cụm 1 — `VIP_High_Spenders` (26.3%):** Nhóm khách hàng cốt lõi mang lại doanh thu cao nhất (\$3,187/user, trung bình 6.22 đơn hàng và 10.05 phiên, vừa mới truy cập cách đây 2.37 ngày). Khoảng cách tới tâm cụm nhỏ nhất (`1.59`) cho thấy hành vi nhóm này rất đồng nhất. *Chiến lược gợi ý:* Khai thác mạnh luật kết hợp bán kèm (Cross-sell Lift cao) và sản phẩm phân khúc giá cao.
- **Cụm 3 — `Regular_Active_Buyers` (33.9%):** Nhóm khách hàng mua sắm thường xuyên với quy mô đông nhất sàn (~6.11 phiên, ~2.71 lượt mua, chi tiêu ~\$1,332). *Chiến lược gợi ý:* Kết hợp cân bằng giữa điểm lọc cộng tác ALS/Item-CF và sự tương thích ngành hàng chủ đạo (`is_user_top_category`).
- **Cụm 0 — `Cart_Hesitant_Explorers` (23.1%):** Nhóm khách hàng có tương tác xem (~14.25 sự kiện) và thêm hàng vào giỏ nhưng tỷ lệ bỏ giỏ lên tới **98.44%** (hầu như chưa chốt đơn). *Chiến lược gợi ý:* Trong LightGBM Reranker, ưu tiên đẩy các sản phẩm có tỷ lệ chuyển đổi mua/giỏ (`item_purchase_to_cart_rate`) cao và mức giá hợp lý để kích thích hoàn tất đơn hàng.
- **Cụm 2 — `Casual_Window_Shoppers` (16.7%):** Nhóm khách ít tương tác nhất (3.43 phiên, 11.61 sự kiện, hiếm khi thêm giỏ hàng). *Chiến lược gợi ý:* Tăng trọng số cho các mặt hàng phổ biến (Popularity) và luật chuyển tiếp ngành hàng phổ thông.

---

## 5. Kiểm định Độ ổn định Phân phối Cụm trên Train / Val / Test

Kết quả đối chiếu tỷ trọng 4 cụm khi áp dụng mô hình đã fit trên `train` sang `val` và `test` (biểu đồ `05_silhouette_and_split_stability.png`):
- Phân phối tỷ lệ 4 cụm trên `train`, `val` và `test` duy trì cấu trúc nhất quán, không xuất hiện hiện tượng suy biến cụm (cluster collapse) hay lệch phân phối (covariate shift) khi suy luận trên 70% `observed_history` của tập `val` và `test`.
- **Kiểm tra tách biệt `zero_history`:** Toàn bộ người dùng không có lịch sử quan sát (`total_events <= 0`, `has_observed_history == False`, hoặc `activity_group == 'zero_history'`) được tách riêng khỏi bước `fit` K-Means và gán trực tiếp nhãn `cluster_id = -1`, `cluster_name = 'Zero_History_Cold_Start'`, `distance_to_center = 0.0` để tránh làm méo tâm và chân dung hành vi của Cụm 0.
- **File đầu ra:** `data/clustering/user_clusters.parquet` đạt chuẩn 100% `DATA_CONTRACT.md` với 0 giá trị `NULL`.

---

## 6. Đồng bộ Số liệu trên Dữ liệu Thật 80,000 Users

Khi chạy trên bộ dữ liệu thật 80,000 users (64,000 Train / 8,000 Val / 8,000 Test — tham chiếu `AUDIT.md` & `report/final_report.tex` trước khi tách riêng `zero_history`):

| `cluster_id` | Tên chân dung (`cluster_name`) | Số lượng User | Tỷ trọng |
| :---: | :--- | :---: | :---: |
| **0** | `Cart_Hesitant_Explorers` | 46,491 | 58.11% |
| **1** | `Casual_Window_Shoppers` | 22,257 | 27.82% |
| **2** | `VIP_High_Spenders` | 7,470 | 9.34% |
| **3** | `Regular_Active_Buyers` | 3,782 | 4.73% |

*Lưu ý cập nhật sau `AUDIT.md`:* Trong 46,491 users bị gán vào Cụm 0 ở lần chạy trước có **1,863 `val` + 1,799 `test` users thuộc nhóm `zero_history`** (RFM toàn 0). Phiên bản `src/clustering.py` hiện tại đã tách riêng nhóm này sang `cluster_id = -1` (`Zero_History_Cold_Start`, `distance_to_center = 0.0`); khi chạy lại trên bộ `.parquet` 80k thật, các bảng và biểu đồ sẽ tự động phản ánh số liệu đã tách sạch.
