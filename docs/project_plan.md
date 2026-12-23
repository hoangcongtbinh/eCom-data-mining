# Kế hoạch Dự án & Phân việc theo Tuần (Tuần 11 – Tuần 15/16)

**Đề tài:** Khai phá hành vi mua sắm eCommerce & Hệ khuyến nghị Hybrid theo cụm khách hàng (REES46 `2019-Oct.csv` — Full Option).  
**Nhóm:** 5 thành viên:
- **Leader:** Hoàng Công
- **TV1:** Hải Anh
- **TV2:** Công Anh
- **TV3:** Huy Hoàng
- **TV4:** Minh Huy

**Thời lượng:** 5 tuần (Tuần 11 → Tuần 15–16).  
**Chiến lược chia dữ liệu (Chốt cứng):** `80% Train Users` (100% lịch sử) / `10% Val Users` & `10% Test Users` (`70% observed_history` → `30% target_future`, chống Data Leakage tuyệt đối).

---

## 1. Bảng Trọng số Đóng góp (Chuẩn 100% — Dùng để chốt công bằng & bảo vệ khi bị vặn)

Mặc định khi cả 5 người hoàn thành đúng hạn và đủ Deliverables, tổng trọng số chia đều **20% / người** (cân bằng tuyệt đối). Mỗi % đều gắn liền với **bằng chứng định lượng (GitHub PR + file `.parquet` + phần báo cáo)**.

| Thành viên | Tổng % | Bóc tách chi tiết từng hạng mục (% trọng số) | Bằng chứng nghiệm thu (Evidence) |
| :--- | :---: | :--- | :--- |
| **Hoàng Công (Leader)** | **20%** | • Setup GitHub + Data Contract (**2%**) <br>• EDA trực quan hóa Step 2 (**3%**) <br>• Step 6: `evaluate.py` + Popularity Baseline + Error/Cold-Start Analysis (**5%**) <br>• Step 7: Streamlit Backtesting App (**6%**) <br>• Slide bảo vệ + Tổng hợp Báo cáo LaTeX (**4%**) | Repo chuẩn, `DATA_CONTRACT.md`, `evaluate.py`, `app.py`, Slide, file PDF LaTeX |
| **Hải Anh (TV1)** | **20%** | • Đọc stream `2019-Oct.csv` bằng DuckDB/Polars, chuẩn hóa dữ liệu và gắn cờ Bot/Crawler (**5%**) <br>• Giữ User ít event và Rare/Unseen Item để đánh giá cold-start <br>• Tái định nghĩa phiên >30p + So sánh session gốc (**4%**) <br>• Chia 80/10/10 chống Leakage + Xuất 4 file `.parquet` (**8%**) <br>• QA dữ liệu toàn pipeline + Báo cáo module Step 1–3 (**3%**) | Script ETL, 4 file `.parquet` sạch, bảng thống kê trước/sau lọc, PR báo cáo |
| **Công Anh (TV2)** | **20%** | • Step 4: Tiền xử lý RFM + So sánh K-Means/GMM/DBSCAN + Elbow/Silhouette (**5%**) <br>• Cluster Profiling + Gán nhãn cụm cho Val/Test (**5%**) <br>• Step 6 (Tầng 2): Feature Engineering & Train **LightGBM Reranker** (**7%**) <br>• Báo cáo module Step 4 & LightGBM (**3%**) | `user_clusters.parquet`, model `.pkl`, `recs_lgbm.parquet`, biểu đồ Profiling, PR báo cáo |
| **Huy Hoàng (TV3)** | **20%** | • Step 5: FP-Growth theo từng cụm + Phân tích khác biệt cụm (**8%**) <br>• Sequential Pattern (`PrefixSpan` / Next-Item Transition `A → B`) (**6%**) <br>• Viết module `rule_scorer.py` tích hợp Step 6 (**3%**) <br>• Báo cáo module Step 5 (**3%**) | `rules_by_cluster.parquet`, `seq_patterns_by_cluster.parquet`, `rule_scorer.py`, PR báo cáo |
| **Minh Huy (TV4)** | **20%** | • Step 6: Item-based CF (Cosine Similarity ma trận thưa) (**5%**) <br>• ALS với Fold-in (`recalculate_user=True`) (**6%**) <br>• Hybrid Rule Boost + Cold-Start Fallback + Xuất Top-50 ứng viên (**6%**) <br>• Báo cáo module Step 6 (Tầng 1 & Hybrid) (**3%**) | `candidates_val_test.parquet`, `recs_output.parquet` (mô hình `item_cf`/`als`/`hybrid`), `eval_metrics.parquet`, PR báo cáo |

> [!IMPORTANT]
> **Quy tắc điều chỉnh trọng số (Khi có người trễ hạn / phải gánh hộ):**
> 1. Mọi đầu việc được nghiệm thu qua **Pull Request trên GitHub** tại các mốc họp chuyển pha.
> 2. Nếu thành viên nộp muộn không báo trước hoặc xuất file sai Data Contract buộc thành viên khác phải làm thay → phần `%` của hạng mục đó được **chuyển trực tiếp sang người làm thay**.
> 3. Bảng đóng góp cuối cùng (kèm thống kê PR/Deliverables) có thể đính kèm ở trang cuối Slide hoặc Phụ lục Báo cáo để minh bạch hoàn toàn với giảng viên.

---

## 2. Bảng Mô tả Chi tiết & Phân công theo Từng Step (Step 1 → Step 7)

Dưới đây là chi tiết kỹ thuật của từng Step trong đồ án: làm cái gì, dùng công cụ/thuật toán nào, ai chịu trách nhiệm chính, đầu vào (Input) và đầu ra (Deliverables).

| Step | Tên Bước / Module | Nội dung thực hiện chi tiết | Người phụ trách | Công cụ & Kỹ thuật | Input | Deliverables (Output) |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| **Step 1** | **Hiểu & Làm sạch Dữ liệu (EDA & Data Cleaning)** | • Đọc stream file `2019-Oct.csv` (5.67 GB).<br>• Kiểm tra schema, null, khoảng thời gian, phân phối `event_type` (`view`, `cart`, `purchase`, `remove_from_cart`).<br>• Chuẩn hóa kiểu dữ liệu và loại dòng thực sự lỗi.<br>• Gắn cờ Bot/Crawler bằng heuristic hành vi bảo thủ (`>=100` event & `>=50` event/`user_session` gốc); giữ cờ audit và loại User bị cờ khỏi bốn bảng mô hình.<br>• Giữ toàn bộ non-bot User (gồm cold-start `< 5` event) và Rare/Unseen Item để đánh giá cold-start; gắn cờ `item_status` / `eligible_for_training` (`train_interactions >= 10`) và không áp dụng K-core mặc định tại Step 1.<br>• EDA phễu chuyển đổi, giờ cao điểm, top ngành hàng. | **Hải Anh (TV1)**<br>*(Hoàng Công phụ EDA trực quan)* | DuckDB / Polars, Pandas, Seaborn, Plotly | `2019-Oct.csv` (Raw) | Script ETL làm sạch, bảng thống kê trước/sau lọc, bộ biểu đồ EDA tổng quan |
| **Step 2** | **Tái định nghĩa Phiên (Sessionization)** | • Tính khoảng nghỉ giữa 2 sự kiện liên tiếp của cùng 1 user.<br>• Ngắt phiên mới nếu khoảng nghỉ $> 30$ phút.<br>• So sánh thống kê (số lượng phiên, thời lượng trung bình) giữa phiên tự định nghĩa vs cột `user_session` gốc của REES46. | **Hải Anh (TV1)**<br>*(Hoàng Công vẽ chart so sánh)* | DuckDB Window Functions / Polars | Dữ liệu sạch sau Step 1 | Cột `session_id` chuẩn hóa, bảng/biểu đồ so sánh phân phối phiên cũ vs mới |
| **Step 3** | **Biến đổi Đa góc nhìn & Chia tập chống Rò rỉ (Feature Engineering & Splitting)** | • Lấy mẫu 80k non-bot Users bằng hash deterministic của `user_id` (Polars, seed 42; giữ trọn vẹn lịch sử tháng 10 hợp lệ sau Bot audit, gồm user ít event).<br>• **Chia cứng User:** 80% Train (100% lịch sử), 10% Val & 10% Test.<br>• Với Val/Test: Cắt 70% đầu làm `observed_history`, 30% cuối làm `target_future` (giữ nguyên Rare/Unseen Item trong `target_future`).<br>• Xác định `is_active_user` / `activity_group` sau khi chia theo lịch sử được phép; giữ nhóm cold-start.<br>• Tính `item_status` và `eligible_for_training` chỉ từ Train; giữ Rare/Unseen trong target.<br>• Trích xuất 4 bảng dữ liệu sạch. *(Lưu ý: Bảng User Features của Val/Test chỉ tính trên 70% observed history để chống Data Leakage tuyệt đối).* | **Hải Anh (TV1)**<br>*(Hoàng Công chốt Data Contract)* | DuckDB / Polars, Polars hash deterministic | Dữ liệu sau Sessionization | **4 file Parquet chuẩn:**<br>1. `products_meta.parquet`<br>2. `users_features.parquet`<br>3. `sessions_baskets.parquet`<br>4. `interactions_split.parquet` |
| **Step 4** | **Phân cụm Khách hàng & Phác họa Chân dung (Clustering & Profiling)** | • Tiền xử lý RFM (log-transform phân phối lệch, scaling).<br>• Huấn luyện và so sánh: **K-Means**, **GMM**, **DBSCAN** trên tập Train.<br>• Chọn số cụm $K$ tối ưu bằng **Elbow Method**, **Silhouette Score**, Davies-Bouldin Index; trực quan 2D bằng PCA/UMAP.<br>• **Cluster Profiling:** Đặt tên và vẽ biểu đồ Radar chân dung từng nhóm khách (VIP, săn sale, dạo xem...).<br>• Dùng mô hình đã fit để gán nhãn cụm cho tập Val và Test dựa trên 70% lịch sử đầu. | **Công Anh (TV2)** | Scikit-learn (`KMeans`, `GaussianMixture`, `DBSCAN`, `PCA`), Yellowbrick | `users_features.parquet` (Train) | `user_clusters.parquet` (`user_id, split, cluster_id, cluster_name`), file model `.pkl`, bộ biểu đồ Profiling |
| **Step 5** | **Khai phá Mẫu kết hợp & Chuỗi tuần tự theo Cụm (Association & Sequential Rules)** | • **Nhánh 1 (FP-Growth):** Khai phá luật kết hợp giỏ hàng theo từng cụm khách hàng (ở mức ngành hàng `category_code` và top sản phẩm). Lọc luật qua `Support`, `Confidence`, `Lift`.<br>• **Nhánh 2 (Sequential Pattern):** Khai phá chuỗi hành vi tuần tự (`A → B → C`) trong phiên và giữa các phiên bằng `PrefixSpan` / Ma trận chuyển tiếp xác suất `Next-Item Transition`.<br>• Đóng gói hàm tra cứu/tính điểm luật để cắm sang Step 6. | **Huy Hoàng (TV3)** | `mlxtend` (fpgrowth, association_rules), `prefixspan` | `sessions_baskets.parquet` + `user_clusters.parquet` | `rules_by_cluster.parquet`, `seq_patterns_by_cluster.parquet`, module helper `src/rule_scorer.py` |
| **Step 6** | **Hệ khuyến nghị Đa tầng & Đánh giá (Recommender System & Evaluation)** | • **Đánh giá chuẩn:** Viết framework chấm điểm (`Precision@K`, `Recall@K`, `NDCG@K`, `HitRate@K` tại $K=5, 10, 20$). Chạy **Popularity Baseline**.<br>• **Tầng 1 (Retrieval & CF):** Huấn luyện **Item-based CF** (Cosine ma trận thưa) và **ALS với Fold-in** (`implicit`, dùng `recalculate_user=True` suy luận tức thời cho 70% lịch sử của Test User).<br>• **Hybrid Rule Boost:** Trộn điểm CF/ALS với điểm Lift luật Step 5 theo cụm; cơ chế Fallback cho Cold-start.<br>• **Tầng 2 (Reranker):** Dùng **LightGBM Reranker** xếp hạng lại Top-50 ứng viên dựa trên đa đặc trưng (User, Item, Cụm, điểm ALS, điểm CF, điểm Luật).<br>• **Phân tích lỗi:** So sánh chuyên sâu trên nhóm Cold-start vs Active. | • **Minh Huy (TV4):** Tầng 1 (Item-CF, ALS Fold-in, Hybrid)<br>• **Công Anh (TV2):** Tầng 2 (LightGBM Reranker)<br>• **Hoàng Công (Leader):** Framework `evaluate.py`, Baseline & Error Analysis | `implicit` (ALS), `scipy.sparse`, `lightgbm`, `scikit-learn` | `interactions_split.parquet`, `user_clusters.parquet`, `rules_by_cluster.parquet`, `rule_scorer.py`, `products_meta.parquet` | `candidates_val_test.parquet`, `eval_metrics.parquet`, `recs_output.parquet` (Top-20 mỗi Test User kèm điểm chi tiết) |
| **Step 7** | **Ứng dụng Kiểm chứng & Demo Trực quan (Streamlit Backtesting App)** | • Xây dựng Dashboard tương tác đọc sẵn các file `.parquet` (tối ưu cache chạy dưới 0.2s).<br>• **Tab 1:** Tổng quan dữ liệu & Chân dung các Cụm khách hàng (Step 2, 4).<br>• **Tab 2:** Tra cứu Luật kết hợp & Chuỗi hành vi theo từng Cụm (Step 5).<br>• **Tab 3:** Bảng tổng hợp Benchmark so sánh 5 mô hình RecSys (Step 6).<br>• **Tab 4 (Core Demo): User Backtesting** — Chọn User trong tập Test: hiển thị 70% lịch sử quan sát $\rightarrow$ Cụm dự đoán & Luật kích hoạt $\rightarrow$ Top-K gợi ý của mô hình $\rightarrow$ Đối chiếu trực tiếp với 30% Ground Truth (highlight sản phẩm đoán trúng). | **Hoàng Công (Leader)**<br>*(Hải Anh & Công Anh hỗ trợ test UX)* | Streamlit, Altair / Plotly | Toàn bộ file output `.parquet` từ Step 1 đến Step 6 | Mã nguồn `app.py`, ứng dụng web demo tương tác, video demo dự phòng |

---

## 3. Sơ đồ Phụ thuộc & Data Contract (Đường ống file `.parquet`)

```mermaid
flowchart LR
    RAW["2019-Oct.csv (5.67 GB)"] --> TV1["Hải Anh (TV1): Step 1-3 ETL"]
    TV1 --> P1["products_meta.parquet"]
    TV1 --> P2["users_features.parquet"]
    TV1 --> P3["sessions_baskets.parquet"]
    TV1 --> P4["interactions_split.parquet"]

    P2 --> TV2A["Công Anh (TV2): Step 4 Clustering"]
    TV2A --> C1["user_clusters.parquet"]

    P3 --> TV3["Huy Hoàng (TV3): Step 5 FP-Growth + Sequential"]
    C1 --> TV3
    TV3 --> R1["rules_by_cluster.parquet + rule_scorer.py"]

    P4 --> TV4["Minh Huy (TV4): Step 6 Item-CF, ALS Fold-in, Hybrid"]
    C1 --> TV4
    R1 --> TV4
    TV4 --> CAND["candidates_val_test.parquet"]

    CAND --> TV2B["Công Anh (TV2): Step 6 LightGBM Reranker"]
    P2 --> TV2B
    R1 --> TV2B
    TV2B --> FINAL["recs_output.parquet"]

    P1 --> APP["Hoàng Công (Leader): Step 7 Streamlit App"]
    C1 --> APP
    R1 --> APP
    FINAL --> APP
```

---

## 4. Kế hoạch Phân việc Chi tiết theo Tuần (Tuần 11 → Tuần 15–16)

### Tuần 11: Khởi động & Khóa Xương sống Dữ liệu (Phase 1)
*Mục tiêu: Chốt Data Contract, xử lý xong file 5.67 GB và bàn giao 4 file `.parquet` sạch để giải phóng cả nhóm.*

| Thành viên | Nhiệm vụ cụ thể trong Tuần 11 | Đầu ra (DoD) |
| :--- | :--- | :--- |
| **Hoàng Công (Leader)** | • Tạo GitHub repo (cấu trúc `data/`, `src/`, `notebooks/`, `app/`, `report/`, `docs/`), `.gitignore`, `requirements.txt`. <br>• Viết `DATA_CONTRACT.md` chốt cứng tên file, tên cột, kiểu dữ liệu của mọi file `.parquet`. <br>• Tạo file dữ liệu mẫu nhỏ (mock ~1.000 users) để Công Anh, Huy Hoàng, Minh Huy code khung trước. | Repo sẵn sàng + `DATA_CONTRACT.md` |
| **Hải Anh (TV1)** *(Trọng tâm)* | • Dùng DuckDB/Polars kiểm tra schema và `event_type` của `2019-Oct.csv`. <br>• Chuẩn hóa dữ liệu, gắn cờ Bot/Crawler theo rule hành vi bảo thủ và ghi thống kê trước/sau lọc. <br>• Giữ non-bot User (kể cả user ít event, gắn cờ `is_active_user` / `activity_group`) & gắn cờ Item (`item_status`, `eligible_for_training`); không lọc K-core mặc định khỏi dữ liệu đánh giá. <br>• Tái định nghĩa phiên >30 phút (lưu thống kê so với `user_session` gốc). <br>• Lấy mẫu 80k Users bằng hash deterministic `user_id` → Chia cứng 80/10/10 (Val/Test cắt 70/30) → Xuất 4 file `.parquet`. | 4 file `.parquet` chuẩn (~50–100 MB) đẩy lên Drive/Release + Script ETL lên GitHub |
| **Công Anh (TV2)** | • Setup môi trường, đọc Data Contract. <br>• Viết sẵn khung code tiền xử lý RFM (log-transform, scaling) và chạy thử K-Means/GMM trên dữ liệu mock. | Khung notebook Step 4 sẵn sàng cắm data thật |
| **Huy Hoàng (TV3)** | • Setup `mlxtend`, `prefixspan`. <br>• Thiết kế cấu trúc giỏ hàng (`category_code` / `brand+category` / Top-N `product_id`) và viết khung FP-Growth + PrefixSpan trên data mock. | Khung notebook Step 5 sẵn sàng |
| **Minh Huy (TV4)** | • Setup `scipy.sparse`, `implicit`. <br>• Viết khung dựng ma trận thưa User-Item từ `interactions_split.parquet` và test thử API `ALS.recommend(..., recalculate_user=True)`. | Khung script Item-CF & ALS Fold-in |

* **Mốc Họp chuyển pha #1 (Cuối Tuần 11):** Hải Anh (TV1) bàn giao 4 file `.parquet` thật. Cả nhóm kiểm tra nhanh: đúng schema, không có `NaN` bất thường, xác nhận `users_features.parquet` của Val/Test chỉ tính trên 70% lịch sử đầu (0% Data Leakage).

---

### Tuần 12: Chạy Song song EDA, Clustering & Tầng 1 RecSys (Phase 2)
*Mục tiêu: Hoàn tất Step 2 (EDA) và Step 4 (Clustering) để mở khóa cho Step 5; có bảng điểm Benchmark đầu tiên ở Step 6.*

| Thành viên | Nhiệm vụ cụ thể trong Tuần 12 | Đầu ra (DoD) |
| :--- | :--- | :--- |
| **Hoàng Công (Leader)** | • Làm **EDA trực quan** từ file sạch của Hải Anh (funnel `view → cart → purchase`, phân phối giờ/ngày, top ngành hàng/brand, biểu đồ so sánh session cũ vs mới). <br>• Viết **`src/evaluate.py`** (`Precision@K`, `Recall@K`, `NDCG@K`, `HitRate@K` với $K=5,10,20$) + chạy **Popularity Baseline** (toàn sàn). | Notebook EDA + bộ hình vẽ chất lượng cao; `src/evaluate.py` đã merge lên GitHub |
| **Hải Anh (TV1)** | • Xử lý nhanh nếu Công Anh / Huy Hoàng / Minh Huy phát hiện lỗi nhỏ trong data. <br>• Hoàn thiện **báo cáo module Step 1–3** (kèm bảng số liệu trước/sau làm sạch & sơ đồ cắt 80/10/10). | PR phần báo cáo Step 1–3 |
| **Công Anh (TV2)** *(Trọng tâm)* | • Chạy & so sánh K-Means, GMM, DBSCAN trên `TRAIN_USERS`. <br>• Chọn số cụm $K$ tối ưu (Elbow, Silhouette, Davies-Bouldin), vẽ PCA/UMAP 2D. <br>• **Cluster Profiling** (Radar/Bar chart, đặt tên chân dung cụm). <br>• Predict nhãn cụm cho `VAL_USERS` & `TEST_USERS`. | **`user_clusters.parquet`** + model `.pkl` + bộ biểu đồ Profiling |
| **Huy Hoàng (TV3)** | • Chạy thử FP-Growth & Sequential trên toàn bộ `sessions_baskets.parquet` (Train) để chốt ngưỡng `min_support`, `min_confidence` phù hợp RAM & chất lượng luật. | Báo cáo ngưỡng tham số tối ưu (chờ `user_clusters.parquet` cuối tuần) |
| **Minh Huy (TV4)** | • Chạy **Item-CF** và **ALS Fold-in** trên `interactions_split.parquet` thật. <br>• Chấm điểm trên tập Val bằng `src/evaluate.py` của Hoàng Công để lấy mốc Benchmark đầu tiên. | Kết quả Benchmark v1 (Popularity vs Item-CF vs ALS) |

* **Mốc Họp chuyển pha #2 (Cuối Tuần 12):** Công Anh (TV2) bàn giao `user_clusters.parquet` và trình bày nhanh chân dung từng cụm. Minh Huy (TV4) báo cáo điểm Benchmark v1.

---

### Tuần 13: Khai phá Luật theo Cụm, Ghép Hybrid & Dựng Khung App (Phase 3)
*Mục tiêu: Hoàn thành Step 5, nối mạch Step 5 → Step 6 (Hybrid), xuất ứng viên Top-50 cho LightGBM và có bản nháp Streamlit v1.*

| Thành viên | Nhiệm vụ cụ thể trong Tuần 13 | Đầu ra (DoD) |
| :--- | :--- | :--- |
| **Huy Hoàng (TV3)** *(Trọng tâm)* | • Chạy **FP-Growth theo từng cụm** (dùng `user_clusters.parquet`) + so sánh sự khác biệt luật giữa các cụm. <br>• Chạy **Sequential Pattern** (`PrefixSpan` + Next-Item Transition Matrix `A → B`). <br>• Viết helper **`src/rule_scorer.py`** nhận `(observed_items, cluster_id)` trả về điểm Lift/Transition. | `rules_by_cluster.parquet`, `seq_patterns_by_cluster.parquet`, `src/rule_scorer.py` |
| **Minh Huy (TV4)** | • Tinh chỉnh siêu tham số ALS/Item-CF trên tập Val. <br>• Nhận `rule_scorer.py` từ Huy Hoàng → code **Hybrid Rule Boost** + **Cold-Start Fallback**. <br>• Xuất tập ứng viên Top-50 (`candidates_val_test.parquet`) kèm điểm Item-CF, ALS, Rule Lift cho Công Anh; gộp kết quả Top-20 của `item_cf`/`als`/`hybrid` vào `recs_output.parquet` theo `DATA_CONTRACT.md` §2.10. | `candidates_val_test.parquet` + `recs_output.parquet` (phần Tầng 1 & Hybrid) |
| **Công Anh (TV2)** | • Viết xong **báo cáo module Step 4**. <br>• Thiết kế bảng đặc trưng cho **LightGBM Reranker** (ghép `cluster_id`, RFM từ 70% observed, giá/ngành hàng từ `products_meta.parquet`, điểm CF/ALS/Rule từ Minh Huy). | PR báo cáo Step 4 + khung pipeline LightGBM |
| **Hoàng Công (Leader)** | • Build **Step 7 — Streamlit App v1** đủ 4 Tab (cắm dữ liệu thật Step 2, Step 4, Step 5; Tab 3 & 4 cắm tạm kết quả ALS của Minh Huy để test luồng hiển thị). | Bản chạy thử `app.py` (v1) |
| **Hải Anh (TV1)** | • Review logic tạo feature cho LightGBM cùng Công Anh (đảm bảo không bị Data Leakage). <br>• Test sớm giao diện Streamlit v1 cùng Hoàng Công (kiểm tra tốc độ load, UX). | Danh sách góp ý fix bug cho App & LightGBM |

* **Mốc Họp chuyển pha #3 (Cuối Tuần 13):** Huy Hoàng (TV3) chốt toàn bộ luật. Minh Huy (TV4) chốt Hybrid & bàn giao `candidates_val_test.parquet` cho Công Anh (TV2). Cả nhóm review bản nháp Streamlit v1.

---

### Tuần 14: Hoàn thiện LightGBM Reranker, Chấm điểm & CODE FREEZE (Phase 4)
*Mục tiêu: Hoàn tất toàn bộ mô hình, chạy bảng điểm cuối cùng trên tập Test, cắm vào Streamlit bản hoàn chỉnh và đóng băng code.*

| Thành viên | Nhiệm vụ cụ thể trong Tuần 14 | Đầu ra (DoD) |
| :--- | :--- | :--- |
| **Công Anh (TV2)** *(Trọng tâm)* | • Train & tune **LightGBM Reranker** (dùng tập Val để early stopping / chia fold chống leakage), đánh giá trên tập Test bằng `src/evaluate.py`. <br>• Xuất file kết quả cuối cùng **`recs_output.parquet`** (Top-20 mỗi Test User, đúng schema `DATA_CONTRACT.md` §2.10: `user_id`, `model_name`, `rank`, `product_id`, `final_score`, `is_hit`, `explanation`). <br>• Viết xong phần báo cáo LightGBM. | `recs_output.parquet` + PR báo cáo LightGBM |
| **Minh Huy (TV4)** | • Chạy tổng hợp bảng so sánh cuối cùng của cả 5 mô hình (`Popularity`, `Item-CF`, `ALS Fold-in`, `Hybrid Rule Boost`, `LightGBM Reranker`) → xuất `eval_metrics.parquet`. <br>• Viết xong **báo cáo module Step 6 (Tầng 1 & Hybrid)**. | `eval_metrics.parquet` + PR báo cáo Step 6 |
| **Huy Hoàng (TV3)** | • Hoàn thiện biểu đồ mạng lưới luật (hoặc bảng Top luật đẹp nhất theo cụm). <br>• Viết xong **báo cáo module Step 5**. | PR báo cáo Step 5 |
| **Hoàng Công (Leader)** | • Chạy **Error & Cold-Start Analysis** (so sánh nhóm user ít click vs nhiều click, tìm các case đoán trúng đẹp để đưa vào Slide/Demo). <br>• Cắm toàn bộ file `.parquet` chốt cuối vào **Streamlit App**, tối ưu cache (`@st.cache_data`) chạy mượt < 0.2 giây. | `app.py` (Final) + kết quả Error Analysis |
| **Hải Anh (TV1)** | • Kiểm thử chạy lại (Reproducibility check) trên repo: kiểm tra `README.md`, đường dẫn tương đối, cài đặt `requirements.txt` sạch không lỗi. | Repo sạch đẹp, sẵn sàng đưa vào CV |

* **Mốc Họp chuyển pha #4 — CODE FREEZE (Cuối Tuần 14):** Đóng băng toàn bộ code & số liệu. Chạy demo trực tiếp App Streamlit hoàn chỉnh. **Hạn chót 4 thành viên nộp phần viết module + hình ảnh cho Hoàng Công (Leader).**

---

### Tuần 15 – 16: Slide, Báo cáo LaTeX & Tập dượt Bảo vệ (Phase 5)
*Mục tiêu: Đóng gói sản phẩm chỉn chu, tập dượt thuyết trình và chuẩn bị kỹ Q&A.*

| Thành viên | Nhiệm vụ cụ thể trong Tuần 15–16 | Đầu ra (DoD) |
| :--- | :--- | :--- |
| **Hoàng Công (Leader)** | • Thiết kế **Slide thuyết trình** (mạch chuyện rõ: Bài toán → Xử lý 5.67 GB & Anti-Leakage → Chân dung Cụm → Luật theo Cụm → Hybrid & LightGBM → Live Demo). <br>• Ghép & biên tập **Báo cáo LaTeX** (optional cho CV thực tập). <br>• Soạn danh sách câu hỏi vặn thường gặp của giảng viên + đáp án chuẩn. | Slide Final + Báo cáo LaTeX + Bộ Q&A |
| **Hải Anh, Công Anh, Huy Hoàng, Minh Huy** | • Review số liệu, biểu đồ phần mình trên Slide & Báo cáo. <br>• Chuẩn bị phần thuyết trình cá nhân (mỗi người nắm chắc 100% module mình làm và hiểu luồng tổng thể). <br>• Xác nhận bảng **Trọng số đóng góp cuối cùng**. | Hoàn tất phần trình bày cá nhân |

* **Mốc Họp Tổng duyệt (Giữa Tuần 15):**
  * Tập thuyết trình bấm giờ (15–20 phút) + hỏi vặn chéo giữa các thành viên.
  * Quay sẵn **1 video demo Streamlit dài ~2 phút** dự phòng sự cố mạng/máy chiếu hôm bảo vệ.
