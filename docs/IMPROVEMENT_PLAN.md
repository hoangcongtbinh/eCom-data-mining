# Kế hoạch Cải tiến Nghiên cứu & Kỹ thuật (`eCom-data-mining`)

Tài liệu này tổng hợp các lỗ hổng về mặt **phương pháp luận nghiên cứu**, **tính công bằng thực nghiệm**, và **lỗi kỹ thuật còn tồn đọng** được phát hiện khi đối chiếu `report/slides_defense.tex`, `AUDIT.md`, `report/EXP3_covisit_trend.md` và `report/EXP4_reengagement.md`, chia thành 3 giai đoạn ưu tiên từ vá nhanh trước buổi bảo vệ đến nâng chuẩn nghiên cứu hoàn chỉnh.

---

## Tổng quan Lỗ hổng & Mức độ Ưu tiên

| ID | Lỗ hổng | Vị trí ảnh hưởng | Mức độ | Giai đoạn xử lý |
| :--- | :--- | :--- | :---: | :---: |
| **R1** | Rò rỉ thời gian toàn cục (*Global Temporal Leakage*) khi dùng thống kê cả tháng & *Trend 7 ngày cuối* trên user-based split | Slide 2, 7, 9; `EXP3`, `EXP4` | **Cao** | GĐ1 (minh bạch) → GĐ3 (re-split) |
| **R2** | Thiếu *Ablation Study* chứng minh đóng góp của **Phân cụm + Luật cụm** dù tiêu đề nhấn mạnh "theo Cụm Khách hàng" | Slide 1, 4, 5, 7; `eval_step5_ablation.py` | **Cao** | GĐ1 |
| **R3** | Kết luận *Scaling Study* (`64k` vs `500k`) bị nhiễu vì đóng băng `Stage-1 Top-50` ở `64k` | Slide 9 | **Cao** | GĐ1 (hạ giọng kết luận) → GĐ3 (retrain Stage-1) |
| **R4** | Benchmark 5 mô hình không công bằng (`item_cf`, `als`, `hybrid` bị ghi đè trên Top-50 Hybrid) + rò nhẹ `cluster_mean_price` gộp `val + test` | Slide 5, 11; `src/reranker_lgbm.py` | **Cao** | GĐ1 (chú thích) → GĐ2 (sửa code) |
| **R5** | Thiếu kiểm định ý nghĩa thống kê (*Paired Bootstrap / Wilcoxon*) cho các chênh lệch nhỏ (`+0.34%`, `+0.61%`) | Slide 8, 9 | **Trung bình** | GĐ1 |
| **R6** | Thiếu chỉ số mua hàng (`PUR HR@10`) cho nhánh *Discovery* (Ground truth bị chi phối bởi `view` gấp ~54× `purchase`) | Slide 5, 7 | **Trung bình** | GĐ1 |
| **R7** | Lỗi kỹ thuật Step 4 & Step 5: `zero_history` bị đẩy vào Cụm 0; thiếu chỉ số chọn `K=4`; 64.4% chuỗi là self-loop `A → A`; tách luật nhiều vế sai xác suất có điều kiện | Slide 4; `src/clustering.py`, `src/mine_rules.py`, `src/rule_scorer.py` | **Trung bình** | GĐ2 |
| **R8** | Lệch số liệu giữa Slide và Báo cáo (`4,321` vs `4,446` user tập khả thi; `EXP3` gốc vs `EXP3_64k`) | Slide 7; `EXP3_covisit_trend.md` | **Trung bình** | GĐ1 |

---

## Giai đoạn 1: Vá nhanh trước buổi bảo vệ (Slide, Báo cáo & Kiểm chứng bổ sung)

Mục tiêu: **Không cần train lại toàn bộ pipeline**, nhưng bịt kín mọi phát biểu quá tay và chuẩn bị đủ bằng chứng số liệu nếu hội đồng hỏi sâu.

- [ ] **1.1. Bổ sung Ablation Study cho Cụm & Luật (`R2`)**
  - Chạy/trích xuất kết quả từ `scripts/eval_step5_ablation.py` để so sánh trực tiếp `Hybrid / LightGBM (có Cluster + Rule)` vs `không có Cluster + Rule`.
  - Định vị rõ trên Slide 4 & Slide 5: ngoài đóng góp vào ranking, Cụm + Luật đóng vai trò cốt lõi về **tính giải thích (Explainability)** (`6,039` dòng giải thích ở Tab 4) và phân khúc chiến dịch marketing.
- [ ] **1.2. Chỉnh câu chữ & chú thích trên Slide 5, Slide 7, Slide 9 (`R1`, `R3`, `R4`, `R8`)**
  - **Slide 5:** Thêm chú thích ngay dưới bảng: *"Các mô hình `item_cf`, `als`, `hybrid` báo cáo trên cùng tập ứng viên Top-50 để so sánh công bằng với tầng Reranker; kết quả full-catalog độc lập của `als` là `NDCG@10 = 0.0352`."*
  - **Slide 7:** Kiểm tra và thống nhất lại định nghĩa **tập khả thi** giữa Slide 7 (`4,321` user, `HR@10 = 35.25%`) và `report/EXP3_covisit_trend.md` (`4,446` user, `HR@10 = 33.47%`) để tránh vênh số liệu khi đối chiếu.
  - **Slide 9:** Đổi kết luận từ *"chứng minh mẫu 80k user (64k train) đã tối ưu"* thành *"kết quả bước đầu cho thấy lợi ích biên giảm dần trên nhánh Co-visitation/Trend khi giữ cố định Stage-1 Top-50 từ `64k`"*, đồng thời nêu việc retrain ALS/Item-CF trên `500k` là bước mở rộng tiếp theo.
- [ ] **1.3. Bổ sung `PUR HR@10` cho nhánh Discovery & Kiểm định thống kê (`R5`, `R6`)**
  - Tính thêm `Purchase HitRate@10` trên tập user có phát sinh mua hàng ở `target_future` cho bảng Slide 5 & Slide 7 (tương tự Slide 8).
  - Chạy **Paired Bootstrap (1,000 lần)** hoặc **Wilcoxon signed-rank test** trên vector hit/NDCG của 8,000 test users để báo cáo `p-value` / khoảng tin cậy 95% cho các cặp so sánh sít sao (`lightgbm` vs `hybrid`, `Option A` vs `EXP4_64k`, `64k` vs `500k`).
- [ ] **1.4. Bổ sung cơ sở chọn `K=4` cho K-Means (`R7`)**
  - Trích xuất giá trị **Silhouette Score** và **Inertia (Elbow)** cho `K = 2..8` từ kết quả Step 4, bổ sung 1 dòng chú thích trên Slide 4 để bảo vệ lựa chọn `K=4`.

---

## Giai đoạn 2: Sửa lỗi Kỹ thuật & Phương pháp luận trong Mã nguồn

Mục tiêu: Khắc phục dứt điểm các lỗi ghi nhận trong `AUDIT.md` để pipeline chạy lại sạch, minh bạch và chuẩn khoa học.

- [ ] **2.1. Tách benchmark độc lập & chặn rò thống kê Val/Test (`src/reranker_lgbm.py` — TV2)**
  - Ngừng ghi đè các dòng `item_cf`, `als`, `hybrid` trong `data/recs/recs_output.parquet`; chỉ append/cập nhật kết quả `lightgbm` để giữ nguyên benchmark full-catalog của TV4.
  - Tính `cluster_mean_price` **chỉ trên `train` hoặc `val`** (tuyệt đối không gộp `candidates_val_test` chứa `test`).
  - Chuẩn hóa `als_score` về `[0, 1]` trước khi trộn `final_score`, và đồng nhất cơ chế chuẩn hóa `rank_pred` giữa `val` và `test`.
- [ ] **2.2. Làm sạch Luật & Chuỗi theo Cụm (`src/mine_rules.py`, `src/rule_scorer.py` — TV3)**
  - Lọc `src != tgt` ngay trong `src/mine_rules.py:308-312` để loại bỏ 64.4% self-loop (`8,118 / 12,599` dòng `A → A`) khỏi cả model lẫn giao diện.
  - Sửa `src/rule_scorer.py:88-105,154-169`: kiểm tra **đủ toàn bộ tập vế trái** của luật nhiều item (`A, B → C`) trước khi cộng `Lift`, thay vì tách thành cặp đơn `(A → C)`, `(B → C)` làm sai xác suất có điều kiện.
  - Đồng bộ công thức `max(0.0, lift - 1.0)` vs `log1p` giữa comment, code và tài liệu.
- [ ] **2.3. Tách nhóm `zero_history` trong Phân cụm (`src/clustering.py` — TV2)**
  - Gán nhãn/cụm riêng (ví dụ `cluster_id = -1`, `Zero_History_ColdStart`) cho `1,863 val + 1,799 test` user có RFM toàn 0 thay vì đẩy vào Cụm 0 (`Cart_Hesitant_Explorers`).
- [ ] **2.4. Minh bạch hóa Retrieval & Quy ước Catalog (`src/cf_als_retrieval.py` — TV4)**
  - Xóa `except Exception:` nuốt lỗi im lặng ở dòng `151-162` (thay bằng raise lỗi rõ hoặc log warning tường minh).
  - Chốt rõ một trong hai phương án cho `eligible_for_training == True` (`13,917` Frequent Items vs toàn bộ `69,036` Train Items): lọc đúng như `DATA_CONTRACT.md` hoặc cập nhật lại contract kèm lý do thực nghiệm.
  - Chuẩn hóa `raw_als` nhất quán cho ứng viên ngoài Top-100 ALS và đồng bộ thang điểm fallback `zero_history`.
- [ ] **2.5. Chạy lại toàn bộ pipeline kiểm chứng sau khi sửa**
  - Thứ tự chạy: `TV3 (mine_rules)` → `TV4 (OPENBLAS_NUM_THREADS=1 python -m src.cf_als_retrieval --export)` → `TV2 (clustering + reranker_lgbm)` → `Leader (evaluate + error_analysis + verify_schema --stage all + qa_downstream + repro_check)`.

---

## Giai đoạn 3: Nâng chuẩn Nghiên cứu (Hướng phát triển / Bản hoàn thiện sau môn học)

Mục tiêu: Đưa bài toán từ đồ án môn học lên chuẩn báo cáo nghiên cứu/triển khai thực tế.

- [ ] **3.1. Triệt tiêu hoàn toàn Global Temporal Leakage (`R1`)**
  - Thiết kế thêm một nhánh thực nghiệm **Global Time Split** (ví dụ: `Train` từ 01/10–21/10, `Val` từ 22/10–25/10, `Test` từ 26/10–31/10) để đánh giá đúng bối cảnh production (không dùng thống kê tương lai của user khác).
  - So sánh chênh lệch hiệu năng giữa *User-based 70/30 Split* và *Global Time Split* để định lượng ảnh hưởng thực sự của *Trend 7 ngày cuối*.
- [ ] **3.2. Chạy lại Scaling Study `500k` không đóng băng Stage-1 (`R3`)**
  - Huấn luyện lại toàn bộ tầng 1 (`Item-CF` + `ALS`) trên `500k` train users rồi mới đánh giá `EXP3_500k` và `EXP4_500k`, từ đó rút ra đường cong *Scaling Law* chuẩn xác cho cả 2 tầng.
- [ ] **3.3. Tối ưu theo mục tiêu Chuyển đổi & Doanh thu (`R6`)**
  - Huấn luyện `LGBMRanker` với nhãn phân cấp theo giá trị nghiệp vụ (`view = 1`, `cart = 3`, `purchase = 5` hoặc trọng số theo `log(price)`).
  - Báo cáo song song 2 bộ chỉ số: **Engagement** (`HR@K`, `NDCG@K` mọi event) và **Conversion** (`PUR HR@K`, `PUR NDCG@K`, `Expected Revenue@K`).

---

## Phụ lục: Gợi ý Trả lời Nhanh nếu Hội đồng Phản biện Hỏi

1. **Hỏi về Temporal Leakage (`Trend 7 ngày cuối` trên user-based split):**
   - *Hướng trả lời:* Nhóm chủ đích chọn **User-based 80/10/10 + Intra-user 70/30** để đánh giá khả năng tổng quát hóa sang **tập khách hàng hoàn toàn mới** (`fold-in` ALS, cold-user). Nhóm nhận thức rõ việc tính thống kê tháng và trend 7 ngày cuối trên Train có thể gây rò rỉ xu hướng thời gian toàn cục với các user Test hoạt động đầu tháng; đây là điểm nhóm đã ghi nhận để chuyển sang **Global Time Split** khi đưa vào hệ thống production.
2. **Hỏi tại sao Tiêu đề nhấn mạnh "theo Cụm" nhưng Co-visitation mới là mạnh nhất:**
   - *Hướng trả lời:* Trên dữ liệu click-stream ngắn hạn 1 tháng, hành vi trong phiên (`Co-visitation`) luôn là tín hiệu mạnh nhất cho độ chính xác ranking. Tuy nhiên, **Phân cụm + Luật cụm** giúp giải quyết 2 bài toán mà `Co-visitation` không làm được: (1) tạo **lý do gợi ý dễ hiểu** cho người dùng/vận hành (`6,039` dòng giải thích ở Tab 4), và (2) định hình chiến lược cá nhân hóa riêng cho từng tệp khách (ví dụ VIP mua lặp vs khách do dự bỏ giỏ).
3. **Hỏi về việc `Stage-1 Top-50` giữ nguyên từ `64k` trong Scaling Study `500k`:**
   - *Hướng trả lời:* Do giới hạn tài nguyên tính toán khi chạy lại ma trận ALS/Item-CF trên 500k user, nhóm giữ cố định Stage-1 từ `64k` để cô lập tác động của việc mở rộng đồ thị Co-visitation và độ phủ catalog (`Frequent Item` tăng `76.0% → 93.7%`). Kết luận lợi ích biên giảm dần áp dụng cho **nhánh mở rộng ứng viên**; việc retrain Stage-1 trên `500k` là bước nâng cấp tiếp theo.
