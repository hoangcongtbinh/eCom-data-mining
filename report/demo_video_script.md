# Kịch bản Quay Video Demo Dự phòng Streamlit (~2 phút)

> **Mục đích:** Quay sẵn 1 video `.mp4` dài khoảng **2 phút** dự phòng sự cố mạng/máy chiếu hôm bảo vệ (`docs/project_plan.md` Tuần 15–16).  
> **Lệnh chạy ứng dụng:** `streamlit run app/app.py` (nên mở trước 10 giây để nạp sẵn cache).

---

## Timeline chi tiết (0:00 → 2:00)

| Thời gian | Màn hình | Thao tác | Lời dẫn ngắn gọn |
| :---: | :--- | :--- | :--- |
| **0:00 – 0:15** | Sidebar + **Tab 1** | Chỉ vào sidebar (**11 trạng thái ✅**) và tốc độ load cache (`< 0.2s`). | "Đây là dashboard kiểm chứng của nhóm cho bài toán gợi ý sản phẩm eCommerce trên bộ REES46. Toàn bộ 11 tệp Parquet và phân tích lỗi đã sẵn sàng." |
| **0:15 – 0:40** | **Tab 1** | Cuộn qua phễu chuyển đổi, biểu đồ **Giờ/Ngày**, bảng **So sánh session gốc vs >30 phút** và bảng **Chân dung 4 cụm**. | "Tái định nghĩa phiên >30 phút giúp giảm duration trung bình từ 978.9s xuống 353.5s và tăng tỷ lệ phiên có purchase từ 6.85% lên 7.51%. 80,000 users được phân thành 4 cụm hành vi rõ rệt." |
| **0:40 – 0:55** | **Tab 2** | Chọn `Cluster ID = 1`, kéo thanh `Lift` tối thiểu, chỉ vào biểu đồ scatter `Support vs Confidence`. | "Mỗi cụm có bộ luật FP-Growth và chuỗi chuyển tiếp riêng — tổng cộng 410 luật kết hợp và 12,599 dòng chuyển tiếp." |
| **0:55 – 1:15** | **Tab 3** | Chọn `user_group = all`, `K = 10`, rồi chuyển sang `cold_start`; cuộn xuống biểu đồ **Cold-start vs Active**. | "LightGBM Reranker đạt NDCG@10 = 0.0611 và HitRate@10 = 0.1655, vượt trội so với Popularity (0.0367 / 0.1018). Ở cả nhóm cold-start (≤3 sự kiện) lẫn Power (>30 sự kiện), mô hình vẫn dẫn đầu." |
| **1:15 – 1:50** | **Tab 4 (Core Demo)** | Chọn mô hình `lightgbm`, chọn Test User **`533810151`** (Cụm 1 — `Casual_Window_Shoppers`). Mở expander **Luật kích hoạt theo cụm**, sau đó chỉ vào dòng **✅ HIT** ở Top-10 và bảng **30% Ground Truth**. | "Với Test user `533810151`, hệ thống nhận diện Cụm 1, kích hoạt đúng **6 luật FP-Growth (3 khớp Top-K)** và **41 chuỗi A→B (14 khớp Top-K)**. Gợi ý của LightGBM đoán trúng món tương lai ở hạng cao (NDCG@10 = 1.00)." |
| **1:50 – 2:00** | **Tab 4** *(tuỳ chọn)* | Đổi nhanh sang user **`530427070`** (Cụm 0, `obs_events=2`, `hits=2/2`) để minh họa khả năng xử lý cold-start. | "Ngay cả với user cold-start chỉ có 2 sự kiện quan sát, mô hình vẫn đoán trúng cả 2 sản phẩm trong 30% tương lai. Cảm ơn thầy/cô!" |

---

## Danh sách Test User tiêu biểu (`data/recs/showcase_cases.parquet`)

| `user_id` | Mô hình | Cụm | `obs_events` | `hits@10` | `NDCG@10` | Luật / Chuỗi kích hoạt (khớp Top-K) |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`533810151`** | `lightgbm` | 1 (`Casual_Window_Shoppers`) | 9 | 1 | 1.00 | 6 luật (3 khớp) / 41 chuỗi (14 khớp) |
| **`530427070`** | `lightgbm` | 0 (`Cart_Hesitant_Explorers`) | 2 | 2 | 1.00 | 0 luật / 9 chuỗi (8 khớp) |
| **`555911995`** | `als` | 0 (`Cart_Hesitant_Explorers`) | 5 | 2 | 1.00 | 0 luật / 5 chuỗi (2 khớp) |
| **`515727964`** | `lightgbm` | 0 (`Cart_Hesitant_Explorers`) | 5 | 1 | 1.00 | 0 luật / 3 chuỗi (3 khớp) |

---

## Gợi ý câu hỏi phản biện nhanh (Backup Q&A)

1. **Làm sao đảm bảo 0% Data Leakage?**  
   Chia cứng theo hash `user_id` (80/10/10). Val/Test chỉ dùng 70% đầu (`observed_history`) cho mọi đặc trưng, clustering, retrieval và rule scoring; `scripts/qa_downstream.py --require-downstream` kiểm tra tự động 36 feature LightGBM không thay đổi theo `target_future`.
2. **Tại sao lọc self-loop khi hiển thị chuỗi A → B?**  
   Bảng `seq_patterns_by_cluster.parquet` hiện chứa 8,118/12,599 dòng tự chuyển tiếp `A → A` do `mine_rules.py` chưa lọc `src != tgt`. Tab 4 chủ động loại self-loop để hiển thị gợi ý khám phá có ý nghĩa hơn và ghi rõ số dòng đã lọc.
3. **Ngưỡng cold-start là bao nhiêu?**  
   Thống nhất `obs_events <= 3` trong `DATA_CONTRACT.md`, `src/evaluate.py` và `src/error_analysis.py` (4,373/8,000 test users).
4. **Cần lưu ý gì về số liệu benchmark hiện tại?**  
   Số liệu hiện tại đến từ `data/recs/eval_metrics.parquet` và `AUDIT.md` đã ghi nhận rõ việc `reranker_lgbm.py` ghi đè lại `item_cf`/`als`/`hybrid` từ Top-50 ứng viên Hybrid thay vì giữ nguyên Top-20 full-catalog — đây là mục cải tiến ưu tiên cao nhóm đã minh bạch trong báo cáo.
