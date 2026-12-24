# Báo cáo Tổng kết & Nội dung Slide — Step 5: Khai phá Luật kết hợp & Chuỗi tuần tự theo Cụm (TV3 - Huy Hoàng)

---

## PHẦN A: BÁO CÁO CHI TIẾT (Dành cho Word / LaTeX)

### 1. Phương pháp luận & Chống Data Leakage
- **Mục tiêu:** Khai phá các mẫu hành vi mua sắm đồng thời (Association Rules via FP-Growth) và hành vi chuyển tiếp tuần tự (Sequential Pattern Mining `A -> B`) riêng biệt cho từng cụm khách hàng, phục vụ tăng cường điểm gợi ý (`rule_boost_score`) cho Tầng 2 (`src/reranker_lgbm.py`).
- **Chống Data Leakage tuyệt đối:** Toàn bộ quá trình khai phá chỉ sử dụng các phiên có `split == 'train'` (`165,342` phiên) từ `data/processed/sessions_baskets.parquet` kết hợp với nhãn cụm `data/clustering/user_clusters.parquet` (`80,000` users). Tập `val` (`8,000` users) và `test` (`8,000` users) chỉ được dùng để đánh giá.
- **Hai nhánh khai phá:**
  1. **FP-Growth (Mức `category` và `item`):** Lọc bỏ `'unknown'` ở mức ngành hàng; ở mức sản phẩm chỉ xét nhóm `Frequent Item` (`eligible_for_training == True`, `13,884` sản phẩm) và giới hạn `Top-300` sản phẩm phổ biến nhất. Chỉ giữ các luật có `lift > 1.0`.
  2. **Sequential Pattern (`A -> B`):** Tính xác suất chuyển tiếp $P(\text{target} \mid \text{source})$ trên `item_sequence` (giới hạn 15 item gần nhất mỗi phiên), chỉ giữ các cặp có `count >= 5` theo đúng `DATA_CONTRACT.md`.

### 2. Quá trình tinh chỉnh siêu tham số & Tối ưu 8GB RAM
- **Thử nghiệm Tuần 2 (`scripts/tune_step5_params.py`):** Trên `165,342` phiên `train`, độ dài trung bình `items_basket = 3.504`, `categories_basket = 1.310`, `item_sequence = 5.469`.
- **Tối ưu hiệu năng Tuần 3:** Khi chạy trên 4 cụm thật, việc one-hot dense và duyệt chuỗi dài gây nghẽn (> 25 phút). Sau khi chuyển sang `TransactionEncoder(..., sparse=True)`, lọc `Top-300 Frequent Item` với `min_support_item = 0.003`, `min_confidence_item = 0.1`, giới hạn 15 item gần nhất cho chuỗi tuần tự và gọi `gc.collect()` sau mỗi cụm, toàn bộ pipeline `src/mine_rules.py` chỉ mất **24 giây** trên máy 8GB RAM.

### 3. Phân tích Insight hành vi 4 cụm khách hàng
Tổng cộng sinh được **1,233 luật kết hợp** (`rules_by_cluster.parquet`) và **12,704 cặp chuyển tiếp tuần tự** (`seq_patterns_by_cluster.parquet`):
- **Cluster 0 (`Casual_Window_Shoppers` - 22,625 users):** 6 luật Category, 141 luật Item, 6,133 cặp tuần tự. Hành vi xem lướt nhiều sản phẩm cùng phân khúc phổ thông.
- **Cluster 1 (`VIP_High_Spenders` - 7,369 users):** 2 luật Category, 78 luật Item, 4,184 cặp tuần tự. Tập trung vào các thương hiệu và phân khúc giá trị cao.
- **Cluster 2 (`Cart_Hesitant_Explorers` - 46,202 users):** 2 luật Category, 3 luật Item, 841 cặp tuần tự. Nhóm đông nhất nhưng giỏ hàng phân tán, ít đồng mua lặp lại.
- **Cluster 3 (`Regular_Active_Buyers` - 3,804 users):** 1 luật Category, 1,000 luật Item, 1,546 cặp tuần tự. Nhóm mua sắm thường xuyên với độ gắn kết sản phẩm cực cao.

### 4. Kết quả Ablation Study (`scripts/eval_step5_ablation.py`)
Đánh giá trên **8,000 users tập `test`** (so sánh Baseline Popularity vs Full Pipeline có `rule_boost_score` từ `src/rule_scorer.py`, tốc độ `0.757 ms/user`, coverage `52.0%` trên `val`):

| Cấu hình | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 |
|:---|---:|---:|---:|---:|
| **Baseline (Without Step 5 Rules)** | 0.016813 | 0.090351 | 0.054952 | 0.142125 |
| **Full Pipeline (With Step 5 Rules)** | **0.019900** | **0.099837** | **0.063274** | **0.156750** |
| **Cải thiện tương đối (%)** | **+18.4%** | **+10.5%** | **+15.1%** | **+10.3%** |

### 5. Hạn chế & Hướng phát triển
- **Hạn chế:** Tập `categories_basket` có độ dài trung bình thấp (`1.310`) nên số luật mức `category` còn ít (`11` luật).
- **Hướng phát triển:** Kết hợp thêm embedding ngữ nghĩa sản phẩm (Item2Vec) để mở rộng luật cho các sản phẩm cold-start.

### 6. Ghi chú sửa lỗi theo `AUDIT.md` (TV3 - Huy Hoàng)
- **Loại bỏ self-loop `A -> A`:** Đã thêm điều kiện `src != tgt` trong `src/mine_rules.py` khi đếm cặp chuyển tiếp liền kề 1 bước (`item_sequence` tối đa 15 item gần nhất). Làm rõ nhánh Sequential Pattern sử dụng **ma trận chuyển tiếp liền kề 1 bước (`A -> B`)** tối ưu cho máy 8GB RAM thay cho `PrefixSpan`.
- **Mẫu số tính `support`:** Đã bổ sung log và comment rõ ràng trong `src/mine_rules.py` về mẫu số `support` là số giỏ hợp lệ sau khi lọc bỏ `'unknown'` (mức `category`) và lọc Top-300 `Frequent Item` (mức `item`).
- **Luật nhiều vế (multi-antecedent) & công thức điểm:** Đã sửa `src/rule_scorer.py` kiểm tra `ant_set.issubset(observed_set)` cho luật `A,B -> C` (user chỉ có `{A}` sẽ nhận điểm `0.0` từ luật này; phải có đủ `{A, B}` mới được cộng `Lift`), đồng bộ comment với công thức `max(0.0, lift - 1.0)`, và hỗ trợ tham số tùy chọn `rules_path` / `seq_path` tương thích `DATA_CONTRACT.md` §2.8.

---

## PHẦN B: DÀN Ý & NỘI DUNG CHI TIẾT 4 SLIDE THUYẾT TRÌNH

### Slide 1: Tổng quan Step 5 — Khai phá Luật theo Cụm
- **Mục tiêu:** Bổ sung tín hiệu đồng mua (FP-Growth) và chuyển tiếp tuần tự (`A -> B`) cá nhân hóa theo 4 cụm khách hàng.
- **Chống Data Leakage:** Chỉ khai phá trên `165,342` phiên `split == 'train'`.
- **Tối ưu 8GB RAM:** `sparse=True` + `Top-300 Frequent Item` + giới hạn 15 item gần nhất $\rightarrow$ giảm thời gian chạy từ **>25 phút xuống còn 24 giây**.

### Slide 2: Phân bố Luật & Chuỗi tuần tự theo 4 Cụm
- **Biểu đồ chèn:** `report/task3_Hoang/figures/rules_distribution_by_cluster.png`
- **Điểm nhấn:**
  - Tổng cộng: **1,233 luật kết hợp** & **12,704 chuỗi tuần tự** (`count >= 5`).
  - Cụm `Regular_Active_Buyers` tuy ít user nhất (`3,804`) nhưng sinh tới `1,000` luật Item nhờ hành vi mua lặp lại rõ nét.

### Slide 3: Top Luật Kết hợp Tiêu biểu
- **Biểu đồ chèn:** `report/task3_Hoang/figures/top_rules_lift_confidence.png`
- **Điểm nhấn:**
  - Các luật đạt `Lift` cao (`> 10x – 78x`) phản ánh chính xác hành vi mua kèm (ví dụ: `apparel.shoes => apparel.shoes.keds`, `asus => acer` trong `computers.notebook`).
  - `src/rule_scorer.py` đạt tốc độ **`0.757 ms/user`**, coverage **`52.0%`** trên tập `val`.

### Slide 4: Kết quả Ablation Study trên Tập Test (8,000 Users)
- **Biểu đồ chèn:** `report/task3_Hoang/figures/ablation_ndcg_hitrate_comparison.png`
- **Bảng số liệu:**
  - `Precision@10`: `0.0168` $\rightarrow$ **`0.0199`** (**+18.4%**)
  - `NDCG@10`: `0.0550` $\rightarrow$ **`0.0633`** (**+15.1%**)
  - `HitRate@10`: `0.1421` $\rightarrow$ **`0.1568`** (**+10.3%**)
- **Kết luận:** Luật kết hợp & chuỗi tuần tự từ Step 5 giúp cải thiện rõ rệt chất lượng xếp hạng trên cả 4 cụm khách hàng.
