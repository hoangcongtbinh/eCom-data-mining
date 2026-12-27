# Tóm tắt Toàn bộ Dự án `eCom-data-mining` (Bản chốt cuối — Global Time Split `17/7/7`)

> **Tài liệu đọc nhanh trong 5 phút** dành cho họp nhóm & chuẩn bị bảo vệ: gom trọn **Bài toán**, **Dữ liệu**, **Thuật toán + Công thức thực tế**, **Kết quả chốt cuối**, và **Q&A phản biện**.

---

## 1. Tóm tắt Bài toán (Problem Formulation)

- **Bối cảnh:** Khai phá hành vi mua sắm đa ngành hàng và xây dựng **Hệ thống Khuyến nghị Lai 2 tầng theo Cụm Khách hàng** (giống mục *"Gợi ý hôm nay / Dành riêng cho bạn"* trên trang chủ Shopee) trên bộ log **REES46 eCommerce Behavior (`2019-Oct.csv`)**.
- **Định nghĩa Input → Output → Ground Truth (Batch 7-day Forecast):**
  - **Input (đóng băng tại `2019-10-25 00:00 UTC`):** Toàn bộ lịch sử quan sát trước mốc cắt (`01–24/10`, `split_part = "observed_history"`), vector RFM và cụm khách hàng.
  - **Output (`recs_output.parquet`):** Danh sách có thứ hạng **Top-20 `product_id`** kèm `final_score` và `explanation` dự đoán user sẽ tương tác trong tuần cuối **`25–31/10`**.
  - **Ground Truth (`target_future`):** Tập hợp toàn bộ `product_id` user thực sự phát sinh `view`, `cart`, hoặc `purchase` trong **`25–31/10`** (chấm nhị phân `is_hit` cho `Precision@K`, `Recall@K`, `NDCG@K`, `HitRate@K` tại `K = 5, 10, 20`).
- **Tách rạch ròi 2 nhánh nghiệp vụ (không trộn luật chơi):**
  1. **Discovery (`exclude_seen = True` — Pipeline chính `src/` & Mở rộng 1):** Cấm gợi ý lại sản phẩm user đã xem → đo năng lực gợi ý khám phá **sản phẩm mới**.
  2. **Re-engagement (`allow_seen = True` — Mở rộng 2):** Cho phép nhắc lại món user vừa quan tâm kết hợp sản phẩm mới → giống mục *"Xem lại sản phẩm bạn vừa quan tâm"*.

---

## 2. Dữ liệu & Chiến lược Chống Rò rỉ (`Global Time Split 17/7/7`)

### 2.1. Quy mô làm sạch dữ liệu thô (`scripts/normalize_raw.py` & `scripts/build_step1_3.py`)

| Bước xử lý | Quy mô thực tế | Ghi chú kỹ thuật |
| :--- | ---: | :--- |
| Dữ liệu gốc `2019-Oct.csv` (5.67 GB) | `42,448,764` dòng | Tháng 10/2019 (`01/10 → 31/10 UTC`) |
| Loại dòng lỗi giá `price <= 0` | `-68,673` dòng | Còn `42,380,091` dòng hợp lệ |
| Lọc Bot/Crawler (`>=100` event & `>=50` ev/session gốc) | `-423` users (`-81,675` dòng) | Giữ cờ audit `is_bot` trong `events_normalized.parquet` |
| Tập sạch toàn sàn | `42,298,416` dòng / `3,021,012` users | — |
| **Mẫu nghiên cứu** (hash xác định `user_id`, `seed=42`) | **`80,000` users** (`1,122,181` events) | `1,078,060` view · `24,580` cart · `19,539` purchase |
| Tái định nghĩa phiên (`> 30` phút) trên dòng thời gian đầy đủ | `206,007` phiên | Train (`01–17/10`): `132,645` phiên gốc → `112,303` phiên mới; duration TB giảm `847.5s → 354.4s` |
| Phiên vắt qua mốc `18/10 00:00` / `25/10 00:00 UTC` bị loại | **6 / 206,007 phiên (`0.003%`)** | Đảm bảo **0% cắt ngang phiên** (*Zero Mid-session Cut*) |

### 2.2. Chia tập theo Mốc Thời gian Toàn cục (`17 / 7 / 7` ngày)

| Split | Cửa sổ `target_future` | Cửa sổ `observed_history` | Tổng Users | Warm Users | `zero_history` (User mới) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`train`** | — | `01–17/10` (17 ngày) | `51,864` | `51,864` (`100%`) | `0` (`0%`) |
| **`val`** | `18–24/10` (tròn 7 ngày) | `01–17/10` (17 ngày) | `29,762` | `13,904` (`46.7%`) | `15,858` (`53.3%`) |
| **`test`** | `25–31/10` (tròn 7 ngày) | `01–24/10` (24 ngày) | `27,069` | `14,792` (`54.6%`) | `12,277` (`45.4%`) |

- **Catalog sản phẩm (`products_meta.parquet`, `74,675` items):**
  - `Frequent Item` (`train_interactions >= 10`): **`10,131`** items (`18.5%` catalog Train, phủ `65.5%` cặp target Test).
  - `Rare Item` (`1–9` tương tác Train): **`44,939`** items (`81.5%` catalog Train, phủ `21.0%` cặp target Test).
  - `Unseen Item` (`0` tương tác Train): **`19,605`** items (chưa xuất hiện trước `18/10`, chiếm `13.2%` cặp target Test — **0% được mô hình gợi ý**, tránh gợi ý đồ chưa ra mắt).
- **4 Bất biến Anti-Leakage đã khóa cứng bằng QA (`verify_step1_3.py`, `qa_downstream.py`, `repro_check.py` đều `ok: true`):**
  1. **Khóa kép `(user_id, split)`** cho `users_features.parquet` (`108,695` dòng) và `user_clusters.parquet`; nhãn `is_hit` ghép theo bộ ba `(user_id, product_id, split)`.
  2. **Ranh giới thời gian tuyệt đối:** `train < 18/10`; `val_obs < 18/10 <= val_tgt < 25/10`; `test_obs < 25/10 <= test_tgt`.
  3. **0% cắt ngang phiên:** Không có phiên nào trong `sessions_baskets.parquet` vắt qua mốc cắt.
  4. **Độc lập đặc trưng – nhãn:** 36/36 đặc trưng LightGBM không thay đổi giá trị khi ẩn/thay đổi `target_future`.

---

## 3. Luồng Kiến trúc & Toàn bộ Thuật toán (Step 1 → Step 7)

```mermaid
flowchart LR
    RAW["2019-Oct.csv (5.67 GB)"] --> S13["Step 1-3 (TV1)<br/>Bot Filter + Session >30p<br/>Global Time Split 17/7/7"]
    S13 --> S4["Step 4 (TV2)<br/>K-Means K=4<br/>+ Zero_History (-1)"]
    S13 & S4 --> S5["Step 5 (TV3)<br/>FP-Growth + Transition A→B<br/>(0 self-loop, issubset)"]
    S13 & S4 & S5 --> S6A["Step 6 Tầng 1 (TV4)<br/>Item-CF (Shrinkage λ=15)<br/>+ ALS Fold-in + Rule Boost<br/>(Top-50 / 55,070 items)"]
    S6A & S13 & S4 --> S6B["Step 6 Tầng 2 (TV2)<br/>LightGBM Reranker<br/>(36 features → Top-20)"]
    S6B --> S7["Step 6 Eval & Step 7 (Leader)<br/>Evaluate + Error Analysis<br/>+ Streamlit 4 Tabs"]
    S6A --> EXP["Mở rộng nghiên cứu<br/>Mở rộng 1 (Discovery) & Mở rộng 2 (Re-engage)"]
```

### Chi tiết thuật toán & tham số thực tế từng bước

| Bước | Module / Người phụ trách | Thuật toán & Công thức chính | Kết quả / Tham số thực tế |
| :---: | :--- | :--- | :--- |
| **Step 3** | `build_step1_3.py` *(Hải Anh)* | **Implicit Interaction Score:** `view = 1.0`, `cart = 2.5`, `purchase = 5.0`, cộng dồn và chặn trần `clip(0, 10.0)` | `999,931` cặp tương tác trên 3 split; `products_meta` ưu tiên tính trên Train `< 18/10` |
| **Step 4** | `src/clustering.py` *(Công Anh)* | **K-Means (`K=4`)** trên 10 đặc trưng RFM (9 cột `log1p` + `cart_abandonment_rate` + `StandardScaler`), fit chỉ trên Train (`51,864` users); so sánh GMM & DBSCAN. Tách riêng **`cluster_id = -1`** cho `zero_history` | **`Silhouette = 0.3983`** (cao nhất $K=3..8$), **`DBI = 1.0815`** (thấp nhất), **`NMI vs GMM = 0.5530`**. 4 cụm: `C0: Cart_Hesitant` (29,008), `C1: Casual_Window` (15,535), `C2: Regular_Active` (2,346), `C3: VIP_High_Spenders` (4,975) |
| **Step 5** | `src/mine_rules.py` & `src/rule_scorer.py` *(Huy Hoàng)* | **FP-Growth** (mức `category` & Top-300 `item` theo cụm) + **Next-Item Transition Matrix (`A → B`, `src != tgt`, `count >= 5`)**. `RuleScorer` kiểm tra đủ vế trái `ant_set.issubset(observed_set)` và cộng `max(0, lift - 1) + transition_prob` | **`1,261`** luật FP-Growth (`12` category, `1,249` item), **`2,927`** chuỗi chuyển tiếp (**`0` self-loop**). Kích hoạt `260,890 / 2,841,550` ứng viên. Ablation Test: **`+6.35% NDCG@10`** |
| **Step 6 Tầng 1** | `src/cf_als_retrieval.py` *(Minh Huy)* | **Phương án 3:** Train trên **100% Train catalog (`55,070` items, `>= 1`)**.<br>• **Item-CF Shrinkage Cosine:** $\text{sim}(i,j) = \frac{n_{ij}}{n_{ij}+15}\cdot\text{cosine}(i,j)$ chặn ảo giác Rare.<br>• **ALS Fold-in:** `implicit` ALS (`factors=64, reg=0.05, iter=15, recalculate_user=True`).<br>• **Hybrid:** `0.55*ALS + 0.30*CF + 0.15*Rule` (min-max per user) + Popularity fallback cho `zero_history` | `candidates_val_test.parquet`: `2,841,550` dòng (Top-50 × `56,831` val+test users); giữ nguyên benchmark độc lập toàn catalog cho `popularity`, `item_cf`, `als`, `hybrid` |
| **Step 6 Tầng 2** | `src/reranker_lgbm.py` *(Công Anh)* | **5-fold `GroupKFold` trên `val`** kết hợp **`0.6 * LGBMRanker (lambdarank)` + `0.4 * LGBMClassifier (binary, balanced)`** trên **36 đặc trưng** (điểm Tầng 1, RFM, cụm, giá, độ gắn kết ngành hàng/hãng), blend `final_score = α * lgbm_norm + (1-α) * stage1_norm` (chọn `α` trên OOF `val`) | `recs_output.parquet`: `2,706,900` dòng (5 models × `27,069` test users × Top-20); `23,515` giải thích `"Luật cụm"` |
| **Mở rộng 1 & 2** | `scripts/run_exp3_exp4_global_split.py` | • **Mở rộng 1 (Discovery, 31 features):** Stage-1 Top-50 + đồ thị **Session Co-visitation** (`52,268` nút, `a != b`, `window=5`, thưởng `1.5×` phiên mua) + Top `(cat, brand)/cat/brand` + **Trend 7 ngày cuối (`11–17/10`, sạch leakage 100%)**.<br>• **Mở rộng 2 (Re-engagement, 36 features):** Mở rộng 1 + tối đa 40 món user đã xem + 5 đặc trưng recency/score | 3-fold `GroupKFold LGBMRanker` trên `val`, đánh giá trên `test` (`27,069` users) |

---

## 4. Bảng Kết quả Chốt cuối trên `17/7/7` (`Test = 27,069` users)

### 4.1. Bảng 1 — Core Pipeline (`src/`, Discovery `exclude_seen=True`, `@10`)

| Mô hình | **ALL (`27,069`)**<br>`HR@10` / `NDCG@10` | **Warm (`14,792`)**<br>`HR@10` / `NDCG@10` | **Active `>3` (`11,320`)**<br>`HR@10` / `NDCG@10` | **Zero-hist (`12,277`)**<br>`HR@10` / `NDCG@10` |
| :--- | :---: | :---: | :---: | :---: |
| `popularity` | `16.51%` / `0.0553` | `15.67%` / `0.0457` | `15.42%` / `0.0423` | `17.52%` / `0.0669` |
| `als` (Fold-in) | `7.52%` / `0.0197` | `13.69%` / `0.0360` | `14.83%` / `0.0373` | `0.08%` / `0.0001` |
| `item_cf` (Shrinkage $\lambda=15$) | `9.03%` / `0.0253` | `16.48%` / `0.0463` | `18.09%` / `0.0488` | `0.07%` / `0.0001` |
| `hybrid` | `16.79%` / `0.0542` | `16.19%` / `0.0438` | `17.43%` / `0.0449` | `17.52%` / `0.0669` |
| **`lightgbm`** | **`17.70%` / `0.0574`** | **`17.85%` / `0.0493`** | **`19.09%` / `0.0505`** | **`17.52%` / `0.0672`** |

- **Lát cắt Warm-item (`Frequent >=10`, 13,265 warm users):** `lightgbm` đạt **`HR@10 = 19.77%`**, `NDCG@10 = 0.0572` (vs `popularity` `17.47%` / `0.0526`).
- **Kiểm định chống hoang tưởng nhóm Rare:** **`0` Unseen Item** được gợi ý; trên Top-10 Warm Users, `lightgbm` chỉ gợi ý **`1.74%` Rare** (`98.26%` Frequent), nhóm Power (`>30` events) đạt `18.85%` (vượt `popularity` `13.56%` tới **`+39.0%`**).

### 4.2. Bảng 2 — Mở rộng Nghiên cứu (Mở rộng 1 Discovery & Mở rộng 2 Re-engagement)

| Nhánh bài toán | Phiên bản | **ALL (`27,069`)**<br>`HR@10` / `NDCG@10` / `HR@20` | **Warm (`14,792`)**<br>`HR@10` / `NDCG@10` / `HR@20` | **Active `>3` (`11,320`)**<br>`HR@10` / `NDCG@10` / `HR@20` |
| :--- | :--- | :---: | :---: | :---: |
| **Discovery** *(cấm món cũ)* | `lightgbm` Top-50 (`src/`) | `17.70%` / `0.0574` / `23.14%` | `17.85%` / `0.0493` / — | `19.09%` / `0.0505` / — |
| **Discovery** *(cấm món cũ)* | **Mở rộng 1** *(+ Co-visit + Cat/Br + Trend 7d)* | **`19.26%`** / **`0.0632`** / **`25.02%`** | **`20.70%`** / **`0.0598`** / **`26.66%`** | **`22.00%`** / **`0.0611`** / **`28.26%`** |
| **Re-engagement** *(cho phép món cũ)* | **Mở rộng 2** *(Mở rộng 1 + món đã xem)* | **`30.37%`** / **`0.1285`** / **`35.82%`** | **`41.04%`** / **`0.1794`** / **`46.48%`** | **`45.17%`** / **`0.1906`** / **`50.87%`** |

- **Điểm sáng khoa học của Mở rộng 1:** Khi bỏ cắt ngang phiên, **#1 & #2 feature importance** là `retrieval_rank` (`25,651`) và `hybrid_score` (`9,495`) — chứng minh tầng **ALS + Item-CF + Luật cụm** là động lực chính cho dự đoán dài hạn 7 ngày, vượt `popularity` **`+32.1%` (Warm)** và **`+42.7%` (Active)**.

---

## 5. Bộ Q&A Chuẩn bị Phản biện (Tập trung hoàn toàn vào kiến trúc hiện tại)

1. **Tại sao nhóm thiết kế chia Global Time Split `17/7/7` và cấm cắt ngang phiên?**
   - Đúng bối cảnh triển khai thực tế của sàn eCommerce: tại mốc chốt dữ liệu (`18/10` và `25/10`), hệ thống chỉ nhìn quá khứ để dự đoán trọn **7 ngày tới** (bảo toàn đầy đủ chu kỳ ngày thường – cuối tuần) mà không bị rò rỉ thông tin tương lai từ người dùng khác.
   - Toàn bộ phiên (`>30` phút) được tái định nghĩa trước khi cắt mốc và loại đúng **6 phiên biên / 206,007 phiên (`0.003%`)** để bảo đảm **0% cắt ngang phiên** (không biến bài toán dự đoán tuần tới thành đoán click tiếp theo trong cùng buổi) đồng thời giữ nguyên ranh giới thời gian tuyệt đối `max(obs) < T <= min(tgt)`.

2. **Tại sao `zero_history` chiếm tới `45.4%` Test và điểm `ALL HR@10` (`17.70%` / `19.26%`) nhìn không quá cao?**
   - Đây là đặc trưng thực tế của bài toán dự đoán tuần mới trên sàn thương mại điện tử: `45.4%` người dùng xuất hiện ở tuần `25–31/10` là **khách mới tinh** (chưa từng có tương tác trước `25/10`, chỉ dùng được Popularity fallback `17.52%`), `13.2%` cặp đáp án là **Unseen Item** (chưa từng xuất hiện ở Train), và luật `Discovery` cấm gợi ý lại món đã xem.
   - Khi tách đúng nhóm có lịch sử để đo năng lực cá nhân hóa: **`lightgbm` đạt `19.09%` trên Active `>3` (`+23.8%` so với Popularity)** và **`19.77%` trên Warm-item**; còn **Mở rộng 1 đạt `20.70%` trên Warm (`+32.1%`) và `22.00%` trên Active (`+42.7%`)**.

3. **Tại sao đưa cả `Rare Item` (`>= 1` tương tác, `55,070` món) vào CF/ALS mà không sợ nhiễu/ảo giác, và sao không đưa luôn `Unseen Item`?**
   - **Với `Rare Item` (`21.0%` cặp target Test):** `Item-CF` áp dụng **Shrinkage Cosine** $\frac{n_{ij}}{n_{ij}+15}$ (kéo tụt các cặp chỉ trùng 1–2 user xuống gần 0, chặn hoàn toàn ảo giác `Cosine = 1.0`), còn `ALS` có L2 regularization (`reg=0.05`). Kiểm định thực tế xác nhận `lightgbm` chỉ gợi ý **`1.74%` Rare** ở Top-10 Warm Users (`98.26%` Frequent), và riêng nhóm `5–9 clicks` đạt Precision `1.48%` — hoàn toàn không bị hoang tưởng.
   - **Với `Unseen Item`:** Bộ REES46 không có ngày mở bán (`created_at`), không có tên/ảnh/mô tả sản phẩm (`54.4%` bị `category_code = unknown`). Loại 100% `Unseen Item` khỏi tập ứng viên (`0 / 2,706,900` dòng gợi ý) bảo đảm **tuyệt đối không gợi ý nhầm sản phẩm chưa ra mắt**, đồng thời báo cáo song song **Full-target** vs **Warm-item** để đánh giá công bằng.

4. **Đóng góp thực sự của Phân cụm (`K=4`) & Luật cụm (Step 5) là gì?**
   - **Cơ sở phân cụm chặt chẽ:** `K=4` đạt `Silhouette = 0.3983` (cao nhất trong $K=3..8$), `Davies-Bouldin = 1.0815` (thấp nhất), tách riêng `cluster_id = -1` cho `zero_history` tránh làm méo chân dung cụm.
   - **Đóng góp định lượng (Ablation Study):** Bổ sung luật cụm Step 5 sạch (0% self-loop, kiểm tra đủ vế trái `issubset`) nâng `NDCG@10` Test lên **`+6.35%`** (`0.0644 → 0.0685`; riêng cụm `Casual_Window_Shoppers` tăng **`+25.3%`**).
   - **Tính giải thích (Explainability):** Sinh **`23,515` lời giải thích `"Luật cụm"`** minh bạch hiển thị trực tiếp trên Tab 4 Streamlit.

5. **Tại sao trên Warm Users, `item_cf` (`16.48%`) nhỉnh hơn nhẹ `hybrid` (`16.19%`), nhưng `lightgbm` (`17.85%`) lại vượt xa cả hai?**
   - Ở Tầng 1, `Hybrid` dùng tổ hợp tuyến tính cố định `0.55*ALS + 0.30*CF + 0.15*Rule`, đặt trọng số lớn cho `ALS` (`13.69%`) hơn `Item-CF Shrinkage` (`16.48%`), nên điểm tổng hợp bị kéo nhẹ xuống giữa hai mô hình — nhưng bù lại pool Top-50 ứng viên kết hợp được cả hai nguồn.
   - Sang Tầng 2, `LightGBM Reranker` nhìn trực tiếp các điểm thành phần rời (`item_cf_score`, `als_score`, `rule_boost_score`) cùng 33 đặc trưng RFM/cụm/giá/ngành hàng để tự học trọng số phi tuyến tối ưu trên `val`, nhờ đó nhảy vọt lên **#1 tuyệt đối (`17.85%` Warm / `19.09%` Active)**.

6. **Tại sao Mở rộng 1 (`19.26%`) và Mở rộng 2 (`30.37%` ALL / `41.04%` Warm) phải tách thành 2 bảng, không so thắng–thua trực tiếp?**
   - Hai bài toán khác luật chơi và phục vụ **2 vị trí khác nhau trên giao diện sàn**: Mở rộng 1 (`exclude_seen = True`) tối ưu mục *"Có thể bạn cũng thích"* (khám phá sản phẩm mới, nơi `retrieval_rank` & `hybrid_score` là 2 đặc trưng quan trọng nhất); Mở rộng 2 (`allow_seen = True`) tối ưu mục *"Xem lại sản phẩm bạn vừa quan tâm"* (tự học tỷ lệ cân bằng **`53%` nhắc lại + `47%` gợi ý mới** trên Warm Users).

---

## 6. Phân công Nhóm & Lệnh Kiểm chứng Nhanh

- **Hoàng Công (Leader — 20%):** `DATA_CONTRACT.md`, EDA, `evaluate.py`, `error_analysis.py`, **nghiên cứu Mở rộng 1 (Discovery) & Mở rộng 2 (Re-engagement)**, Streamlit `app.py` (4 Tabs), Báo cáo & Slide.
- **Hải Anh (TV1 — 20%):** `normalize_raw.py`, `build_step1_3.py` (`17/7/7`), `verify_step1_3.py`, `qa_downstream.py`, `repro_check.py`.
- **Công Anh (TV2 — 20%):** `src/clustering.py` (`K=4` + cụm `-1`), `src/reranker_lgbm.py` (36 features).
- **Huy Hoàng (TV3 — 20%):** `src/mine_rules.py` (0 self-loop), `src/rule_scorer.py` (`issubset`), `eval_step5_ablation.py`.
- **Minh Huy (TV4 — 20%):** `src/cf_als_retrieval.py` (Item-CF Shrinkage $\lambda=15$, ALS Fold-in, Hybrid Top-50).

```powershell
# Kiểm định nhanh toàn bộ hợp đồng & chống leakage (không cần train lại)
python scripts/verify_schema.py --stage all
python scripts/verify_step1_3.py --train-end 2019-10-18 --val-end 2019-10-25
python scripts/qa_downstream.py --require-downstream
python scripts/repro_check.py --require-downstream

# Chạy ứng dụng Demo Streamlit (4 Tabs)
streamlit run app/app.py
```
