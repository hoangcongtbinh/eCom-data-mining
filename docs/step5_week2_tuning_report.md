# Báo cáo Tiến độ Tuần 2 — Step 5: Benchmark & Tuning Siêu tham số trên Tập Train Thật

**Người thực hiện:** Huy Hoàng (TV3 - Step 5)  
**Script thử nghiệm:** `scripts/tune_step5_params.py`  
**Dữ liệu đầu vào:** `data/processed/sessions_baskets.parquet` (lọc cứng `split == 'train'`), `data/processed/products_meta.parquet`

---

## 1. Thống kê nhanh tập `train` thật
- **Số phiên `train`:** `165,342` phiên
- **Số sản phẩm phân biệt (`items`):** `68,417`
- **Số ngành hàng phân biệt (`categories`, bỏ `'unknown'`):** `126` (trên `123,281` giỏ hợp lệ)
- **Số sản phẩm `Frequent Item` (`eligible_for_training == True`):** `13,884`
- **Độ dài trung bình:**
  - `items_basket`: `3.504`
  - `categories_basket`: `1.310`
  - `item_sequence`: `5.469`

---

## 2. Kết quả Benchmark Lưới tham số (FP-Growth)

### 2.1. Mức `category` (bỏ `'unknown'`, lọc `lift > 1.0`)
| `min_support` | `min_confidence` | Số luật | Lift TB | Lift cao nhất | Thời gian (s) | RAM đỉnh (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.1 | 2 | 11.1649 | 11.1649 | 0.37 | 398.7 |
| 0.005 | 0.2 | 2 | 11.1649 | 11.1649 | 0.40 | 399.0 |
| 0.010 | 0.1 | 0 | 0.0000 | 0.0000 | 0.38 | 399.0 |
| 0.010 | 0.2 | 0 | 0.0000 | 0.0000 | 0.37 | 399.0 |
| 0.020 | 0.1 | 0 | 0.0000 | 0.0000 | 0.36 | 399.0 |
| 0.020 | 0.2 | 0 | 0.0000 | 0.0000 | 0.33 | 399.0 |

### 2.2. Mức `item` (lọc `Frequent Item` + `Top-N`, lọc `lift > 1.0`)
| `Top-N` | `min_support` | `min_confidence` | Số luật | Lift TB | Lift cao nhất | Thời gian (s) | RAM đỉnh (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 0.001 | 0.1 | 854 | 14.7070 | 88.1425 | 0.53 | 423.0 |
| 300 | 0.001 | 0.2 | 462 | 16.6187 | 88.1425 | 0.44 | 423.2 |
| 300 | 0.002 | 0.1 | 206 | 9.5538 | 45.1690 | 0.37 | 422.4 |
| 300 | 0.002 | 0.2 | 104 | 12.1620 | 45.1690 | 0.37 | 422.4 |
| 300 | 0.005 | 0.1 | 22 | 5.7217 | 16.3904 | 0.32 | 415.1 |
| 300 | 0.005 | 0.2 | 13 | 6.8524 | 16.3904 | 0.30 | 415.7 |
| **500** | **0.001** | **0.1** | **613** | **15.5594** | **78.3745** | **0.60** | **450.1** |
| 500 | 0.001 | 0.2 | 325 | 17.9378 | 78.3745 | 0.48 | 450.3 |
| 500 | 0.002 | 0.1 | 137 | 8.2223 | 22.6412 | 0.42 | 444.7 |
| 500 | 0.002 | 0.2 | 62 | 9.3569 | 22.6412 | 0.44 | 444.6 |
| 500 | 0.005 | 0.1 | 18 | 6.3155 | 18.7835 | 0.34 | 441.7 |
| 500 | 0.005 | 0.2 | 10 | 8.1055 | 18.7835 | 0.32 | 441.7 |
| 800 | 0.001 | 0.1 | 495 | 16.2604 | 77.2266 | 0.80 | 488.8 |
| 800 | 0.001 | 0.2 | 265 | 18.5501 | 77.2266 | 0.64 | 488.9 |
| 800 | 0.002 | 0.1 | 107 | 9.0282 | 24.8157 | 0.49 | 479.1 |
| 800 | 0.002 | 0.2 | 53 | 10.2268 | 24.8157 | 0.52 | 479.0 |
| 800 | 0.005 | 0.1 | 13 | 5.5109 | 7.2475 | 0.40 | 478.9 |
| 800 | 0.005 | 0.2 | 7 | 6.1900 | 7.2475 | 0.40 | 478.9 |

---

## 3. Sequential Patterns (`A -> B`, `count >= 5`)
- **Tổng số cặp chuyển tiếp (`count >= 5`):** `16,355` cặp
- **Thời gian chạy:** `0.44s`
- **Một số cặp tiêu biểu:**
  - `4802855 (electronics.audio.headphone | jbl) -> 4802855 (electronics.audio.headphone | jbl)`: `prob=1.0000`, `count=20`
  - `28300540 (accessories.wallet | petek) -> 28300251 (accessories.wallet | picard)`: `prob=1.0000`, `count=9`

---

## 4. Bộ tham số mặc định đã chốt
Dựa trên tiêu chí tốc độ (< 30s), an toàn RAM (< 2GB) và chất lượng luật (200 – 2,000 luật/cụm):
- **Mức `category`:** `min_support_cat = 0.005`, `min_confidence_cat = 0.1`, `lift > 1.0`
- **Mức `item`:** `top_n_items = 500` (trong nhóm `Frequent Item`), `min_support_item = 0.001`, `min_confidence_item = 0.1`, `lift > 1.0` -> sinh `613` luật, `avg_lift = 15.56`, chạy `0.60s`, RAM đỉnh `450.1 MB`.
- **Sequential Pattern:** `min_seq_count = 5` (tuân thủ `DATA_CONTRACT.md`).

Đã cập nhật bộ tham số này vào `src/mine_rules.py` và `notebooks/step5_rules_mining.ipynb`. Sẵn sàng nhận `data/clustering/user_clusters.parquet` ở Tuần 3.
