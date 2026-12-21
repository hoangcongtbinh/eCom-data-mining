# Báo cáo Module Step 6 (Tầng 1 & Hybrid Retrieval) — TV4 (Nguyễn Minh Huy)

> **Mã nguồn:** `src/cf_als_retrieval.py`  
> **Đầu ra theo Data Contract:** `data/recs/candidates_val_test.parquet` (§2.9) và phần TV4 trong `data/recs/recs_output.parquet` (§2.10)  
> **Trạng thái dữ liệu hiện tại:** Đã kiểm chứng chạy xanh trên dữ liệu mock (1,000 users, 500 items); sẵn sàng cắm dữ liệu thật 5.67 GB khi TV1/TV2/TV3/Leader bàn giao đủ.

---

## 1. Kiến trúc Tầng 1 (Retrieval & Hybrid)

1. **Dựng ma trận thưa chống Data Leakage (`build_interaction_matrices`, `build_observed_matrix`):**
   - Tập `train` (`split='train', split_part='full'`) được chuyển thành ma trận thưa `scipy.sparse.csr_matrix` kích thước $(N_{\text{train\_users}} \times N_{\text{train\_items}})$ với trọng số `interaction_score` (`view=1.0`, `cart=2.5`, `purchase=5.0`).
   - Tập `val` / `test` chỉ đọc `split_part='observed_history'` (70% lịch sử đầu), tuyệt đối không đụng vào `target_future` (30% cuối).
   - **Catalog huấn luyện chỉ gồm item `eligible_for_training == True`** (`train_interactions >= 10`, `DATA_CONTRACT.md` §2.4/§2.6). Rare/Unseen Item không vào ma trận CF/ALS (nên không được gợi ý), nhưng vẫn được giữ nguyên trong `target_future` để đánh giá trung thực. Script báo lỗi rõ ràng nếu file `interactions_split.parquet` thiếu cột này.
2. **Item-based Collaborative Filtering (`ItemCFModel`):**
   - Chuẩn hóa L2 theo từng vector sản phẩm và tính độ tương đồng Cosine trên ma trận thưa: $\text{Sim} = \hat{R}^T \hat{R}$, gán đường chéo chính bằng $0$ để tránh tự gợi ý chính nó.
   - Điểm dự đoán cho user: $\text{score}(u) = r_u \cdot \text{Sim}$, lọc bỏ các sản phẩm user đã tương tác trong `observed_history`.
3. **ALS với Fold-in (`ALSFoldInModel`):**
   - Huấn luyện `implicit.als.AlternatingLeastSquares` trên `train_csr`.
   - Khi suy luận cho user `val`/`test` (không nằm trong `train_csr`), dùng `recalculate_user=True` để chiếu vector `observed_history` (70% đầu) vào không gian ẩn ngay lập tức mà **không cần train lại mô hình**.
4. **Hybrid Rule Boost & Cold-Start Fallback (`HybridRetriever`):**
   - Chuẩn hóa Min-Max theo từng user cho 3 thành phần (`als_score`, `item_cf_score`, `rule_boost_score`) và tổng hợp:
     $$\text{hybrid\_score} = \alpha \cdot \text{ALS}_{\text{norm}} + \beta \cdot \text{CF}_{\text{norm}} + \gamma \cdot \text{Rule}_{\text{norm}}$$
     (mặc định $\alpha=0.55, \beta=0.30, \gamma=0.15$).
   - **Điểm ALS cho mọi ứng viên:** tập ứng viên là hợp của Top-100 ALS và Top-100 Item-CF (bổ sung Popularity nếu thiếu). `als_score` của *mọi* ứng viên được tính bằng tích vô hướng $q_i \cdot p_u$ với vector user fold-in (`ALSFoldInModel.score_items`), không còn gán `0.0` cho item chỉ đến từ Item-CF.
   - Gọi `src.rule_scorer.score_candidates_by_rules(observed_items, candidate_items, cluster_id)` của TV3. Lỗi từ `rule_scorer` **không còn bị nuốt im lặng**: script dừng với lỗi rõ ràng. `rule_boost_score = 0.0` chỉ hợp lệ khi user không có `cluster_id` hoặc thiếu file luật, và khi đó script in `[WARNING]`. Sau khi xuất, script in số dòng `rule_boost_score > 0` để kiểm tra nhanh.
   - **Cold-start fallback (`PopularityModel`):** Nếu user có `observed_history` rỗng (hoặc không có item nào thuộc catalog huấn luyện), trả về Top-N sản phẩm phổ biến nhất. `hybrid_score` của nhóm này cũng được min-max theo user về $[0, 1]$, cùng thang với nhóm warm.
5. **Đầu ra:**
   - `data/recs/candidates_val_test.parquet` (§2.9): Top-50 ứng viên cho val/test → đầu vào LightGBM của TV2.
   - `data/recs/recs_output.parquet` (§2.10): Top-20 test của `popularity`, `item_cf`, `als`, `hybrid`.
   - `data/recs/recs_hybrid.parquet` (theo `project_plan.md`): Top-20 Hybrid riêng, kèm `cluster_id`, `item_cf_score`, `als_score`, `rule_boost_score`, `hybrid_score`, `is_cold_start`, `is_hit`, `explanation`. Bản này giữ nguyên benchmark Hybrid của TV4 kể cả khi `recs_output.parquet` bị ghi lại ở bước sau.
   - Lệnh chạy khuyến nghị: `$env:OPENBLAS_NUM_THREADS=1; python -m src.cf_als_retrieval --split test --export`.

---

## 2. Kết quả Thực nghiệm (Mock Data — 1,000 Users)

### 2.1. Tinh chỉnh siêu tham số ALS trên tập `val` (`--tune`)
| Cấu hình (`factors`, `regularization`, `iterations`) | `NDCG@10` | `Recall@10` | Ghi chú |
| :--- | :---: | :---: | :--- |
| `(32, 0.05, 15)` | `0.0249` | `0.0254` | Baseline nhỏ |
| `(64, 0.05, 15)` | `0.0321` | `0.0279` | Tăng số chiều ẩn |
| **`(64, 0.10, 20)`** | **`0.0348`** | **`0.0326`** | **Tốt nhất trên mock `val`** |

### 2.2. Kết quả Top-20 trên tập `test` (`recs_output.parquet`, 100 test users × 20 = 2,000 dòng/mô hình)
| Mô hình | Số dòng | Tỉ lệ Hit trung bình (`is_hit.mean()`) | Ghi chú |
| :--- | :---: | :---: | :--- |
| `popularity` | 2,000 | `0.0235` | Baseline toàn sàn |
| `item_cf` | 2,000 | `0.0305` | Cao nhất trên mock data |
| `als` | 2,000 | `0.0250` | ALS Fold-in (`factors=64, reg=0.1, iter=20`) |
| `hybrid` | 2,000 | `0.0225` | Chưa có `rule_boost_score` thật (đang fallback `0.0`) |

> [!NOTE]
> **Placeholder cho dữ liệu thật (Tuần 14):** Khi TV1 bàn giao 4 file `.parquet` thật, TV2 bàn giao `user_clusters.parquet` + LightGBM, TV3 merge `rule_scorer.py`, và Leader chạy `src/evaluate.py`, cần cập nhật lại bảng Benchmark 5 mô hình (`Popularity`, `Item-CF`, `ALS`, `Hybrid`, `LightGBM`) từ `data/recs/eval_metrics.parquet`.

---

## 3. Chuẩn bị Thuyết trình & Q&A Cá nhân (Tuần 15–16 — TV4)

### Điểm nhấn khi trình bày (2–3 phút)
1. **Tại sao cần 2 tầng (Retrieval → Reranking)?** Không thể đưa toàn bộ hàng chục nghìn sản phẩm vào LightGBM cho mỗi user; Tầng 1 (Item-CF + ALS + Rule Boost) rút gọn xuống **Top-50 ứng viên** chất lượng cao, giảm tải cho Tầng 2.
2. **Tại sao dùng ALS Fold-in (`recalculate_user=True`)?** Tập `val`/`test` là các user hoàn toàn mới so với `train` (chia 80/10/10 theo User). Fold-in giải bài toán tối ưu bậc 2 cho vector user mới từ 70% `observed_history` trong vài mili-giây mà không làm rò rỉ 30% `target_future`.
3. **Xử lý Cold-Start:** User chưa có lịch sử hợp lệ được chuyển sang `PopularityModel` để đảm bảo luôn đủ Top-50 ứng viên cho LightGBM và Top-20 gợi ý.
