# AUDIT — Đối chiếu `docs/` với mã nguồn & dữ liệu thực tế (Theo từng thành viên)

> **Trạng thái dữ liệu hiện tại (đã chạy lại Step 6 bằng `python -m ...`):**
> - `verify_schema.py --stage all`: **PASS** (10/10 file `.parquet` đúng schema & kiểu dữ liệu).
> - `verify_step1_3.py`: **PASS** (`ok: true`, 0 lỗi, 0 bot user lọt vào output, 0 rò rỉ `target_future`).
> - `qa_downstream.py --require-downstream` & `repro_check.py --require-downstream` *(với `PYTHONPATH=.`)*: **PASS** (`ok: true`, 36 feature LightGBM độc lập với `target_future`).
> - `candidates_val_test.parquet`: 800,000 dòng, 0 null, 0 overlap `observed_history`, **`rule_boost_score > 0`: 82,983 dòng** (`max = 14.31819`).
> - `recs_output.parquet`: 800,000 dòng (5 model × 8,000 test users × Top-20), 0 mismatch `is_hit`, `lightgbm` có **6,039** dòng giải thích `"Luật cụm ..."`.
> - `eval_metrics.parquet`: 180 dòng, 0 null, đúng schema `DATA_CONTRACT.md` §2.11 (`lightgbm`: `NDCG@10 = 0.061139`, `HitRate@10 = 0.1655`; `hybrid`: `NDCG@10 = 0.057266`, `HitRate@10 = 0.15475`).

---

## 1. Chi tiết mục THIẾU / LỆCH & nghi ngờ logic theo từng thành viên

### Minh Huy (TV4) — Step 6 Tầng 1 & Hybrid (`src/cf_als_retrieval.py`)
- **Shortcut nuốt lỗi vẫn còn trong code:** `src/cf_als_retrieval.py:151-162` bọc `score_candidates_by_rules` trong `except Exception:` và trả `0.0` im lặng (không log). Trước khi chạy lại bằng `python -m src.cf_als_retrieval --export`, chính dòng này đã nuốt `ModuleNotFoundError` khiến `candidates_val_test.parquet` có **0 / 800,000** dòng `rule_boost_score > 0`. *(Dữ liệu mới đã có 82,983 dòng > 0, nhưng code vẫn cần sửa để không tái diễn).*
- **Bỏ qua cờ `eligible_for_training`:** `src/cf_als_retrieval.py:40-47,603-605` đưa toàn bộ **69,036** item Train vào ma trận CF/ALS (gồm 55,119 `Rare Item`), không lọc `eligible_for_training == True` (13,917 item) như `docs/DATA_CONTRACT.md:135,209`.
- **Thiếu file riêng `data/recs/recs_hybrid.parquet`:** Được liệt kê trong `docs/project_plan.md:26,125`, hiện gộp chung vào `recs_output.parquet` (`src/cf_als_retrieval.py:646`).
- **Lệch thang đo & tập ứng viên khi tính `hybrid_score`:**
  - `src/cf_als_retrieval.py:326-359`: `raw_cf` lấy từ full vector `cf_all`, còn `raw_als` chỉ tra trong `als_map` (Top-100 ALS) và default `0.0` cho item đến từ Item-CF nhưng ngoài Top-100 ALS.
  - `src/cf_als_retrieval.py:311-323` vs `355-359`: `zero_history` fallback gán `hybrid_score = pop_score` (chuẩn hóa global), khác thang min-max theo user của nhóm non-zero.
- **Lưu ý hiệu năng khi chạy lại:** cần đặt `OPENBLAS_NUM_THREADS=1` để tránh tranh chấp 12 luồng OpenBLAS bên trong `implicit` ALS.
- *(Khớp hoàn toàn: có dùng `implicit` ALS với `recalculate_user=True` ở dòng 269 và Item-CF cosine similarity ma trận thưa).*

### Công Anh (TV2) — Step 4 Clustering & Step 6 LightGBM (`src/clustering.py`, `src/reranker_lgbm.py`)
- **Ghi đè benchmark độc lập của `item_cf`, `als`, `hybrid`:** `src/reranker_lgbm.py:713-742` xếp hạng lại **chỉ trong Top-50 ứng viên Hybrid** rồi ghi đè `item_cf`, `als`, `hybrid` trong `data/recs/recs_output.parquet` (thực tế: 0/160,000 dòng của 3 model này nằm ngoài Top-50 `candidates_val_test.parquet`). Điều này làm sai lệch so sánh với Top-20 toàn catalog (VD `als` full-catalog `NDCG@10 = 0.035198` vs ghi đè từ Top-50 là `0.050200`).
- **Trộn thang đo lệch khi tính `final_score`:** `src/reranker_lgbm.py:655-658,673-676` cộng `lgbm_norm_score` (`[0, 1]`) với `als_score` **chưa chuẩn hóa** (`[0, 1.52]`) và `hybrid_score` (`[0, 1]`).
- **Chuẩn hóa điểm không nhất quán & rò nhẹ thống kê giữa `val`/`test`:**
  - `src/reranker_lgbm.py:477-478` chuẩn hóa min-max `rank_pred` toàn cục trên `test`, còn dòng `641` chuẩn hóa theo từng fold trên `val`.
  - `src/reranker_lgbm.py:264` tính `cluster_mean_price` trên `candidates_val_test` (gộp chung `val` và `test`).
  - `src/reranker_lgbm.py:651-672` chọn `best_alpha` trên chính OOF `val` của mô hình vừa train bằng 3-fold `GroupKFold` trên `val`.
- **Thiếu `Yellowbrick` và `UMAP` (Step 4):** `docs/project_plan.md:45,111` ghi dùng `Yellowbrick` và `PCA/UMAP`, nhưng `src/clustering.py:15-26,296-326` chỉ dùng `PCA` + `matplotlib`/`seaborn`.
- **Toàn bộ `zero_history` user bị gán vào cụm `0`:** `src/clustering.py:518-520` đẩy 1,863 val + 1,799 test user (RFM toàn 0) vào `Cart_Hesitant_Explorers` thay vì tách nhãn/cụm cold-start riêng, dễ làm méo phân tích hành vi cụm `0`.
- **Lệch mô tả cột `recs_output.parquet` giữa plan và contract:** `docs/project_plan.md:139` ghi gồm `als_score`, `rule_score`, `lgbm_score`, `reason`; code tuân theo `docs/DATA_CONTRACT.md:301-309` (`final_score`, `is_hit`, `explanation`).
- *(Khớp hoàn toàn: `user_clusters.parquet` đủ 80,000 user, đúng schema; 36 feature LightGBM độc lập hoàn toàn với `target_future`).*

### Huy Hoàng (TV3) — Step 5 Rules (`src/mine_rules.py`, `src/rule_scorer.py`)
- **64.4% chuỗi tuần tự là self-loop (`A → A`):** `src/mine_rules.py:308-312` không lọc `src == tgt`, khiến `seq_patterns_by_cluster.parquet` có **8,118 / 12,599** dòng tự chuyển tiếp về chính sản phẩm đó (và chỉ lấy 15 phần tử cuối mỗi phiên ở dòng 307).
- **Thiếu `PrefixSpan`:** `docs/project_plan.md:25,46,124` và `requirements.txt:27` ghi dùng `prefixspan`, nhưng `src/mine_rules.py:282-351` không import/gọi `prefixspan` — chỉ đếm cặp chuyển tiếp liền kề 1 bước (`A → B`).
- **Tách luật nhiều vế trong `rule_scorer.py`:** `src/rule_scorer.py:88-105,154-169` tách luật `A,B → C` thành các cặp đơn `(A → C)` và `(B → C)` độc lập; user chỉ có `A` vẫn ăn nguyên `Lift` của `A,B → C` (ảnh hưởng 14 luật multi-antecedent và 2 luật multi-consequent hiện có).
- **Không khớp comment vs công thức & mẫu số `support`:**
  - `src/rule_scorer.py:171-174`: comment nhắc `log1p`, code dùng `max(0.0, lift - 1.0)`.
  - `src/mine_rules.py:173,205`: lọc giỏ `len >= 1` sau khi cắt Top-300 / bỏ `unknown`, làm mẫu số `support` là số giỏ còn lại sau lọc thay vì tổng số phiên của cụm.
- **Linh hoạt path trong `RuleScorer`:** `src/rule_scorer.py:107-111` cache đường dẫn tương đối `"data/rules/..."` và không truyền path tùy chỉnh qua `score_candidates_by_rules`.
- *(Khớp hoàn toàn: `rules_by_cluster.parquet` (410 dòng) và `seq_patterns_by_cluster.parquet` (12,599 dòng) đúng schema, 410 `rule_id` duy nhất, `lift > 1.0`, `count >= 5`, chữ ký `score_candidates_by_rules` đúng `DATA_CONTRACT.md` §2.8).*

### Hoàng Công (Leader) — Data Contract, EDA, Evaluate, Error Analysis, App & Báo cáo cuối kỳ
- **Thiếu biểu đồ & tính năng trên Streamlit (`app/app.py`):**
  - `app/app.py:323-423` (Tab 4): chưa hiển thị danh sách **Luật kích hoạt** theo cụm cho user đang chọn (`docs/project_plan.md:48`), mới chỉ hiện 1 chuỗi `explanation`.
  - `app/app.py:91-194` (Tab 1): thiếu biểu đồ phân bố giờ/ngày và biểu đồ so sánh session gốc vs `> 30` phút (`docs/project_plan.md:48`).
  - `app/app.py:2,62`: vẫn gắn nhãn `v1`; sidebar (`app/app.py:68-78`) chưa hiển thị trạng thái `error_analysis_summary.parquet` / `showcase_cases.parquet`.
- **Thiếu `eval_metrics.parquet` trong validator schema** *(phối hợp TV1)*: `scripts/verify_schema.py:136-174` (`RECS_SCHEMAS`) bỏ sót `data/recs/eval_metrics.parquet` dù có trong `docs/DATA_CONTRACT.md:313-322,336-337`.
- **Lệch ngưỡng `cold_start`:** `src/error_analysis.py:23` dùng `<= 5`, lệch với `<= 3` (`src/evaluate.py:74`, `docs/DATA_CONTRACT.md:321`) và `<= 4` (`scripts/build_step1_3.py:298`).
- **`showcase_cases.parquet` bị trùng user giữa các model:** `src/error_analysis.py:147-159` chọn top-10 `showcase_hit` gộp tất cả mô hình, dẫn tới **10 dòng chỉ có 5 `user_id` duy nhất**.
- **So sánh session gốc trong EDA:** `scripts/eda_step1_3.py:266` group theo `user_session` không kèm `user_id` (giả định `user_session` duy nhất toàn cục).
- **Thiếu sản phẩm báo cáo cuối kỳ (Tuần 15–16):** `docs/project_plan.md:22,48,154,159` liệt kê Slide, PDF LaTeX, video demo ~2 phút; hiện chưa có file `.tex`/`.pptx`/`.pdf`/`.mp4` nào trong repo.
- *(Khớp hoàn toàn: `evaluate.py` đủ `K=5,10,20` và 3 `user_group`; `app.py` đủ 4 Tab, dùng `@st.cache_data`, có highlight HIT & đối chiếu Ground Truth).*

### Hải Anh (TV1) — Step 1–3 ETL & QA (`scripts/normalize_raw.py`, `scripts/build_step1_3.py`, `scripts/qa_downstream.py`, `scripts/repro_check.py`)
- **Lỗi `PYTHONPATH` khi chạy trực tiếp QA:** `scripts/qa_downstream.py:120` import `from src.reranker_lgbm import ...`, nên chạy `python scripts/qa_downstream.py` hoặc `python scripts/repro_check.py` (không có `PYTHONPATH=.`) bị `ModuleNotFoundError: No module named 'src'`.
- **Lệch plan cũ (đã khớp contract mới):** `scripts/build_step1_3.py:68-83,86-129,466-544` dùng hash `user_id` Polars thay vì `train_test_split`, giữ toàn bộ non-bot user (gồm 32,097/64,000 train user `< 5` event) và toàn bộ item — khớp `docs/DATA_CONTRACT.md:51-52` & `docs/TEAM_HANDOFF.md:147-148`, chỉ cần đồng bộ lại câu chữ trong `docs/project_plan.md`.
- **Lệch nhỏ công thức `cart_abandonment_rate`:** `scripts/build_step1_3.py:426-434` thêm `.clip(0, None)` (hợp lý vì có 3,838 train user `cart < purchase`), nhưng `docs/DATA_CONTRACT.md:162` chưa ghi rõ.
- **Ghi chú nhỏ:** `scripts/normalize_raw.py:23` cho phép `remove_from_cart` nhưng dữ liệu thực có 0 dòng loại này; `scripts/build_step1_3.py:586` nén `zstd` (được phép trong `DATA_CONTRACT.md:12`).
- *(Khớp hoàn toàn: 4 bảng `data/processed/*.parquet` pass 100% schema, 0 null, 0 overlap split, 0 bot user, 0 rò rỉ `target_future`).*

---

## 2. Tóm tắt việc các thành viên cần làm

| Thành viên | Mức ưu tiên | Việc cần làm cụ thể |
| :--- | :---: | :--- |
| **Huy Hoàng (TV3)** | **Cao** | • Lọc `src != tgt` trong `src/mine_rules.py:308-312` để loại 64.4% self-loop `A → A` *(nếu không chủ đích dùng cho cùng item)*.<br>• Sửa `src/rule_scorer.py` để kiểm tra đủ vế trái cho luật nhiều item (hoặc chỉ giữ luật đơn) và thống nhất công thức `log1p` vs `lift - 1`.<br>• Ghi rõ trong báo cáo việc dùng ma trận chuyển tiếp 1 bước thay cho `PrefixSpan` (hoặc bổ sung `PrefixSpan`). |
| **Minh Huy (TV4)** | **Cao** | • Bỏ `except Exception:` nuốt lỗi ở `src/cf_als_retrieval.py:160-162` (đổi thành raise lỗi rõ hoặc log warning + thêm `sys.path` / hướng dẫn `python -m`).<br>• Quyết định rõ có lọc `eligible_for_training == True` khi train CF/ALS hay không; nếu giữ toàn bộ catalog thì cập nhật lại `DATA_CONTRACT.md`.<br>• Chuẩn hóa `raw_als` nhất quán cho ứng viên ngoài Top-100 ALS và đồng bộ thang điểm fallback `zero_history`; cập nhật số liệu thật trong `report/step6_tv4_retrieval_hybrid_report.md` (ghi rõ đã gộp `recs_hybrid` vào `recs_output.parquet`). |
| **Công Anh (TV2)** | **Cao** | • Ngừng ghi đè `item_cf`, `als`, `hybrid` trong `src/reranker_lgbm.py:713-742` (chỉ cập nhật/append `lightgbm` vào `recs_output.parquet` để giữ nguyên benchmark độc lập của TV4).<br>• Chuẩn hóa `als_score` trước khi trộn `final_score`, đồng nhất cách min-max `rank_pred` giữa `val`/`test`, và tính `cluster_mean_price` chỉ trên tập `val` (hoặc `train`) thay vì gộp `val + test`.<br>• Tách/đánh dấu riêng `zero_history` thay vì đẩy hết vào cụm `0` trong `src/clustering.py`.<br>• Cập nhật `report/step6_lgbm_reranker_report.md` (đang ghi 32 feature & số liệu mock cũ). |
| **Hoàng Công (Leader)** | **Trung bình** | • Bổ sung **Luật kích hoạt** ở Tab 4 và biểu đồ giờ/ngày + so sánh session ở Tab 1 trên `app/app.py`; cập nhật nhãn `v1` & trạng thái `error_summary`/`showcase_cases` ở sidebar.<br>• Thống nhất ngưỡng `cold_start` (`<= 3`) giữa `evaluate.py` và `error_analysis.py`; sửa `error_analysis.py:147-159` tránh trùng `user_id` trong `showcase_cases.parquet`.<br>• Thêm `eval_metrics.parquet` vào `scripts/verify_schema.py` và đồng bộ `project_plan.md` với `DATA_CONTRACT.md`.<br>• Hoàn thiện Slide, báo cáo PDF LaTeX và quay video demo ~2 phút (Tuần 15–16). |
| **Hải Anh (TV1)** | **Thấp** | • Thêm `sys.path.insert(0, str(root))` (hoặc chạy `python -m`) trong `scripts/qa_downstream.py` / `scripts/repro_check.py` để không cần `PYTHONPATH=.` thủ công.<br>• Bổ sung mô tả `.clip(0, None)` của `cart_abandonment_rate` vào `docs/DATA_CONTRACT.md:162`.<br>• Phối hợp Leader review chống leakage nếu TV2/TV3/TV4 chạy lại sau khi sửa các mục trên. |

**Thứ tự chạy lại khuyến nghị nếu sửa code:** `TV3 (mine_rules)` → `TV4 (OPENBLAS_NUM_THREADS=1 python -u -m src.cf_als_retrieval --export)` → `TV2 (reranker_lgbm)` → `Leader (evaluate + error_analysis + verify_schema --stage all + qa_downstream + repro_check)`.
