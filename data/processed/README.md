# Quy ước dữ liệu trong `data/processed`

Tài liệu này mô tả các file Parquet được tạo bởi pipeline TV1 (Step 1–3). Đọc tài liệu này trước khi dùng dữ liệu cho Clustering, Rule Mining hoặc Recommender System.

## 1. Các file trong thư mục

| File | Vai trò | Trạng thái |
|---|---|---|
| `events_normalized.parquet` | Event trung gian sau chuẩn hóa raw CSV | Trung gian, không phải file bàn giao chính |
| `products_meta.parquet` | Catalog Product và thống kê hành vi trên Train | Bàn giao chính |
| `users_features.parquet` | Feature User và nhóm hoạt động | Bàn giao chính |
| `sessions_baskets.parquet` | Session, giỏ hàng và chuỗi sản phẩm | Bàn giao chính |
| `interactions_split.parquet` | Tương tác User–Item theo split | Bàn giao chính |
| `smoke/` | Kết quả chạy thử trên mẫu nhỏ | Chỉ dùng kiểm thử |

Các file Parquet dùng kiểu Apache Parquet và được nén bằng Zstandard. Không đọc toàn bộ `events_normalized.parquet` vào pandas khi không cần thiết; hãy dùng Polars LazyFrame hoặc chỉ lấy mẫu.

## 2. Quy tắc chung

### 2.1. Làm sạch

Step 1 chỉ loại các dòng thực sự lỗi hoặc không hợp lệ khỏi dữ liệu chuẩn hóa:

- Thiếu hoặc không parse được `event_time`, `user_id`, `product_id`, `category_id`.
- `event_type` không thuộc `view`, `cart`, `purchase`, `remove_from_cart`.
- `price` không parse được hoặc `price <= 0`.

User ít event và Product ít interaction **không bị xóa khỏi dữ liệu sạch**. `category_code` và `brand` thiếu được chuẩn hóa thành `unknown`.

### 2.1.1. Cờ Bot/Crawler

Raw REES46 không có User-Agent hoặc IP, vì vậy pipeline dùng heuristic hành vi
bảo thủ và có thể tái lập:

- User có ít nhất `100` event hợp lệ trong toàn kỳ quan sát; và
- trung bình ít nhất `50` event trên mỗi `user_session` gốc.

Các dòng hợp lệ vẫn được giữ trong `events_normalized.parquet` cùng hai cột audit:

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `is_bot` | `Boolean` | User có bị rule Bot/Crawler gắn cờ hay không |
| `bot_reason` | `String` nullable | Lý do gắn cờ, hiện là `high_events_per_original_session` |

Dữ liệu raw không bị sửa hoặc xóa. `build_step1_3.py` loại toàn bộ User có
`is_bot=true` khỏi bốn bảng bàn giao; các cờ vẫn được giữ trong bảng normalized
để audit. Thống kê trước/sau lọc nằm tại
`report/task1_Hanh/bot_filter_summary.md` và JSON normalization summary.

### 2.2. Chia User

Pipeline hiện tại chọn tối đa 80.000 User bằng thứ tự hash deterministic của `user_id`, với `seed=42`, sau đó chia:

```text
Train: 80%
Validation: 10%
Test: 10%
```

Việc chọn mẫu và chia User không sử dụng số event, số interaction hoặc `target_future`.

### 2.3. Chống leakage

- Train được dùng toàn bộ lịch sử của User Train.
- Val/Test được sắp xếp theo thời gian.
- User có từ 2 event: lấy khoảng 70% đầu làm `observed_history`, phần còn lại làm `target_future`.
- User có 1 event: không có observed history; event được giữ ở `target_future` và thuộc nhóm `zero_history`.
- Feature User, session và basket của Val/Test chỉ được tính từ `observed_history`.
- `target_future` chỉ dùng làm ground truth đánh giá.

Thứ tự các event có cùng timestamp được cố định theo:

```text
event_time → event_type → product_id → category_id → user_session
```

Giao thức hiện tại là **user-disjoint offline evaluation**. Nó không phải temporal split toàn cục; temporal split là một thực nghiệm mở rộng nếu nhóm cần đánh giá nghiêm ngặt theo thời gian.

## 3. `products_meta.parquet`

Catalog giữ mọi Product hợp lệ của nhóm User được chọn. Các thống kê hành vi `total_*` và `train_interactions` chỉ tính từ Train.

| Cột | Kiểu | Quy tắc |
|---|---|---|
| `product_id` | `Int64` | Khóa duy nhất của Product |
| `category_id` | `Int64` | ID ngành hàng |
| `category_code` | `String` | Category phổ biến; thiếu dùng `unknown` |
| `brand` | `String` | Brand phổ biến; thiếu dùng `unknown` |
| `price` | `Float64` | Median giá hợp lệ của Product, phải > 0 |
| `total_views` | `Int64` | Số view trong Train |
| `total_carts` | `Int64` | Số cart trong Train |
| `total_purchases` | `Int64` | Số purchase trong Train |
| `train_interactions` | `Int64` | Tổng event `view/cart/purchase` trong Train |
| `train_unique_users` | `Int64` | Số User khác nhau tương tác trong Train |
| `item_status` | `String` | `Unseen Item` = 0; `Rare Item` = 1–9; `Frequent Item` = >=10 |
| `eligible_for_training` | `Boolean` | `True` khi `train_interactions >= 10` |

`eligible_for_training` chỉ xác định Product có thể đưa vào danh mục CF/ALS chính. Không dùng cờ này để xóa Product khỏi `target_future`.

## 4. `users_features.parquet`

Mỗi User có đúng một dòng. Các feature được tính trên lịch sử được phép: Train dùng full history; Val/Test dùng observed history.

| Cột | Kiểu | Quy tắc |
|---|---|---|
| `user_id` | `Int64` | Khóa duy nhất |
| `split` | `String` | `train`, `val` hoặc `test` |
| `is_active_user` | `Boolean` | `True` khi `total_events >= 5` |
| `activity_group` | `String` | Nhóm theo số event được phép sử dụng |
| `has_observed_history` | `Boolean` | Có event được phép sử dụng hay không |
| `total_events` | `Int64` | Có thể bằng 0 với zero-history |
| `recency_days` | `Float64` | Không âm; tính từ event cuối trong lịch sử được phép |
| `frequency_sessions` | `Int64` | Số session; có thể bằng 0 |
| `total_sessions` | `Int64` | Alias phục vụ pipeline downstream |
| `monetary_total` | `Float64` | Tổng giá trị các event purchase được phép |
| `view_count` | `Int64` | Số view được phép |
| `cart_count` | `Int64` | Số cart được phép |
| `purchase_count` | `Int64` | Số purchase được phép |
| `cart_abandonment_rate` | `Float64` | `(cart_count - purchase_count) / max(cart_count, 1)`, giới hạn [0, 1] |
| `avg_session_duration_mins` | `Float64` | Trung bình thời lượng session được phép |
| `unique_items_count` | `Int64` | Số Product khác nhau |
| `unique_products` | `Int64` | Alias của số Product khác nhau |
| `unique_categories` | `Int64` | Số Category khác nhau |
| `top_category` | `String` | Category phổ biến; không có thì `unknown` |

Các nhóm `activity_group`:

```text
zero_history        = 0 event
cold_start_few_shot = 1–4 event
low_activity        = 5–9 event
medium_activity     = 10–29 event
high_activity       = >=30 event
```

Không được yêu cầu `total_events >= 5` cho toàn bộ bảng; nhóm 0–4 event được giữ lại để đánh giá cold-start.

## 5. `sessions_baskets.parquet`

Session được tạo bằng cách sắp xếp event theo User và thời gian. Một session mới bắt đầu khi khoảng cách giữa hai event liên tiếp **lớn hơn 30 phút**.

| Cột | Kiểu | Quy tắc |
|---|---|---|
| `session_id` | `String` | Dạng `{user_id}_{session_index}` |
| `user_id` | `Int64` | FK sang `users_features` |
| `split` | `String` | Kế thừa split của User |
| `history_scope` | `String` | Train = `full`; Val/Test = `observed_history` |
| `session_start` | `Datetime[us, UTC]` | Event đầu trong phần được phép |
| `session_end` | `Datetime[us, UTC]` | Event cuối trong phần được phép |
| `duration_seconds` | `Float64` | Không âm |
| `items_basket` | `List[Int64]` | Product duy nhất trong session |
| `categories_basket` | `List[String]` | Category duy nhất trong session |
| `item_sequence` | `List[Int64]` | Chuỗi Product theo thứ tự thời gian |
| `has_purchase` | `Boolean` | Có purchase trong phần session được phép |

Val/Test không chứa event thuộc `target_future`, kể cả khi event đó thuộc cùng một full session với observed history.

## 6. `interactions_split.parquet`

Đây là bảng User–Item đã gộp theo `user_id`, `product_id`, `split` và `split_part`. Điểm implicit feedback:

```text
view     = 1.0
cart     = 2.5
purchase = 5.0
```

| Cột | Kiểu | Quy tắc |
|---|---|---|
| `user_id` | `Int64` | FK sang `users_features` |
| `product_id` | `Int64` | FK sang `products_meta` |
| `split` | `String` | `train`, `val` hoặc `test` |
| `split_part` | `String` | Train = `full`; Val/Test = `observed_history` hoặc `target_future` |
| `interaction_score` | `Float64` | Tổng điểm hành vi, giới hạn tối đa 10.0 cho một cặp trong một phần |
| `event_counts` | `Int32` | Số event `view/cart/purchase` đã gộp |
| `last_event_time` | `Datetime[us, UTC]` | Thời gian tương tác cuối |
| `item_status` | `String` | Trạng thái Product dựa trên Train |
| `eligible_for_training` | `Boolean` | Product có đủ Train interaction cho CF/ALS chính |

`target_future` phải được giữ nguyên, bao gồm cả Rare Item và Unseen Item. Khi đánh giá cần báo cáo:

- **Full-target Evaluation:** toàn bộ target interaction hợp lệ.
- **Warm-item Evaluation:** chỉ target Product có `eligible_for_training=True`.
- Độ bao phủ: tỷ lệ target Product nằm trong danh mục mô hình có thể đề xuất.

Không được xóa target Rare/Unseen để làm tăng Recall hoặc NDCG.

## 7. Cách kiểm tra nhanh

Từ thư mục gốc project:

```powershell
python scripts/verify_step1_3.py
```

Xem schema trong Notebook:

```python
import polars as pl

users = pl.read_parquet("../data/processed/users_features.parquet")
print(users.shape)
print(users.schema)
print(users.head())
```

Tạo lại dữ liệu TV1:

```powershell
python scripts/normalize_raw.py
python scripts/build_step1_3.py --max-users 80000 --seed 42 --overwrite
```

Các bảng hiện tại được tạo bởi `scripts/build_step1_3.py`; báo cáo và thống kê chạy gần nhất nằm trong `report/task1_Hanh/`.

EDA trực quan hỗ trợ kiểm chứng Step 1–3 nằm trong
`report/step1_3_eda/EDA_REPORT.md` và được tạo lại bằng:

```powershell
python scripts/eda_step1_3.py
```

Báo cáo session gồm số phiên, duration trung bình và các phân vị P25/P50/P75,
cùng tỷ lệ session chỉ có đúng một event cho cả `user_session` gốc và
sessionization của TV1.

