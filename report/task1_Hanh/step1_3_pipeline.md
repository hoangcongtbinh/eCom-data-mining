# Báo cáo hoàn thiện TV1 — Pipeline Step 1–3

## 1. Phạm vi và chính sách đã áp dụng

Pipeline được cập nhật theo đề xuất điều chỉnh:

- Step 1 chỉ loại các dòng thực sự lỗi hoặc không hợp lệ.
- User có ít event vẫn được giữ lại để đánh giá cold-start.
- Product Rare/Unseen không bị xóa khỏi catalog hoặc `target_future`.
- User được chọn mẫu và chia Train/Val/Test trước khi xác định Active User.
- `is_active_user` chỉ dùng full history của Train và observed history của Val/Test.
- `item_status` và `eligible_for_training` chỉ được tính từ Train.
- Session của Val/Test chỉ chứa observed history.
- Giao thức chính là user-disjoint offline evaluation; temporal split toàn cục được ghi nhận là thực nghiệm mở rộng.

## 2. Dữ liệu đầu vào

| Chỉ tiêu | Kết quả |
|---|---:|
| Raw rows | 42,448,764 |
| Rows hợp lệ sau chuẩn hóa | 42,380,091 |
| Rows bị loại | 68,673 |
| Lý do loại chính | `price <= 0` |
| User hợp lệ trước sampling | 3,021,435 |
| Product hợp lệ trước sampling | 166,794 |

Raw CSV không bị chỉnh sửa. File trung gian normalized được lưu dưới dạng
Parquet nén Zstandard.

## 3. Chính sách chia dữ liệu

Chọn deterministic 80.000 User bằng hash của `user_id` với `seed=42`. Việc
chọn mẫu không dùng số event, số Product hay target future.

| Split | Số User |
|---|---:|
| Train | 64,000 |
| Validation | 8,000 |
| Test | 8,000 |

Với User Val/Test:

- User có từ 2 event: observed history có ít nhất 1 event, phần còn lại là target future.
- User có 1 event: observed history rỗng, event được giữ trong target future và được đánh dấu `zero_history`.
- Thứ tự cùng timestamp được cố định bằng `event_type`, `product_id`, `category_id`, `user_session` sau `event_time`.

## 4. Phân nhóm Activity User

`is_active_user = total_events >= 5`, nhưng `total_events` được tính theo
lịch sử được phép sử dụng. Pipeline đồng thời ghi `activity_group`:

```text
zero_history          = 0 event quan sát
cold_start_few_shot   = 1–4 event
low_activity          = 5–9 event
medium_activity       = 10–29 event
high_activity         = >=30 event
```

Kết quả:

| Split | Zero | Few-shot | Low | Medium | High |
|---|---:|---:|---:|---:|---:|
| Train | 0 | 32,097 | 11,340 | 13,063 | 7,500 |
| Val | 1,863 | 3,086 | 1,125 | 1,346 | 580 |
| Test | 1,799 | 3,203 | 1,113 | 1,230 | 655 |

## 5. Phân nhóm Product

`train_interactions` chỉ tính trên Train:

```text
Unseen Item   = 0
Rare Item     = 1–9
Frequent Item = >=10
```

| Trạng thái | Số Product |
|---|---:|
| Unseen Item | 6,838 |
| Rare Item | 55,119 |
| Frequent Item | 13,917 |

Target future vẫn chứa các Product ngoài danh mục Frequent:

| Trạng thái Product trong target future | Số dòng interaction |
|---|---:|
| Unseen Item | 2,947 |
| Rare Item | 9,184 |
| Frequent Item | 37,657 |

Do đó, Step 6 có thể báo cáo cả Full-target Evaluation và Warm-item
Evaluation mà không làm cho metric tăng giả tạo bằng cách xóa đáp án khó.

## 6. File bàn giao

| File | Số dòng |
|---|---:|
| `products_meta.parquet` | 75,874 |
| `users_features.parquet` | 80,000 |
| `sessions_baskets.parquet` | 192,691 |
| `interactions_split.parquet` | 630,738 |

Các script tái lập:

- `scripts/normalize_raw.py`
- `scripts/build_step1_3.py`
- `scripts/verify_step1_3.py`

Phần EDA và trực quan hóa do Hoàng Công hỗ trợ được lưu tại
`report/step1_3_eda/EDA_REPORT.md`, gồm funnel event, phân bố theo giờ/ngày,
top category/brand và so sánh `user_session` gốc với sessionization theo ngắt
>30 phút. Bảng session có số phiên, duration trung bình/P25/P50/P75 và tỷ lệ
session chỉ có đúng một event.

Lệnh chạy:

```powershell
python scripts/build_step1_3.py --max-users 80000 --seed 42 --overwrite
python scripts/verify_step1_3.py
```

Validator đã kiểm tra thành công:

- Schema và cột bắt buộc.
- Khóa duy nhất của User/Product/Session.
- Foreign key giữa các file.
- User không giao nhau giữa Train/Val/Test.
- Train chỉ có `split_part=full`.
- Feature Val/Test không bao gồm target future.
- Session Val/Test chỉ có observed history.
- `train_interactions` khớp với tổng interaction của Train.
- Rare/Unseen Item vẫn tồn tại trong target future.

## 7. Lọc và gắn cờ Bot/Crawler

Raw CSV không bị sửa hoặc xóa. Vì dữ liệu không có User-Agent/IP, rule hiện tại
là heuristic hành vi bảo thủ:

- User có ít nhất `100` event hợp lệ trong toàn kỳ quan sát.
- User có trung bình ít nhất `50` event trên mỗi `user_session` gốc.
- User thỏa rule được gắn `is_bot=true` và
  `bot_reason=high_events_per_original_session` trong bảng normalized.
- Bốn bảng bàn giao không chứa các User bị cờ; cờ vẫn được giữ trong normalized
  để audit và tái lập.

| Chỉ tiêu | Trước lọc | Bị cờ | Sau lọc |
|---|---:|---:|---:|
| Event hợp lệ | 42,380,091 | 81,675 | 42,298,416 |
| User hợp lệ | 3,021,435 | 423 | 3,021,012 |

Tỷ lệ loại lần lượt là `0.1927%` event và `0.0140%` User. Chi tiết nằm trong
`report/task1_Hanh/bot_filter_summary.md` và
`report/task1_Hanh/raw_normalization_bot_summary.json`.

Số dòng sau khi chạy lại pipeline:

| File | Số dòng |
|---|---:|
| `products_meta.parquet` | 75,874 |
| `users_features.parquet` | 80,000 |
| `sessions_baskets.parquet` | 192,691 |
| `interactions_split.parquet` | 630,738 |

`verify_step1_3.py` đã pass với `errors=[]`, bao gồm kiểm tra không có Bot User
lọt vào `users_features`.

