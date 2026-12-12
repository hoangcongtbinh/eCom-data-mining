# Thống kê lọc Bot/Crawler

Dữ liệu raw không bị sửa hoặc xóa. Rule hiện tại là heuristic bảo thủ vì dataset không có User-Agent/IP:

- `valid_event_count >= 100` mỗi User.
- `events_per_original_session >= 50`.
- Lý do: `high_events_per_original_session`.
- Các dòng bị cờ vẫn được giữ trong `events_normalized.parquet` để audit; Step 1–3 loại chúng khỏi dữ liệu mô hình.

## Trước và sau lọc

| Chỉ tiêu | Trước lọc | Bị cờ | Sau lọc | Tỷ lệ loại |
|---|---:|---:|---:|---:|
| Event hợp lệ | 42,380,091 | 81,675 | 42,298,416 | 0.1927% |
| User hợp lệ | 3,021,435 | 423 | 3,021,012 | 0.0140% |

## Quy tắc sử dụng

`is_bot` và `bot_reason` là cột audit của bảng normalized. Không dùng chúng làm feature mô hình ở Step 3–6.
