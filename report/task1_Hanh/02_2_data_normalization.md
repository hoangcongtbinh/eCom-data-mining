# 2.2. Chuẩn hóa kiểu dữ liệu

## Quy tắc đã thống nhất

- Đọc các trường raw dưới dạng text trước khi chuyển kiểu để có thể phân loại lỗi.
- `event_time` được parse thành timestamp có timezone UTC.
- `product_id`, `category_id`, `user_id` được parse thành `int64`/`BIGINT`.
- `price` được parse thành `float64`/`DOUBLE` và phải lớn hơn 0.
- `event_type` được trim, chuyển lowercase, sau đó kiểm tra theo allowlist:
  `view`, `cart`, `purchase`, `remove_from_cart`.
- `category_code` null/rỗng được thay bằng `unknown`.
- `brand` null/rỗng được thay bằng `unknown`.
- `user_session` không được thay bằng `unknown`. Hai giá trị thiếu được giữ null.
- Chưa tạo `session_id`; cột này sẽ được tạo trong bước sessionization.
- File raw không bị chỉnh sửa.

## Kết quả trên toàn bộ raw dataset

| Chỉ tiêu | Số dòng |
|---|---:|
| Tổng số dòng đầu vào | 42,448,764 |
| Dòng được giữ | 42,380,091 |
| Dòng bị loại | 68,673 |
| Tỷ lệ giữ lại | 99.8382% |
| Tỷ lệ bị loại | 0.1618% |

## Lý do loại dòng

| Lý do | Số dòng |
|---|---:|
| Thiếu/không parse được `event_time` | 0 |
| Thiếu/không parse được `user_id` | 0 |
| Thiếu/không parse được `product_id` | 0 |
| Thiếu/không parse được `category_id` | 0 |
| `event_type` không hợp lệ | 0 |
| `price` không parse được | 0 |
| `price <= 0` | 68,673 |

Như vậy, trong dataset thực tế, nguyên nhân loại duy nhất là `price <= 0`.

## Phân phối event sau chuẩn hóa

| `event_type` | Số dòng |
|---|---:|
| `view` | 40,710,876 |
| `cart` | 926,366 |
| `purchase` | 742,849 |

`remove_from_cart` vẫn không xuất hiện trong dữ liệu sau chuẩn hóa.

## Null sau chuẩn hóa

- Các cột bắt buộc: không còn null trong bảng đầu ra.
- `category_code`: không còn null; các giá trị thiếu được thay bằng `unknown`.
- `brand`: không còn null; các giá trị thiếu được thay bằng `unknown`.
- `user_session`: còn đúng 2 giá trị null theo chủ trương giữ lại dữ liệu gốc.

## Schema Parquet đầu ra

File: `data/processed/events_normalized.parquet`

| Cột | Kiểu dữ liệu |
|---|---|
| `event_time` | `TIMESTAMP WITH TIME ZONE` UTC |
| `event_type` | `VARCHAR` |
| `product_id` | `BIGINT` |
| `category_id` | `BIGINT` |
| `category_code` | `VARCHAR` |
| `brand` | `VARCHAR` |
| `price` | `DOUBLE` |
| `user_id` | `BIGINT` |
| `user_session` | `VARCHAR`, nullable |

Giá `price` sau khi giữ lại nằm trong khoảng `0.77` đến `2,574.07`.

## Tài liệu và script

- Script: `scripts/normalize_raw.py`
- Kết quả kiểm tra dạng JSON: `report/raw_normalization_summary.json`

