# 2.1. Kiểm tra cấu trúc dữ liệu

## Nguồn và phương pháp

- Nguồn: `data/raw/2019-Oct.csv`
- Kích thước file: `5,668,612,855` bytes, xấp xỉ `5.67 GB` theo hệ thập phân.
- Phương pháp: DuckDB đọc CSV theo kiểu streaming và tính aggregate trên toàn bộ file. Không sửa file raw và không tạo CSV trung gian.
- Script tái lập: `scripts/inspect_raw_structure.py`

## Tóm tắt

| Chỉ tiêu | Kết quả |
|---|---:|
| Số dòng | 42,448,764 |
| Số user khác nhau | 3,022,290 |
| Số product khác nhau | 166,794 |
| Thời điểm nhỏ nhất | 2019-10-01 00:00:00 |
| Thời điểm lớn nhất | 2019-10-31 23:59:59 |
| Event type quan sát được | 3 |
| Event type ngoài danh sách hợp lệ | 0 |
| Event type hợp lệ nhưng không xuất hiện | `remove_from_cart` |

## Tên cột và kiểu dữ liệu đã đọc

| Cột | Kiểu dữ liệu đọc | Null |
|---|---|---:|
| `event_time` | TIMESTAMP | 0 |
| `event_type` | VARCHAR | 0 |
| `product_id` | BIGINT | 0 |
| `category_id` | BIGINT | 0 |
| `category_code` | VARCHAR | 13,515,609 (31.8398%) |
| `brand` | VARCHAR | 6,113,008 (14.4009%) |
| `price` | DOUBLE | 0 |
| `user_id` | BIGINT | 0 |
| `user_session` | VARCHAR | 2 (0.0000047%) |

## Phân phối event

| `event_type` | Số dòng | Tỷ lệ |
|---|---:|---:|
| `view` | 40,779,399 | 96.0673% |
| `cart` | 926,516 | 2.1827% |
| `purchase` | 742,849 | 1.7500% |
| `remove_from_cart` | 0 | 0.0000% |

Tổng tỷ lệ là 100%. Không có event type lạ. Tuy nhiên, `remove_from_cart` nằm trong danh sách dự kiến nhưng không có bản ghi nào trong raw, vì vậy các bước lọc và phân tích sau không được giả định rằng event này có dữ liệu.

## Nhận định trước khi lọc

1. `category_code` và `brand` có tỷ lệ thiếu đáng kể. Khi tạo bảng processed, cần thống nhất việc giữ null hay chuẩn hóa thành nhãn như `unknown`; không nên loại toàn bộ dòng chỉ vì thiếu hai thuộc tính này.
2. Có đúng 2 dòng thiếu `user_session`. Cần xử lý riêng trước sessionization, vì session là khóa dùng để gom hành vi theo phiên.
3. `user_id`, `product_id`, `category_id`, `event_time`, `event_type` và `price` không thiếu theo phép quét toàn file.
4. Phân phối event rất lệch về `view` (96.0673%), nên các thống kê hành vi cần báo cáo riêng theo event type và tránh diễn giải tổng số dòng như số giao dịch.
5. Chưa áp dụng bất kỳ rule lọc bot/crawler, active-user hay K-core nào trong bước này. Các số liệu trên là baseline của raw dataset.

