# EDA trực quan hỗ trợ TV1 — Step 1–3

## Phạm vi

Phân tích được chạy trên nhóm User đã chọn trong pipeline TV1. So sánh session được thực hiện trên Train để hai phương án cùng nhìn thấy toàn bộ lịch sử và không đưa target future vào phân tích.

- Số User được phân tích: **108,695**
- Số Train User: **51,864**

## Phân bố event và funnel

| Event | Số dòng | User khác nhau |
|---|---:|---:|
| `view` | 1,078,060 | 79,997 |
| `cart` | 24,580 | 8,951 |
| `purchase` | 19,539 | 9,269 |

![Event funnel](../figures/01_event_funnel.png)

| Chỉ số chuyển đổi theo User | Tỷ lệ |
|---|---:|
| Cart / View | 11.19% |
| Purchase / Cart | 103.55% |
| Purchase / View | 11.59% |

Các tỷ lệ trên là tỷ lệ bao phủ User theo từng event type, không phải xác suất chuyển tiếp tuần tự. Vì một User có thể purchase mà không có event cart trong tập quan sát, Purchase/Cart có thể lớn hơn 100%.

## Thời gian và ngành hàng

![Events by hour](../figures/02_events_by_hour.png)

![Events by weekday](../figures/03_events_by_weekday.png)

![Top categories](../figures/04_top_categories.png)

![Top brands](../figures/05_top_brands.png)

## So sánh session gốc và session mới

| Chỉ tiêu | Original `user_session` | TV1 >30 phút |
|---|---:|---:|
| Số session | 132,645 | 112,303 |
| Tỷ lệ session có purchase | 0.0703 | 0.0767 |
| Session chỉ có 1 event | 45,037 | 33,214 |
| Tỷ lệ session chỉ có 1 event | 0.3395 | 0.2958 |
| Event/session trung bình | 4.65 | 5.49 |
| Duration trung bình (giây) | 847.51 | 354.37 |
| Duration P25 (giây) | 0.00 | 0.00 |
| Duration median (P50, giây) | 68.00 | 102.00 |
| Duration P75 (giây) | 277.00 | 395.00 |

![Session count comparison](../figures/06_session_count_comparison.png)

![Session duration comparison](../figures/07_session_duration_comparison.png)

## Kết luận sử dụng cho báo cáo

1. Event distribution được dùng để mô tả funnel và mức độ lệch về `view`.
2. Biểu đồ giờ/ngày giúp xác định thời điểm hoạt động cao của User.
3. Top category/brand mô tả bối cảnh kinh doanh của dữ liệu.
4. So sánh session được giới hạn ở Train; session mới của TV1 là đầu vào chính cho basket và sequence mining.
5. JSON đi kèm là nguồn số liệu tái lập cho slide và báo cáo.
