# DATA CONTRACT & SCHEMA SPECIFICATION

> **Dự án:** Khai phá hành vi mua sắm eCommerce & Hệ khuyến nghị Hybrid theo cụm khách hàng  
> **Bộ dữ liệu gốc:** REES46 eCommerce Behavior (`2019-Oct.csv` - 5.67 GB)  
> **Nhóm thực hiện:** Hoàng Công (Leader), Hải Anh (TV1), Công Anh (TV2), Huy Hoàng (TV3), Minh Huy (TV4)  
> **Mục đích:** Quy chuẩn hóa 100% tên file, định dạng dữ liệu, tên cột, kiểu dữ liệu và ràng buộc logic giữa các thành viên. Bất kỳ sự thay đổi schema nào đều phải được thông báo và đồng thuận trước khi cập nhật.

---

## 1. Quy chuẩn Chung (Global Conventions)

1. **Định dạng lưu trữ:** Tất cả dữ liệu trung gian và đầu ra bắt buộc lưu định dạng **Apache Parquet (`.parquet`)**, chuẩn nén mặc định `snappy` (hoặc `zstd`). **Tuyệt đối không lưu file CSV trung gian** để tránh mất kiểu dữ liệu và tốn dung lượng.
2. **Cấu trúc thư mục dữ liệu:**
   ```text
   ecom-data-mining/
   ├── data/
   │   ├── raw/                  # File 2019-Oct.csv gốc (5.67 GB, KHÔNG push git)
   │   ├── processed/            # File sạch sau Step 1-3 (Hải Anh - TV1 bàn giao)
   │   │   ├── products_meta.parquet
   │   │   ├── users_features.parquet
   │   │   ├── sessions_baskets.parquet
   │   │   └── interactions_split.parquet
   │   ├── clustering/           # Output Step 4 (Công Anh - TV2 bàn giao)
   │   │   └── user_clusters.parquet
   │   ├── rules/                # Output Step 5 (Huy Hoàng - TV3 bàn giao)
   │   │   ├── rules_by_cluster.parquet
   │   │   └── seq_patterns_by_cluster.parquet
   │   └── recs/                 # Output Step 6 (Minh Huy - TV4 & Công Anh - TV2 bàn giao)
   │       ├── candidates_val_test.parquet
   │       ├── recs_output.parquet
   │       └── eval_metrics.parquet
   ```
3. **Quy ước kiểu dữ liệu (Data Types):**
   - Định danh (`user_id`, `product_id`, `category_id`): `int64`.
   - Thời gian (`event_time`, `session_start_time`, `session_end_time`): `timestamp[us]` (hoặc `datetime64[ns, UTC]`).
   - Cột điểm, giá trị số thực (`price`, `score`, `lift`, `recency`...): `float64` hoặc `float32`.
   - Cột phân loại (`split`, `split_part`, `cluster_name`, `event_type`): `string`.
4. **Quy tắc Chống Data Leakage & Cấm Cắt Ngang Phiên (BẮT BUỘC — Global Time Split `17/7/7`):**
   - Mẫu nghiên cứu gồm `80,000` non-bot User được chọn xác định theo hash `user_id` (`seed = 42`). Toàn bộ phiên (`> 30` phút) được tái định nghĩa trên dòng thời gian đầy đủ của mỗi user **trước** khi cắt mốc.
   - Hai mốc thời gian toàn cục: `T_TRAIN_END = 2019-10-18 00:00:00 UTC` và `T_VAL_END = 2019-10-25 00:00:00 UTC`. Các phiên vắt qua ranh giới (`session_start < T <= session_end`, `6 / 206,007` phiên ≈ `0.003%`) được loại bỏ khỏi split tương ứng để đảm bảo đồng thời **0% cắt ngang phiên** và **ranh giới thời gian tuyệt đối `max(observed_history) < T <= min(target_future)`**:
     - Tập `train`: các phiên hoàn chỉnh kết thúc `< 2019-10-18` (`01–17/10`, `split_part = 'full'`).
     - Tập `val`: mọi user có phiên hoàn chỉnh trong `[18/10, 25/10)` (`target_future`, tròn 7 ngày), với `observed_history` là các phiên kết thúc `< 18/10` (17 ngày).
     - Tập `test`: mọi user có phiên hoàn chỉnh từ `25/10` trở đi (`target_future`, tròn 7 ngày), với `observed_history` là các phiên kết thúc `< 25/10` (24 ngày).
   - Cùng 1 `user_id` được phép xuất hiện ở cả `train`, `val`, `test`, do đó khóa chính của `users_features.parquet` và `user_clusters.parquet` là **`(user_id, split)`**.
   - **Tất cả các mô hình (Clustering, Rule Mining, RecSys Inference, Feature Reranker)** khi chạy trên Val/Test chỉ được phép nhìn thấy `split_part = 'observed_history'`. Phần `target_future` chỉ dùng để chấm điểm (Evaluation).

5. **Bot/Crawler audit:** Raw CSV không bị sửa hoặc xóa. Vì dữ liệu không có
   User-Agent/IP, pipeline dùng heuristic hành vi bảo thủ: User có ít nhất
   `100` event hợp lệ và trung bình ít nhất `50` event trên mỗi
   `user_session` gốc được gắn `is_bot=true` với
   `bot_reason='high_events_per_original_session'`. Các User bị cờ bị loại
   khỏi bốn bảng bàn giao Step 1–3, nhưng vẫn được giữ trong bảng normalized
   để audit.

6. **Bảo toàn dữ liệu đánh giá:** User có ít event vẫn được giữ để đánh giá
   cold-start. Rare Item và Unseen Item không bị xóa khỏi `target_future`.

---

## 2. Chi tiết Schema từng File Parquet

```mermaid
flowchart TD
    subgraph S1_3["Step 1-3: Core Data Pipeline (Hải Anh - TV1)"]
        P1["products_meta.parquet"]
        P2["users_features.parquet"]
        P3["sessions_baskets.parquet"]
        P4["interactions_split.parquet"]
    end

    subgraph S4["Step 4: Clustering (Công Anh - TV2)"]
        C1["user_clusters.parquet"]
    end

    subgraph S5["Step 5: Rules (Huy Hoàng - TV3)"]
        R1["rules_by_cluster.parquet"]
        R2["seq_patterns_by_cluster.parquet"]
    end

    subgraph S6["Step 6: RecSys & Reranking (Minh Huy - TV4 & Công Anh - TV2)"]
        M1["candidates_val_test.parquet"]
        M2["recs_output.parquet"]
        M3["eval_metrics.parquet"]
    end

    P2 --> C1
    P3 & C1 --> R1 & R2
    P4 & C1 & R1 --> M1
    M1 & P1 & P2 & R2 --> M2
    M2 --> M3
```

---

### GIAI ĐOẠN 1: Step 1–3 Deliverables (Người phụ trách: Hải Anh - TV1)

#### 2.0. `data/processed/events_normalized.parquet`

Bảng trung gian sau khi parse và kiểm tra dữ liệu raw. Bảng này không phải
deliverable chính cho các mô hình, nhưng được giữ lại để audit và tái lập rule
Bot/Crawler. Raw CSV không bị thay đổi.

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `event_time` | `timestamp[us, UTC]` | Không null | Thời điểm event |
| `event_type` | `string` | `view`, `cart`, `purchase`, `remove_from_cart` | Loại hành vi |
| `product_id` | `int64` | Không null | Mã sản phẩm |
| `category_id` | `int64` | Không null | Mã danh mục |
| `category_code` | `string` | Không null sau chuẩn hóa; thiếu dùng `unknown` | Danh mục sản phẩm |
| `brand` | `string` | Không null sau chuẩn hóa; thiếu dùng `unknown` | Thương hiệu |
| `price` | `float64` | `> 0` | Giá sản phẩm |
| `user_id` | `int64` | Không null | Mã User |
| `user_session` | `string` | Có thể null | Session gốc của REES46 |
| `is_bot` | `boolean` | `true` hoặc `false` | Cờ User bị rule Bot/Crawler gắn cờ |
| `bot_reason` | `string` | Có thể null | Hiện dùng `high_events_per_original_session` |

Rule hiện tại gắn cờ User nếu có ít nhất `100` event hợp lệ và trung bình ít
nhất `50` event trên mỗi `user_session` gốc. `build_step1_3.py` loại các User
có `is_bot=true` trước khi tạo bốn bảng bàn giao.

#### 2.1. `data/processed/products_meta.parquet`
Bảng thông tin thuộc tính sản phẩm và thống kê tổng hợp trên tập Train (`< 2019-10-18`). Thuộc tính tĩnh (`category_id`, `category_code`, `brand`, `price`) ưu tiên tính từ Train, chỉ fallback sang phần sau cho các `Unseen Item` nhằm phục vụ đánh giá & hiển thị mà không gây rò rỉ giá tương lai.
* **Số dòng thực tế (`17/7/7`):** `74,675` items (`10,131` Frequent, `44,939` Rare, `19,605` Unseen).
* **Được dùng bởi:** Step 5 (Huy Hoàng), Step 6 (Công Anh, Minh Huy), Step 7 Streamlit (Hoàng Công).
* **Lưu ý Catalog Tầng 1 (Phương án 3):** `cf_als_retrieval.py` mặc định đưa **100% sản phẩm đã xuất hiện trong Train (`train_interactions >= 1`: `55,070` items)** vào ma trận CF/ALS (kết hợp **Shrinkage Cosine** $\lambda=15$ ở Item-CF để triệt tiêu tương đồng ảo trên nhóm Rare, chỉ loại `Unseen Item` chưa tồn tại trước `18/10`). Cột `eligible_for_training` (`train_interactions >= 10`) vẫn được giữ nguyên làm cờ phân tầng `Frequent Item` phục vụ đánh giá song song **Full-target** vs **Warm-item**.

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `product_id` | `int64` | `PK`, không null (vd: `1004856`) | Mã định danh duy nhất của sản phẩm |
| `category_id` | `int64` | Không null | Mã ID danh mục sản phẩm |
| `category_code` | `string` | Nullable (vd: `'electronics.smartphone'`) | Tên ngành hàng phân cấp (nếu thiếu điền `'unknown'`) |
| `brand` | `string` | Nullable (vd: `'apple'`, `'samsung'`) | Thương hiệu (nếu thiếu điền `'unknown'`) |
| `price` | `float64` | $> 0$ (vd: `999.50`) | Giá tiền sản phẩm (USD). Nếu biến động, lấy trung vị (median) |
| `total_views` | `int64` | $\ge 0$ | Tổng lượt xem trong tập Train |
| `total_carts` | `int64` | $\ge 0$ | Tổng lượt thêm giỏ trong tập Train |
| `total_purchases` | `int64` | $\ge 0$ | Tổng lượt mua thành công trong tập Train |
| `train_interactions` | `int64` | $\ge 0$ | Tổng event `view/cart/purchase` của Product trong Train |
| `train_unique_users` | `int64` | $\ge 0$ | Số User khác nhau tương tác với Product trong Train |
| `item_status` | `string` | `Unseen Item`, `Rare Item`, `Frequent Item` | Phân nhóm theo `train_interactions`: 0, 1–9, hoặc ≥10 |
| `eligible_for_training` | `boolean` | `train_interactions >= 10` | Product đủ điều kiện cho catalog huấn luyện CF/ALS chính |

---

#### 2.2. `data/processed/users_features.parquet`
Bảng vector đặc trưng cấp độ `(user_id, split)` phục vụ gom cụm RFM (Step 4) và làm feature cho Reranker (Step 6).
* **Số dòng thực tế (`17/7/7`):** `108,695` dòng (`51,864` train + `29,762` val + `27,069` test; `79,999` user duy nhất).
* **Được dùng bởi:** Step 4 (Công Anh), Step 6 LightGBM (Công Anh), Step 7 Streamlit (Hoàng Công).
* **LƯU Ý CHỐNG DATA LEAKAGE:** 
  * Khóa chính là **`(user_id, split)`**.
  * Với `split == 'train'`: Các chỉ số tính trên các phiên kết thúc `< 2019-10-18` (mốc `recency_days` là `2019-10-18 00:00 UTC`).
  * Với `split == 'val'`: Chỉ tính trên `observed_history` (`< 2019-10-18`, mốc `recency_days` là `2019-10-18 00:00 UTC`).
  * Với `split == 'test'`: Chỉ tính trên `observed_history` (`< 2019-10-25`, mốc `recency_days` là `2019-10-25 00:00 UTC`). Tuyệt đối không để lộ `target_future` vào đây.

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `user_id` | `int64` | `PK` cùng `split`, không null | Mã định danh khách hàng |
| `split` | `string` | `'train'`, `'val'`, `'test'` | Cửa sổ thời gian toàn cục (`17 / 7 / 7` ngày) |
| `is_active_user` | `boolean` | `total_events >= 5` | Cờ Active User tính trên lịch sử được phép sử dụng |
| `activity_group` | `string` | `zero_history`, `cold_start_few_shot`, `low_activity`, `medium_activity`, `high_activity` | Nhóm mức độ hoạt động |
| `has_observed_history` | `boolean` | `total_events > 0` | User có lịch sử được phép sử dụng hay không |
| `recency_days` | `float64` | $\ge 0$ (vd: `3.5`) | Số ngày kể từ sự kiện cuối cùng đến ngày cuối kỳ quan sát |
| `frequency_sessions` | `int64` | $\ge 0$ (vd: `6`) | Tổng số session trong lịch sử được phép |
| `total_sessions` | `int64` | $\ge 0$ | Alias số session phục vụ pipeline downstream |
| `monetary_total` | `float64` | $\ge 0$ (vd: `1250.00`) | Tổng giá trị đơn hàng đã mua (USD) |
| `total_events` | `int64` | $\ge 0$ | Tổng số event trong lịch sử được phép (`view` + `cart` + `purchase`) |
| `view_count` | `int64` | $\ge 0$ | Tổng số lượt view |
| `cart_count` | `int64` | $\ge 0$ | Tổng số lượt add to cart |
| `purchase_count` | `int64` | $\ge 0$ | Tổng số lượt purchase |
| `cart_abandonment_rate`| `float64` | $0.0 \rightarrow 1.0$ | Tỉ lệ bỏ giỏ: `clip((cart_count - purchase_count) / max(cart_count, 1), 0, 1)`; chặn về 0 khi purchase_count lớn hơn cart_count |
| `avg_session_duration_mins` | `float64` | $\ge 0$ | Thời lượng trung bình mỗi phiên (phút) |
| `unique_items_count`| `int64` | $\ge 0$ | Số lượng sản phẩm phân biệt mà User đã tương tác |
| `unique_products` | `int64` | $\ge 0$ | Alias của `unique_items_count` |
| `unique_categories` | `int64` | $\ge 0$ | Số Category phân biệt mà User đã tương tác |
| `top_category` | `string` | Vd: `'electronics.smartphone'` | Ngành hàng user tương tác nhiều nhất |

---

#### 2.3. `data/processed/sessions_baskets.parquet`
Bảng giỏ hàng và chuỗi hành vi theo từng phiên. Session mới được tạo khi
khoảng cách giữa hai event liên tiếp của cùng User **lớn hơn 30 phút**; không
có nghĩa mọi session đều dài hơn 30 phút.
* **Số dòng dự kiến:** ~200,000 – 600,000 phiên.
* **Được dùng bởi:** Step 5 (Huy Hoàng) để chạy FP-Growth và Sequential Pattern.

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `session_id` | `string` | `PK`, format: `{split}_{user_id}_{global_sess_idx}` | Mã định danh phiên toàn cục (không vắt qua mốc cắt) |
| `user_id` | `int64` | `FK` trỏ vào `users_features` | Mã định danh khách hàng |
| `split` | `string` | `'train'`, `'val'`, `'test'` | Kế thừa từ `users_features.split` |
| `history_scope` | `string` | Train = `full`; Val/Test = `observed_history` | Phạm vi lịch sử được phép dùng để tạo session |
| `session_start` | `timestamp` | UTC | Thời điểm bắt đầu phiên |
| `session_end` | `timestamp` | UTC | Thời điểm kết thúc phiên |
| `duration_seconds` | `float64` | $\ge 0$ | Thời lượng phiên tính bằng giây |
| `items_basket` | `list<int64>` | `[1004856, 1002544, ...]` | Danh sách `product_id` phân biệt xuất hiện trong phiên (dùng cho FP-Growth) |
| `categories_basket`| `list<string>`| `['electronics.smartphone', ...]` | Danh sách ngành hàng phân biệt trong phiên |
| `item_sequence` | `list<int64>` | `[1004856, 1004856, 1002544]` | Chuỗi `product_id` có thứ tự thời gian (dùng cho PrefixSpan / Transition) |
| `has_purchase` | `bool` | `True` / `False` | Phiên có phát sinh đơn hàng hay không |

---

#### 2.4. `data/processed/interactions_split.parquet`
Bảng ma trận tương tác User-Item tính điểm Implicit Feedback.
* **Số dòng dự kiến:** ~1,000,000 – 3,000,000 bản ghi.
* **Được dùng bởi:** Step 6 (Minh Huy) huấn luyện CF/ALS, Step 7 Streamlit (Hoàng Công).

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `user_id` | `int64` | `FK` trỏ vào `users_features` | Mã định danh khách hàng |
| `product_id` | `int64` | `FK` trỏ vào `products_meta` | Mã định danh sản phẩm |
| `split` | `string` | `'train'`, `'val'`, `'test'` | Kế thừa từ User |
| `split_part` | `string` | `'full'`, `'observed_history'`, `'target_future'` | • `train`: `'full'` (`01–17/10`)<br>• `val`: `'observed_history'` (`01–17/10`) / `'target_future'` (`18–24/10`)<br>• `test`: `'observed_history'` (`01–24/10`) / `'target_future'` (`25–31/10`) |
| `interaction_score` | `float64` | $> 0$ (vd: `1.0`, `3.5`, `5.0`) | Điểm tổng hợp hành vi:<br>`view`=1.0, `cart`=2.5, `purchase`=5.0 (nếu tương tác nhiều lần: cộng dồn và log-normalize hoặc chặn trần = 10.0) |
| `event_counts` | `int32` | $\ge 1$ | Tổng số lần chạm giữa User và Item này trong kỳ quan sát |
| `last_event_time` | `timestamp` | UTC | Thời điểm tương tác gần nhất giữa User và Item này |
| `item_status` | `string` | `Unseen Item`, `Rare Item`, `Frequent Item` | Trạng thái Product xác định chỉ từ thống kê Train |
| `eligible_for_training` | `boolean` | `train_interactions >= 10` | Product có đủ Train interaction cho CF/ALS chính |

`target_future` phải được giữ nguyên, bao gồm cả Rare Item và Unseen Item.
Không được dùng các cột target future để tạo feature hoặc để loại đáp án đánh
giá. Có thể báo cáo riêng Full-target Evaluation và Warm-item Evaluation.

---

### GIAI ĐOẠN 2: Step 4 Deliverables (Người phụ trách: Công Anh - TV2)

#### 2.5. `data/clustering/user_clusters.parquet`
Bảng kết quả phân cụm và gán nhãn cho toàn bộ User.
* **Được dùng bởi:** Step 5 (Huy Hoàng), Step 6 (Minh Huy, Công Anh), Step 7 Streamlit (Hoàng Công).

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `user_id` | `int64` | `PK` cùng `split`, `FK` trỏ vào `users_features` | Mã định danh khách hàng |
| `split` | `string` | `'train'`, `'val'`, `'test'` | Nhóm phân chia (`PK` cùng `user_id`) |
| `cluster_id` | `int32` | `-1` (`Zero_History_Cold_Start`) hoặc $0, 1, \dots, K-1$ ($K=4$) | Mã số cụm (Cluster ID) |
| `cluster_name` | `string` | Vd: `'VIP_Tech_Buyers'`, `'Sale_Hunters'` | Tên chân dung cụm có ý nghĩa kinh doanh |
| `distance_to_center`| `float64` | $\ge 0$ | Khoảng cách Euclidean từ vector của user đến tâm cụm chuẩn hóa |

---

### GIAI ĐOẠN 3: Step 5 Deliverables (Người phụ trách: Huy Hoàng - TV3)

#### 2.6. `data/rules/rules_by_cluster.parquet`
Bảng luật kết hợp khai phá bởi FP-Growth trên từng cụm khách hàng.
* **Được dùng bởi:** Step 6 (Minh Huy, Công Anh), Step 7 Streamlit (Hoàng Công).

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `rule_id` | `string` | `PK`, format: `R_{cluster_id}_{idx}` | Mã định danh luật |
| `cluster_id` | `int32` | $0, 1, \dots, K-1$ | Thuộc cụm khách hàng nào |
| `antecedents` | `string` | Vd: `'electronics.smartphone'` hoặc `'1004856'` | Điều kiện (vế trái của luật). Chuẩn hóa chuỗi ID/Category ngăn cách bằng dấu phẩy |
| `consequents` | `string` | Vd: `'electronics.audio.headphone'` | Kết quả gợi ý (vế phải của luật) |
| `support` | `float64` | $0.0 \rightarrow 1.0$ | Độ hỗ trợ của luật trong cụm |
| `confidence` | `float64` | $0.0 \rightarrow 1.0$ | Độ tin cậy của luật |
| `lift` | `float64` | Thường $> 1.0$ (vd: `2.45`) | Độ nâng của luật |
| `rule_level` | `string` | `'category'` hoặc `'item'` | Luật ở mức ngành hàng hay sản phẩm cụ thể |

#### 2.7. `data/rules/seq_patterns_by_cluster.parquet`
Bảng chuỗi hành vi tuần tự (PrefixSpan) và ma trận xác suất chuyển tiếp giữa 2 món (`A → B`).

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `cluster_id` | `int32` | $0, 1, \dots, K-1$ | Thuộc cụm khách hàng nào |
| `source_item` | `int64` | `FK` trỏ vào `products_meta` | Sản phẩm đã tương tác trước đó |
| `target_item` | `int64` | `FK` trỏ vào `products_meta` | Sản phẩm dự đoán tương tác tiếp theo |
| `transition_prob` | `float64` | $0.0 \rightarrow 1.0$ | Xác suất chuyển tiếp $P(\text{target} \mid \text{source})$ trong cụm |
| `count` | `int64` | $\ge 5$ | Số lần chuỗi xuất hiện trong tập Train của cụm |

#### 2.8. Module Interface `src/rule_scorer.py`
Huy Hoàng (TV3) bắt buộc cung cấp class hoặc hàm có signature chuẩn sau để Minh Huy (TV4) và Công Anh (TV2) import trực tiếp:
```python
def score_candidates_by_rules(
    observed_items: list[int], 
    candidate_items: list[int], 
    cluster_id: int
) -> dict[int, float]:
    """
    Trả về dict {product_id: rule_boost_score} dựa trên Lift và Transition Probability 
    của cluster_id tương ứng.
    """
```

---

### GIAI ĐOẠN 4: Step 6 Deliverables (Người phụ trách: Minh Huy - TV4 & Công Anh - TV2)

#### 2.9. `data/recs/candidates_val_test.parquet`
Top-50 ứng viên được truy xuất từ Tầng 1 (Item-CF + ALS Fold-in + Rule Boost) cho mỗi user tập Val/Test.
* **Người tạo:** Minh Huy (TV4) $\rightarrow$ **Người nhận:** Công Anh (TV2) (làm đầu vào cho LightGBM Reranker).

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `user_id` | `int64` | `FK` trỏ vào `users_features` | Khách hàng tập Val / Test |
| `product_id` | `int64` | `FK` trỏ vào `products_meta` | Sản phẩm ứng viên (Top-50) |
| `split` | `string` | `'val'` hoặc `'test'` | Tập đánh giá |
| `retrieval_rank` | `int32` | $1 \rightarrow 50$ | Thứ hạng ứng viên sinh ra từ Tầng 1 |
| `item_cf_score` | `float64` | Điểm dự đoán từ Item-based CF |
| `als_score` | `float64` | Điểm dự đoán từ ALS Fold-in |
| `rule_boost_score` | `float64` | Điểm bổ sung từ luật kết hợp / sequential của cụm |
| `hybrid_score` | `float64` | Điểm tổng hợp Tầng 1: $\alpha \cdot \text{ALS} + \beta \cdot \text{CF} + \gamma \cdot \text{Rule}$ |

---

#### 2.10. `data/recs/recs_output.parquet`
Kết quả gợi ý Top-20 chính thức của từng mô hình cho mỗi Test User (Phục vụ Streamlit & Đánh giá).
* **Người tạo:** Công Anh (TV2 cho LightGBM) và Minh Huy (TV4 cho Popularity, Item-CF, ALS, Hybrid) $\rightarrow$ Ghép thành 1 file duy nhất.
* **Được dùng bởi:** Step 6 Evaluation (Hoàng Công - Leader), Step 7 Streamlit App (Hoàng Công - Leader).

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `user_id` | `int64` | Khách hàng trong tập `test` |
| `model_name` | `string` | `'popularity'`, `'item_cf'`, `'als'`, `'hybrid'`, `'lightgbm'` | Tên mô hình sinh ra gợi ý |
| `rank` | `int32` | $1 \rightarrow 20$ | Thứ hạng gợi ý từ cao xuống thấp |
| `product_id` | `int64` | Sản phẩm được gợi ý |
| `final_score` | `float64` | Điểm số dự đoán cuối cùng của mô hình đó |
| `is_hit` | `bool` | `True` / `False` | Sản phẩm này có nằm trong `target_future` (`25–31/10`) của Test User hay không |
| `explanation` | `string` | Vd: `'Top bán chạy'`, `'Tương đồng iPhone 11'`, `'Luật cụm VIP Tech (Lift=3.2)'` | Giải thích lý do gợi ý (hiển thị trên UI Streamlit) |

---

#### 2.11. `data/recs/eval_metrics.parquet`
Bảng tổng hợp điểm số Benchmark của tất cả các mô hình.
* **Người tạo:** Hoàng Công - Leader (thực thi qua `src/evaluate.py`).

| Tên cột | Kiểu dữ liệu | Ràng buộc / Giá trị mẫu | Mô tả |
| :--- | :--- | :--- | :--- |
| `model_name` | `string` | `'popularity'`, `'item_cf'`, `'als'`, `'hybrid'`, `'lightgbm'` | Tên mô hình |
| `metric` | `string` | `'Precision@5'`, `'Precision@10'`, `'Recall@10'`, `'NDCG@10'`, `'HitRate@10'` | Tên thước đo đánh giá |
| `user_group` | `string` | `'all'`, `'warm_users'` (`obs > 0`), `'zero_history'` (`obs == 0`), `'cold_start'` ($\le 3$ clicks), `'active_users'` ($> 3$ clicks) | Phân nhóm khách hàng để đo độ chịu tải |
| `score` | `float64` | Điểm số trung bình trên toàn tập Test |

---

## 3. Mã Kiểm Tra Tính Hợp Lệ Của Schema (Schema Validation Script)

Mỗi thành viên trước khi nộp file `.parquet` hoặc commit PR phải chạy validator
canonical trong repository. Validator kiểm tra đủ các cột và kiểu dữ liệu của
contract hiện tại; các cột phụ được phép để tương thích về sau.

```powershell
# Kiểm tra bốn bảng Step 1–3
python scripts/verify_schema.py --stage processed

# Kiểm tra thêm các bảng Step 4–6 nếu đã được bàn giao
python scripts/verify_schema.py --stage all
```

Ngoài schema, cần chạy `scripts/verify_step1_3.py` để kiểm tra khóa duy nhất,
foreign key, split, leakage, item status và việc Bot User không lọt vào output:

```powershell
python scripts/verify_step1_3.py
```

---

## 4. Cam kết Nghiệm thu (SLA & Delivery)

1. **Hải Anh (TV1) bàn giao (Cuối Tuần 11):** Đủ 4 file trong `data/processed/`. Nếu sai tên cột hoặc có `NaN` ở các cột bắt buộc, Hải Anh có 24h để sửa lại.
2. **Công Anh (TV2) bàn giao (Cuối Tuần 12):** File `data/clustering/user_clusters.parquet` đủ 100% user của cả 3 tập `train`, `val`, `test`.
3. **Huy Hoàng (TV3) bàn giao (Cuối Tuần 13):** Bảng luật `rules_by_cluster.parquet` và script `src/rule_scorer.py` chạy độc lập không lỗi.
4. **Minh Huy (TV4) bàn giao (Cuối Tuần 13):** File `data/recs/candidates_val_test.parquet` để Công Anh (TV2) train LightGBM Reranker.
5. **Đóng băng kết quả (Cuối Tuần 14):** `recs_output.parquet` và `eval_metrics.parquet` hoàn tất để Hoàng Công (Leader) cắm vào Streamlit và viết báo cáo.
