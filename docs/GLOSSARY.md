# Bảng Giải thích Thuật ngữ & Chỉ số (`eCom-data-mining`)

> **Tài liệu tra cứu nhanh** đi kèm [PROJECT_SUMMARY.md](./PROJECT_SUMMARY.md), giải thích ngắn gọn và trực quan toàn bộ thuật ngữ về **Dữ liệu**, **Thuật toán (Step 3 → Step 7 + Mở rộng 1 & 2)** và **Chỉ số Đánh giá** dùng trong dự án.

---

## 1. Thuật ngữ về Dữ liệu & Chia tập (`Step 1–3`)

| Thuật ngữ | Giải thích ngắn gọn & Vai trò trong dự án |
| :--- | :--- |
| **Global Time Split (`17/7/7` ngày)** | Chia tập theo **mốc thời gian chung cho toàn sàn**: `Train` (`01–17/10`), `Val` (dự đoán `18–24/10`), `Test` (dự đoán `25–31/10`). Đảm bảo mô hình chỉ học từ quá khứ để đoán đúng 7 ngày tương lai (giữ đủ chu kỳ ngày thường – cuối tuần). |
| **Zero Mid-session Cut (0% cắt ngang phiên)** | Tái định nghĩa toàn bộ phiên mua sắm (`> 30` phút không tương tác) **trước khi** cắt mốc thời gian và loại bỏ `6 / 206,007` phiên vắt qua ranh giới `00:00 UTC` ngày `18/10` và `25/10` → tránh biến bài toán dự đoán tuần tới thành đoán click kế tiếp trong cùng một buổi. |
| **`observed_history` vs `target_future`** | • `observed_history`: Lịch sử tương tác **trước mốc cắt** làm đầu vào (input) cho mô hình.<br>• `target_future`: Toàn bộ sản phẩm user thực sự tương tác **trong 7 ngày sau mốc cắt** làm đáp án chấm điểm (ground truth). |
| **Warm Users vs `zero_history`** | • **Warm Users:** Khách đã có ít nhất 1 tương tác trước mốc cắt (`14,792` users ở Test) → cá nhân hóa được bằng CF/ALS/LightGBM.<br>• **`zero_history`:** Khách hoàn toàn mới, lần đầu xuất hiện trong tuần dự đoán (`12,277` users = `45.4%` Test) → dùng Popularity fallback. |
| **Frequent / Rare / Unseen Item** | Phân loại sản phẩm theo số tương tác ở Train (`01–17/10`):<br>• `Frequent` (`>= 10` tương tác, `10,131` món): Sản phẩm phổ biến.<br>• `Rare` (`1–9` tương tác, `44,939` món): Sản phẩm đuôi dài (ít dữ liệu).<br>• `Unseen` (`0` tương tác, `19,605` món): Chưa từng xuất hiện trước `18/10` → loại khỏi tập ứng viên để tránh gợi ý đồ chưa ra mắt. |
| **Data Leakage (Rò rỉ dữ liệu)** | Tình trạng thông tin của tương lai (`target_future`) vô tình lọt vào đặc trưng hoặc tập huấn luyện, làm điểm số cao ảo. Dự án khóa cứng 4 bất biến chống leakage bằng bộ kiểm định QA tự động. |
| **Implicit Interaction Score** | Sàn không có điểm đánh giá 1–5 sao (*explicit*), nên quy đổi hành vi thành điểm quan tâm ngầm định: `view = 1.0`, `cart = 2.5`, `purchase = 5.0` rồi cộng dồn theo cặp `(user, item)`. |
| **`clip(0, 10.0)` (Chặn trần điểm)** | Giới hạn điểm tương tác tối đa ở `10.0` để tránh một user bấm F5 xem 1 món hàng chục lần làm lệch ma trận CF/ALS. |

---

## 2. Thuật ngữ Phân cụm Khách hàng (`Step 4 — clustering.py`)

| Thuật ngữ | Giải thích ngắn gọn & Vai trò trong dự án |
| :--- | :--- |
| **RFM + `cart_abandonment_rate`** | Bộ đặc trưng hành vi khách hàng: **R**ecency (số ngày từ lần ghé gần nhất đến mốc cắt), **F**requency (số lần xem/giỏ/mua/số phiên), **M**onetary (tổng chi tiêu, giá trung bình). `cart_abandonment_rate` là **tỷ lệ bỏ giỏ hàng** (thêm giỏ nhưng không mua), giúp tách rõ cụm *Cart_Hesitant*. |
| **`log1p` & `StandardScaler`** | • `log1p(x) = ln(1 + x)`: Nén dữ liệu lệch phải (đa số khách xem ít, số ít VIP xem rất nhiều).<br>• `StandardScaler`: Đưa mọi đặc trưng về trung bình `0`, độ lệch chuẩn `1` để cột *tiền* (hàng trăm USD) không áp đảo cột *số phiên* khi tính khoảng cách. |
| **K-Means / GMM / DBSCAN** | 3 thuật toán phân cụm đối chứng: **K-Means (`K=4`)** được chọn làm chính vì cụm cân bằng và dễ diễn giải; **GMM** (phân cụm mềm theo xác suất phân phối chuẩn) và **DBSCAN** (theo mật độ) dùng để kiểm chéo cấu trúc cụm. |
| **Silhouette Score (`0.3983`)** | Thước đo chất lượng phân cụm trong `[-1, 1]` (**càng cao càng tốt**): đo mức độ một điểm nằm *gần cụm của mình* và *xa các cụm khác*. |
| **DBI — Davies-Bouldin Index (`1.0815`)** | Đo mức độ *chồng lấn* giữa các cụm (**càng thấp càng tốt**). `K=4` đạt DBI thấp nhất trong dải $K=3..8$. |
| **NMI — Normalized Mutual Information (`0.5530`)** | Đo độ *đồng thuận* giữa hai kết quả phân cụm khác nhau (K-Means vs GMM) trên thang `[0, 1]`. `0.553` xác nhận cấu trúc 4 cụm ổn định. |
| **`cluster_id = -1` (`Zero_History_Cold_Start`)** | Nhãn riêng tách biệt cho khách `zero_history` ở `val`/`test` để không gán bừa họ vào 4 cụm chính làm méo chân dung cụm. |

---

## 3. Thuật ngữ Khai phá Luật Kết hợp & Chuỗi (`Step 5 — mine_rules.py` & `rule_scorer.py`)

| Thuật ngữ | Giải thích ngắn gọn & Vai trò trong dự án |
| :--- | :--- |
| **FP-Growth** | Thuật toán khai phá tập phổ biến và luật kết hợp `A → B` (*khách xem/mua A trong phiên thì hay xem/mua thêm B*) nhanh hơn Apriori vì dùng cây nén FP-Tree, không sinh tổ hợp ứng viên thừa. |
| **Antecedent / Consequent / Lift** | Với luật `A → B`: `A` là **vế trái** (*antecedent*), `B` là **vế phải** (*consequent*). **`Lift`** (độ nâng) đo xem `A` và `B` đi cùng nhau có liên quan thật hay chỉ vì `B` quá phổ biến (`Lift > 1` mới có ý nghĩa, nên lấy `max(0, lift - 1)`). |
| **`ant_set.issubset(observed_set)`** | Điều kiện khớp chặt: nếu luật có nhiều món ở vế trái (vd `{Ốp lưng, Kính} → Tai nghe`), user phải từng tương tác với **đủ toàn bộ vế trái** thì luật mới được cộng điểm. |
| **Next-Item Transition Matrix (`A → B`)** | Ma trận xác suất chuyển tiếp theo **thứ tự thời gian** trong cùng phiên: vừa xem `A` xong thì bước tiếp theo hay bấm sang `B`. |
| **0 Self-loop (`src != tgt`)** | Cấm luật tự trỏ vào chính mình (`A → A`), tránh sinh luật vô nghĩa kiểu *"đang xem iPhone X nên gợi ý lại đúng iPhone X"*. |
| **Ablation Study (Thí nghiệm cắt bỏ)** | Tắt riêng một thành phần (ở đây là luật cụm Step 5) và giữ nguyên toàn bộ hệ thống còn lại để đo đóng góp thuần của nó (`+6.35% NDCG@10` trên Test). |

---

## 4. Thuật ngữ Tầng 1 — Retrieval / Lọc nhanh Top-50 (`Step 6A — cf_als_retrieval.py`)

| Thuật ngữ | Giải thích ngắn gọn & Vai trò trong dự án |
| :--- | :--- |
| **Two-Stage Architecture (Kiến trúc 2 tầng)** | • **Tầng 1 (Retrieval):** Lọc nhanh từ `55,070` sản phẩm xuống **Top-50** ứng viên tiềm năng cho mỗi user.<br>• **Tầng 2 (Reranking):** Dùng mô hình học máy nhiều đặc trưng sắp xếp tinh lại 50 ứng viên để chọn **Top-20** cuối cùng. |
| **Item-CF (Item-based Collaborative Filtering)** | Lọc cộng tác theo sản phẩm: *"Sản phẩm A và B giống nhau nếu nhiều user cùng tương tác với cả hai"*, sau đó gợi ý món giống với lịch sử user. |
| **Shrinkage Cosine ($\lambda = 15$)** | Công thức nén độ tương đồng: $\text{sim}(i,j) = \frac{n_{ij}}{n_{ij}+15}\cdot\text{cosine}(i,j)$ ($n_{ij}$ là số user tương tác chung). Nếu 2 món hiếm chỉ vô tình trùng 1 user ($n_{ij}=1$), Cosine thường báo ảo `1.0`, còn Shrinkage nhân thêm $\frac{1}{16}$ để kéo tụt điểm xuống, chặn ảo giác nhóm Rare. |
| **ALS (Alternating Least Squares)** | Thuật toán phân rã ma trận `User × Item` thành hai ma trận vector ẩn 64 chiều (`factors=64`) đại diện cho sở thích user và đặc tính sản phẩm; `reg=0.05` là hệ số phạt L2 chống học vẹt; `iter=15` là số vòng lặp luân phiên. |
| **ALS Fold-in (`recalculate_user=True`)** | Khi gặp user mới hoặc user có thêm lịch sử ở `val`/`test`, hệ thống không cần train lại toàn bộ ma trận ALS, mà giải nhanh vector 64 chiều của riêng user đó dựa trên ma trận sản phẩm đã cố định từ Train. |
| **Min-Max per user** | Chuẩn hóa điểm thô của từng nguồn (`ALS`, `CF`, `Rule`) trên **từng user** về cùng khoảng `[0, 1]` trước khi cộng tổ hợp tuyến tính `0.55*ALS + 0.30*CF + 0.15*Rule`. |
| **Popularity Fallback** | Cơ chế dự phòng cho nhóm `zero_history` (chưa có lịch sử để chạy CF/ALS) → gợi ý Top sản phẩm phổ biến nhất tập Train (`01–17/10`). |

---

## 5. Thuật ngữ Tầng 2 — Reranking (`Step 6B — reranker_lgbm.py`)

| Thuật ngữ | Giải thích ngắn gọn & Vai trò trong dự án |
| :--- | :--- |
| **`5-fold GroupKFold` trên `val`** | Chia tập `val` thành 5 phần để train chéo 5 mô hình LightGBM rồi lấy trung bình. Chữ **`Group`** bảo đảm toàn bộ 50 ứng viên của cùng 1 `user_id` nằm trọn trong cùng 1 fold, không bị chia đôi giữa train và valid. |
| **OOF (Out-Of-Fold)** | Điểm dự đoán trên phần fold mà mô hình **không được học** lúc huấn luyện → dùng để chọn hệ số pha trộn `α` một cách khách quan, tránh tự chấm bài chính mình. |
| **`LGBMRanker (lambdarank)`** | Mô hình học xếp hạng (*Learning-to-Rank*), tối ưu trực tiếp cho thứ tự Top đầu (`NDCG`): đưa món đúng lên hạng 1–3 được thưởng mạnh hơn hạng 15–20. |
| **`LGBMClassifier (binary, balanced)`** | Mô hình phân loại nhị phân dự đoán xác suất user tương tác (`0` hoặc `1`). Tham số `balanced` tự cân bằng trọng số vì số nhãn `1` (trúng) rất ít so với nhãn `0` (trượt). Kết hợp `0.6 * Ranker + 0.4 * Classifier` giúp vừa sắc thứ hạng vừa ổn định xác suất. |
| **Blend `α * lgbm_norm + (1-α) * stage1_norm`** | Pha trộn điểm chuẩn hóa của LightGBM (Tầng 2) với điểm Hybrid gốc (Tầng 1) theo tỷ lệ `α` tối ưu trên OOF `val` để giảm phương sai xếp hạng. |

---

## 6. Thuật ngữ Mở rộng Nghiên cứu (Mở rộng 1 & Mở rộng 2)

| Thuật ngữ | Giải thích ngắn gọn & Vai trò trong dự án |
| :--- | :--- |
| **Discovery (`exclude_seen = True`)** | Nhánh bài toán **khám phá sản phẩm mới** (Pipeline chính `src/` & Mở rộng 1): cấm gợi ý lại món user từng xem, phù hợp mục *"Có thể bạn cũng thích"*. |
| **Re-engagement (`allow_seen = True`)** | Nhánh bài toán **nhắc lại sản phẩm đang quan tâm + gợi ý mới** (Mở rộng 2): cho phép đưa tối đa 40 món user vừa xem gần đây vào pool ứng viên kèm điểm độ mới (`recency`), phù hợp mục *"Xem lại sản phẩm bạn vừa xem"*. |
| **Session Co-visitation (`window=5`, `a != b`, `1.5×`)** | Đồ thị đồng duyệt trong cùng phiên: nếu trong 1 phiên user xem món `a` rồi trong vòng **5 bước kế tiếp** xem món `b` (`a != b`) thì nối cạnh `(a, b)`; phiên có phát sinh mua hàng được thưởng trọng số `1.5×`. Bắt mạnh ngữ cảnh ngắn hạn trong buổi mua sắm. |
| **Trend 7 ngày cuối (`11–17/10`)** | Đếm độ phổ biến của sản phẩm chỉ trong **7 ngày sát mốc cắt** (thay vì toàn bộ 17 ngày Train), giúp bắt xu hướng gần nhất mà vẫn sạch 100% không chạm vào tương lai (`>= 18/10`). |

---

## 7. Chỉ số Đánh giá Hệ thống Khuyến nghị (`evaluate.py`)

| Chỉ số | Công thức / Ý nghĩa dễ hiểu |
| :--- | :--- |
| **`HR@K` (Hit Rate @ K)** | Tỷ lệ người dùng có **ít nhất 1 sản phẩm trúng đáp án** nằm trong Top-`K` gợi ý. Ví dụ `HR@10 = 19.26%` nghĩa là cứ 100 khách thì gần 20 khách bấm/mua ít nhất 1 món trong 10 món hệ thống gợi ý. |
| **`NDCG@K`** *(Normalized Discounted Cumulative Gain)* | Đo **chất lượng thứ hạng** trong Top-`K` (thang `[0, 1]`): món trúng đứng ở vị trí #1 được điểm cao nhất, đứng ở #10 bị chiết khấu mạnh theo $\frac{1}{\log_2(\text{rank}+1)}$. Đây là thước đo chuẩn vàng cho bài toán xếp hạng. |
| **`Precision@K` / `Recall@K`** | • `Precision@K`: Trong `K` món gợi ý, có bao nhiêu % là món đúng.<br>• `Recall@K`: Trong tổng số món user thực sự quan tâm tuần tới, Top-`K` bắt được bao nhiêu %. |
| **Full-target vs Warm-item Evaluation** | • **Full-target:** Chấm trên toàn bộ đáp án thực tế (bao gồm cả `Unseen Item`) → phản ánh trần hiệu năng thật khi chạy ngoài đời.<br>• **Warm-item (`Frequent >= 10`):** Chỉ chấm trên các sản phẩm mô hình đã từng học ở Train → đo công bằng năng lực cá nhân hóa thuần của thuật toán. |
