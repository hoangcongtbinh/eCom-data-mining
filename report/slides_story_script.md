# Kịch bản Kể chuyện & Lời dẫn Chuyển Slide Bảo vệ (`report/slides_defense.tex`)

> **Tinh thần trình bày:** Không đọc lại nguyên văn chữ trên slide. Mỗi slide trả lời đúng **1 câu hỏi trong mạch điều tra**: *Tại sao phải làm bước này? $\rightarrow$ Nhóm đã phát hiện ra điều gì? $\rightarrow$ Điểm nghẽn nào dẫn tới bước kế tiếp?*  
> **Tổng thời lượng gợi ý:** ~15–17 phút (17 slide nội dung + Live Demo ngắn ở Slide 15; Phụ lục A–C chỉ mở khi hội đồng hỏi sâu).

---

## Hồi 1: Đặt bài toán thật & Xây nền móng không "ăn gian" tương lai (Slide 1 – 5)

### Trang bìa $\rightarrow$ Slide 1: Bài toán Thực tế & 4 Câu hỏi Nghiên cứu (~50s)
- **Lời dẫn chính:**  
  "Chào thầy/cô và các bạn. Thay vì tiếp cận hệ khuyến nghị như một bài toán chia train/test ngẫu nhiên trên giấy, Nhóm 13 bắt đầu từ câu hỏi vận hành thực tế trên bộ log REES46 gốc 42.45 triệu sự kiện: *Giả sử hôm nay là đêm 24/10, tuần tới từ 25 đến 31/10 sàn nên gợi ý Top-20 sản phẩm nào kèm lời giải thích cho từng khách?*  
  Đặc biệt, nhóm tách rạch ròi 2 vị trí hiển thị thật trên sàn: ô **Discovery ('Có thể bạn cũng thích')** chỉ gợi ý món mới, và ô **Re-engagement ('Tiếp tục xem')** được phép nhắc lại món khách đang cân nhắc dở. Toàn bộ nghiên cứu đi qua 4 câu hỏi từ RQ1 đến RQ4 tương ứng với hai chặng: *Đánh giá trung thực & hiểu khách* trước, rồi mới *Cá nhân hóa sâu theo ngữ cảnh*."
- **Câu nối sang Slide 2:**  
  *"Để trả lời trọn vẹn 4 câu hỏi này, nhóm thiết kế một luồng nghiên cứu khép kín gồm 7 bước."*

### Slide 2: Hành trình Nghiên cứu & Kiến trúc Hệ thống (~45s)
- **Lời dẫn chính:**  
  "Sơ đồ này là bản đồ câu chuyện của nhóm: đi từ log thô 5.67 GB $\rightarrow$ lọc bot trên toàn bộ dữ liệu rồi lấy mẫu công bằng 80,000 người dùng và cắt theo mốc thời gian `17/7/7` $\rightarrow$ phân cụm khách hàng RFM và rút trích luật mua kèm theo cụm. Sau đó, cả chân dung cụm lẫn luật mua kèm đều được đưa vào kiến trúc khuyến nghị 2 tầng (Lọc nhanh 55 nghìn món xuống Top-50, rồi xếp hạng bằng LightGBM). Điểm đáng chú ý là bước số 6 — **phân tích lỗi** — không phải điểm kết thúc, mà chính là bàn đạp để nhóm phát triển tiếp hai nhánh **Mở rộng 1** và **Mở rộng 2**."
- **Câu nối sang Slide 3:**  
  *"Trước khi đi sâu vào từng bước, em xin lướt nhanh 30 giây về bản đồ vai trò và lý do phối hợp giữa các thuật toán trong hệ thống."*

### Slide 3: Bản đồ Thuật toán — Vai trò, Cơ chế & Lý do Phối hợp (~35s)
- **Lời dẫn chính:**  
  "Em không đọc lại từng ô mà nhấn vào **lý do chúng nối tiếp nhau**:  
  - **K-Means (`K=4`)** giúp tách chân dung khách nhưng chưa tự gợi ý sản phẩm.  
  - **FP-Growth** (đồng xuất hiện trong giỏ) và **Chuỗi $A \rightarrow B$** (có thứ tự trước–sau, đã lọc tự lặp) giải thích rất rõ ràng nhưng chỉ phủ được **~9.2%**.  
  - Vì vậy, tầng 1 ghép **Item-CF có shrinkage $\lambda=15$** (bắt tương đồng trực tiếp, mạnh ở khách quen) với **ALS fold-in 64 chiều** (bắt gu tiềm ẩn, phủ chéo tốt) để quét rộng 55 nghìn sản phẩm.  
  - Tầng 2 dùng **LightGBM** chấm lại Top-50 theo ngữ cảnh cụm và giá; còn nhánh Mở rộng 1 bổ sung thêm đồ thị **Co-visitation** (`window=5`) để bắt nhanh các cặp khách hay đặt cạnh nhau so sánh trong phiên. Công thức và siêu tham số chi tiết nhóm để ở Phụ lục A–B ạ."
- **Câu nối sang Slide 4:**  
  *"Giờ đi vào bước nền móng đầu tiên: vì sao cách chia tập `17/7/7` ở đầu nguồn lại quyết định độ trung thực của toàn bộ nghiên cứu?"*

### Slide 4: Thiết kế Thực nghiệm — Cắt theo Mốc Thời gian 17/7/7 (~55s)
- **Lời dẫn chính:**  
  "Đầu tiên cần nói rõ quy mô để tránh hiểu nhầm: trên **toàn bộ log gốc**, sau khi bỏ giá $\le 0$ và 423 bot còn **42.30 triệu dòng / 3.02 triệu người dùng**. Để chạy khả thi toàn bộ pipeline (Item-CF, ALS, FP-Growth, LightGBM), nhóm lấy mẫu ngẫu nhiên **80,000 người dùng** theo thứ tự hash `user_id` (`seed=42`, hoàn toàn không nhìn hành vi tương lai) — thu được **1.12 triệu sự kiện / 206,007 phiên**.  
  Sau đó nhóm cắt theo **mốc thời gian toàn cục `17/7/7`**: 17 ngày đầu huấn luyện gốc (`51,864 u`), 7 ngày giữa Validation (`29,762 u`), và 7 ngày cuối `25–31/10` làm Test (`27,069 u`) — các tập này giao nhau theo thời gian, tổng duy nhất **79,999 user** sau khi loại đúng 6 phiên vắt ngang mốc 0h để **0% cắt đôi phiên đang mua dở**.  
  Cách chia thật này phơi bày ngay thử thách ngoài đời: trong `27,069` khách tuần Test, có tới **45.4% là khách mới (chưa có lịch sử)** chưa từng xuất hiện trước ngày 25/10, và **13.2%** tương tác rơi vào các mặt hàng mới lên kệ."
- **Câu nối sang Slide 5:**  
  *"Khi mở hộp dữ liệu hành vi bên trong ra xem, nhóm phát hiện hai đặc điểm buộc phải xử lý trước khi làm mô hình."*

### Slide 5: Khám phá Hành vi & Làm sạch Phiên mua sắm (>30 phút) (~55s)
- **Lời dẫn chính:**  
  "Trên **mẫu 80k người dùng** (~1.12 triệu dòng), nhìn vào phễu bên trái: hơn **96% dữ liệu chỉ là lượt click xem**, số lượt thêm giỏ và mua thật cực kỳ thưa và phân hóa mạnh — nên không thể đối xử với mọi khách hàng bằng một công thức chung.  
  Thứ hai, ở bảng bên phải (tính riêng trên **tập Train 51,864 người dùng** để so sánh công bằng): phiên gốc của hệ thống vừa bị hiện tượng treo tab kéo dài tới **15.6 ngày**, vừa bị vỡ thành nhiều phiên chỉ có 1 sự kiện (`34.0%`). Khi nhóm tái tạo lại phiên theo chuẩn nghỉ **quá 30 phút**, hai tác dụng xảy ra đồng thời: các phiên rời rạc được gộp gọn (`số phiên` giảm từ `132,645` xuống `112,303`, `phiên 1 sự kiện` giảm còn `29.6%` nên `median` tăng từ `68s` lên `102s`), còn các phiên treo dài bất thường được loại bỏ (`thời lượng TB` giảm 58% từ `848s` về `354s`, `max` giảm ~90 lần còn `4.15 giờ`). Nhờ vậy, tỷ lệ phiên có mua hàng tăng từ **7.03% lên 7.67%** — trả lại đúng từng 'lần đi chợ' thật cho bước khai phá giỏ hàng phía sau."
- **Câu nối sang Slide 6:**  
  *"Từ phát hiện hành vi phân hóa mạnh ở phễu chuyển đổi, bước tự nhiên tiếp theo là tìm xem trên sàn thực sự có bao nhiêu nhóm khách hàng."*

---

## Hồi 2: Thấu hiểu khách hàng qua Cụm RFM & Luật mua kèm (Slide 6 – 8)

### Slide 6: Phân khúc Khách hàng — Vì sao là $K=4$? (~45s)
- **Lời dẫn chính:**  
  "Nhóm thử nghiệm K-Means đối chiếu cùng GMM trên 10 đặc trưng RFM chỉ tính từ tập Train. Ba chỉ số độc lập cùng hội tụ tại **$K=4$**: đường Inertia gãy khuỷu tay rõ ở $K=4$, Silhouette của K-Means tạo đỉnh cục bộ **0.398** trước khi sụt mạnh ở $K=5$, và Davies-Bouldin chạm đáy thấp nhất **1.082**.  
  Nhóm không chọn $K=2$ vì nó gom chung người hay bỏ giỏ với khách VIP; cũng ưu tiên K-Means thay vì GMM vì GMM có Silhouette rơi sâu dưới 0.22 khi $K>2$, trong khi K-Means tách cụm rõ hơn và cung cấp sẵn khoảng cách tâm cụm gọn nhẹ cho tầng học máy."
- **Câu nối sang Slide 7:**  
  *"Vậy 4 cụm khách hàng này ngoài đời là những ai?"*

### Slide 7: Chân dung 4 Cụm Khách hàng & Chiến lược Riêng (~55s)
- **Lời dẫn chính:**  
  "Biểu đồ radar khắc họa 4 chân dung hoàn toàn khác nhau:  
  - **Cụm 0 (55.9%)** là khách ghé nhanh lướt ít (chỉ ~2.4 lượt xem) $\rightarrow$ cần gợi ý an toàn theo độ phổ biến cùng ngành.  
  - **Cụm 1 (30.0%)** là nhóm dạo xem rất nhiều (~20 món) nhưng chưa bỏ giỏ $\rightarrow$ rất cần luật gợi ý sản phẩm.  
  - **Cụm 2 (4.5%)** là nhóm **do dự bỏ giỏ tới 96%** $\rightarrow$ cần ưu tiên sản phẩm thay thế vừa tầm giá.  
  - **Cụm 3 (9.6%)** là khách **VIP mua đều**, chi tiêu trung bình **655 đô**, tỷ lệ bỏ giỏ chỉ 9% $\rightarrow$ phù hợp bán chéo phân khúc cao.  
  Riêng **28,135 khách mới (chưa có lịch sử)** ở Val/Test được tách hẳn ra **cụm `-1`** để không làm lệch tâm 4 cụm thật."
- **Câu nối sang Slide 8:**  
  *"Khi đã hiểu từng tệp khách, nhóm đặt câu hỏi: trong mỗi cụm, những mặt hàng nào thường kéo nhau vào cùng một phiên mua sắm?"*

### Slide 8: Luật Kết hợp theo Cụm — Giá trị Giải thích & Điểm nghẽn (~60s)
- **Lời dẫn chính:**  
  "Khai phá FP-Growth và chuỗi tuần tự riêng trên từng cụm thu được **1,261 luật kết hợp** và **2,927 chuỗi chuyển tiếp sạch** (đã khử 100% lỗi tự lặp $A \rightarrow A$). Dữ liệu bật ra nhiều luật rất đời thực: ví dụ khách xem *Loa siêu trầm* thường tìm tiếp *Đầu phát nhạc ô tô* với độ nâng Lift tới **15.1** ở cụm VIP; hay xem *Máy giặt* đi kèm *Tủ lạnh* ở cụm dạo xem.  
  Thử nghiệm Ablation chứng minh thêm luật cụm giúp tăng **+6.35% NDCG@10**, đặc biệt nhóm **dạo xem (C1) tăng vọt +25.3%** vì họ chưa khóa cứng vào một món cố định nên rất hợp với gợi ý mở rộng, đồng thời sinh hơn **23,500 lời giải thích tự nhiên**.  
  **Tuy nhiên, đây cũng là lúc nhóm gặp nút thắt lớn:** luật kết hợp đòi hỏi tần suất xuất hiện dày nên chỉ kích hoạt được trên **~9.2% cặp ứng viên** — không thể bao phủ kho hàng 55 nghìn sản phẩm!"
- **Câu nối sang Slide 9:**  
  *"Để vượt qua giới hạn độ phủ 9.2% đó mà không đánh mất thông tin cụm và luật, nhóm tiến lên kiến trúc khuyến nghị 2 tầng."*

---

## Hồi 3: Hệ Khuyến nghị 2 Tầng & Giải mã Hộp đen (Slide 9 – 12)

### Slide 9: Kiến trúc Khuyến nghị 2 Tầng — Phủ rộng rồi Chấm kỹ (~55s)
- **Lời dẫn chính:**  
  "Kiến trúc 2 tầng chia việc giống đúng các sàn lớn:  
  - **Tầng 1** quét toàn bộ **55,070 sản phẩm Train** để rút ra Top-50 ứng viên bằng tổ hợp 3 nguồn: **Item-CF có hệ số làm mịn (shrinkage) $\lambda=15$** (để chặn bẫy 1–2 người tình cờ bấm chung 2 sản phẩm ít lượt xem mà sinh điểm tương đồng ảo), cộng với **ALS Fold-in** bắt gu tiềm ẩn và điểm thưởng từ **Luật cụm**.  
  - **Tầng 2** dùng **LightGBM** huấn luyện bằng `5-fold GroupKFold` không rò rỉ trên tập Val, kết hợp cả đầu ra Xếp hạng (Ranker) lẫn Phân loại xác suất (Classifier) trên **36 đặc trưng ngữ cảnh** để chốt Top-20 cuối cùng."
- **Câu nối sang Slide 10:**  
  *"Liệu sự cầu kỳ của Tầng 2 có thực sự thắng được cách trộn điểm tuyến tính đơn giản ở Tầng 1 hay không? Bảng kết quả thực nghiệm trả lời rất rõ."*

### Slide 10: Kết quả Thực nghiệm (Discovery) — Sức mạnh Học Phi tuyến (~60s)
- **Lời dẫn chính:**  
  "Trên bài toán Discovery (cấm gợi ý lại món đã xem), **LightGBM đứng số 1 trên mọi lát cắt**: đạt **17.70% HR@10** toàn tập, **17.85%** trên khách quen và **19.09%** trên khách tích cực — tức cứ chưa đầy 6 khách quay lại thì hơn 1 người tương tác trúng Top-10.  
  Có một phát hiện rất thú vị ở bảng số này: mô hình `hybrid` trộn trọng số cứng ($0.55\text{ ALS} + 0.30\text{ CF} + 0.15\text{ Rule}$) thực tế lại **thua nhẹ `item_cf` đơn lẻ** trên tập khách quen (`16.19%` so với `16.48%`), bởi trọng số cố định không hợp cho mọi nhóm khách. Chỉ khi đưa vào **LightGBM** để mô hình tự học phi tuyến khi nào nên tin CF, khi nào nên tin ALS hay Luật theo từng cụm, hiệu năng mới bứt lên dẫn đầu (**+23.8%** so với mốc bán chạy ở nhóm tích cực) và giữ độ an toàn tuyệt đối (**0% rò rỉ hàng chưa mở bán**, chỉ chọn **1.74%** sản phẩm ít tương tác)."
- **Câu nối sang Slide 11:**  
  *"Để chắc chắn LightGBM thắng nhờ hiểu khách chứ không phải nhờ học vẹt đồ bán chạy, nhóm mở hộp đen 36 đặc trưng của nó ra kiểm tra."*

### Slide 11: Giải mã LightGBM — Mô hình Thực sự Nhìn vào Đâu? (~45s)
- **Lời dẫn chính:**  
  "Biểu đồ Feature Importance cho thấy mô hình phối hợp đủ 4 góc nhìn: quan trọng hàng đầu không chỉ là điểm thô Tầng 1, mà là **tỷ số điểm món đó so với mức trung bình của riêng user đó** (`score_ratio_to_user_mean`), đi cùng **độ gắn bó thương hiệu/ngành hàng**, **độ dày lịch sử RFM của cụm**, và **độ chênh giá sản phẩm so với sức chi tiêu cụm**. Tức là mô hình thực sự cân nhắc xem món hàng có đúng hãng quen và vừa túi tiền tệp khách đó hay không."
- **Câu nối sang Slide 12:**  
  *"Nhưng nghiên cứu nghiêm túc thì phải nhìn thẳng vào chỗ mô hình làm chưa tốt. Nhóm đã chia tập Test thành 5 mức độ dày lịch sử để phân tích lỗi."*

### Slide 12: Phân tích Lỗi theo Độ dày Lịch sử & Động lực Đào sâu (~60s)
- **Lời dẫn chính:**  
  "Biểu đồ phân tích lỗi chỉ ra rõ 3 vùng hành vi:  
  - Ở nhóm **0 sự kiện** (45.4% Test), chưa có thông tin nên mọi mô hình có fallback đều neo an toàn ở mức bán chạy `17.52%`.  
  - Vùng đau nhất là **Few-shot (1–3 sự kiện)**: vài cú click đầu đời rất nhiễu (xác suất tuần sau khách còn ở lại đúng ngành hàng đó chỉ 43.7%), làm cá nhân hóa tạm thua gợi ý bán chạy (`13.82%` so với `16.50%`).  
  - Ngược lại, từ **4 sự kiện trở lên**, LightGBM vượt xa bán chạy, chạm đỉnh **+39.0%** ở nhóm khách Power.  
  Chính từ bức tranh lỗi này, nhóm đặt tiếp **2 câu hỏi nghiên cứu sâu hơn**: *Một là, làm sao bắt nhanh ý định xem chung ngay trong phiên và cơn sốt hàng hóa 7 ngày cuối để kéo trần Khám phá mới lên nữa? Hai là, việc cấm gợi ý lại món cũ có đang bỏ phí hành vi cân nhắc mua lại ngoài đời thực không?*"
- **Câu nối sang Slide 13:**  
  *"Câu hỏi đầu tiên đưa nhóm tới **Mở rộng 1**."*

---

## Hồi 4: Cao trào Nghiên cứu Mở rộng, Demo thật & Tổng kết (Slide 13 – 17)

### Slide 13: Mở rộng 1 — Bắt sóng Phiên & Xu hướng Ngắn hạn (~55s)
- **Lời dẫn chính:**  
  "Ở **Mở rộng 1**, vẫn giữ nguyên luật chơi khắt khe của ô *'Có thể bạn cũng thích'* (cấm lặp món đã xem trên mốc `17/7/7` sạch), nhóm bổ sung thêm 2 nguồn tín hiệu nhạy bén hơn: **đồ thị đồng xuất hiện trong phiên (Session Co-visitation)** gồm hơn 52 nghìn nút để bắt các món khách hay mở đặt cạnh nhau so sánh, cùng **xu hướng độ hot 7 ngày cuối của tập Train (`11–17/10`)**.  
  Kết quả tạo bước nhảy rõ rệt: `HR@10` toàn tập tăng từ `17.70%` lên **19.26%**, khách quen lên **20.70%** và khách tích cực chạm mốc **22.00%** — vượt gợi ý bán chạy tới **+42.7%**. Phân tích mức đóng góp khẳng định thứ hạng Tầng 1 vẫn là xương sống chính (gấp 2.7 lần điểm hybrid thô), được tiếp sức đúng lúc bởi tín hiệu phiên và xu hướng tuần cuối."
- **Câu nối sang Slide 14:**  
  *"Còn câu hỏi thứ hai — nếu khách thực sự cần được nhắc lại món họ đang phân vân thì sao? Đó là câu chuyện của **Mở rộng 2**."*

### Slide 14: Mở rộng 2 — Nhắc lại Đúng lúc (Re-engagement) (~55s)
- **Lời dẫn chính:**  
  "Khi kiểm tra hành vi thật trên tuần Test, nhóm phát hiện một con số rất đắt giá: với mặt hàng điện tử, gia dụng trên REES46, có tới **37.8% khách quen** quay lại xem chính sản phẩm họ đã ngắm tuần trước!  
  Vì vậy, ở ô giao diện *'Tiếp tục xem sản phẩm bạn vừa quan tâm'* (tách biệt hoàn toàn, không đem so thắng–thua ngang với Mở rộng 1), **Mở rộng 2** cho phép tối đa 40 món khách vừa xem gần đây vào tranh hạng công bằng cùng ứng viên mới. Kết quả đạt **41.04% HR@10** trên khách quen và **45.17%** trên khách tích cực. Hay nhất là mô hình không hề nhồi 100% đồ cũ gây chán, mà tự học cách pha trộn **53% nhắc lại món vừa xem gần nhất + 47% gợi ý mẫu thay thế/mở rộng**."
- **Câu nối sang Slide 15:**  
  *"Để mọi con số từ đầu đến giờ không nằm yên trên báo cáo tĩnh, nhóm đóng gói toàn bộ thành hệ thống kiểm chứng trực quan trên Streamlit."*

### Slide 15: Kiểm chứng Trực quan — Streamlit App & Câu chuyện Khách Thật (~60s)
- **Lời dẫn chính:**  
  "Ứng dụng Streamlit 4 Tab cho phép hội đồng tra cứu trực tiếp từng cụm, từng luật và kiểm chứng từng người dùng trên tập Test.  
  Em xin lấy một ca có thật ngay trên **Tab 4 — khách hàng VIP mã `513315832`**:  
  - Trước ngày 25/10, vị khách này từng cân nhắc **2 mẫu điện thoại** (Apple, Samsung) và **2 mẫu máy giặt** (Samsung, Beko).  
  - Không hề biết trước tuần sau khách làm gì, hệ thống xếp **Hạng #1** là một mẫu máy giặt Samsung khác *(nhờ tương đồng Item-CF)* và **Hạng #2** là một chiếc iPhone khác *(gợi ý từ Luật cụm VIP)*.  
  - Khi mở dữ liệu thật tuần `25–31/10` ra đối chiếu: khách quay lại tương tác **đúng cả hai vị trí #1 và #2**, đạt điểm xếp hạng tuyệt đối `NDCG@10 = 1.00`!"
- **Câu nối sang Slide 16:**  
  *"Từ câu chuyện cụ thể đó, nhóm xin đúc kết lại 4 phát hiện cốt lõi và các hướng phát triển tiếp theo."*

### Slide 16: Đúc kết 4 Phát hiện Nghiên cứu & Hướng Phát triển (~50s)
- **Lời dẫn chính:**  
  "Tựu trung lại hành trình của Nhóm 13 gói gọn trong 4 thông điệp:  
  1. **Thiết kế đánh giá quyết định sự thật (`17/7/7`):** giúp nhìn thẳng vào áp lực 45.4% khách mới mỗi tuần mà không rò rỉ tương lai.  
  2. **Cụm & Luật mang lại chiến lược và tiếng nói giải thích:** cải thiện mạnh nhất ở nhóm khách dạo xem (+25.3%).  
  3. **Học phi tuyến 2 tầng vượt trội trộn cứng:** hệ số làm mịn (shrinkage) giảm nhiễu sản phẩm ít tương tác và LightGBM phối hợp ngữ cảnh tăng +23.8% trên khách tích cực.  
  4. **Đặt đúng bài toán lên đúng vị trí giao diện:** đạt **22.0%** cho khám phá món mới (Mở rộng 1) và **41.0%** cho nhắc lại chốt đơn (Mở rộng 2).  
  Về giới hạn, nhóm nhìn nhận nhãn đánh giá hiện còn thiên về lượt xem (~96%) và vùng 1–3 click còn nhiễu; hướng tới nhóm sẽ tối ưu trực tiếp trọng số mua hàng/doanh thu và tích hợp mô hình nội dung đa phương thức Two-Tower."
- **Câu nối sang Slide 17:**  
  *"Cuối cùng là bảng phân công đóng góp của 5 thành viên trong nhóm."*

### Slide 17 $\rightarrow$ Slide Q&A: Phân công Đóng góp & Cảm ơn (~25s)
- **Lời dẫn chính:**  
  "Khối lượng công việc được chia đều 20% cho mỗi thành viên xuyên suốt từ ETL chống rò rỉ, Phân cụm & LightGBM, Khai phá luật, Truy xuất Tầng 1 cho đến Mở rộng thực nghiệm và Ứng dụng Streamlit, tất cả khóa chặt qua hợp đồng dữ liệu Parquet chung.  
  Cảm ơn thầy/cô và các bạn đã lắng nghe! Nhóm 13 rất mong nhận được câu hỏi phản biện và sẵn sàng thao tác trực tiếp trên bản Live Demo ạ."
