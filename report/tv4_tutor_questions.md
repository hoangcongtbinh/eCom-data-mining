# Câu hỏi Ôn tập & Kiểm tra Hiểu biết Pipeline — TV4 (Minh Huy)

> **Hướng dẫn:** Hãy điền câu trả lời của bạn vào ngay dưới mỗi mục `> Trả lời:` rồi gửi lại file này để tôi chấm, góp ý và bổ sung cho buổi bảo vệ Tuần 15–16.

---

## Phần 1: Kiến trúc Pipeline & Chống Data Leakage
1. Trong `src/cf_als_retrieval.py`, tại sao `train_csr` chỉ lọc `split == 'train'` & `split_part == 'full'`, còn `val`/`test` lại chỉ lọc `split_part == 'observed_history'`? Điều gì xảy ra nếu ta vô tình đưa `target_future` vào `obs_csr`?
   > Trả lời:

2. Nếu một sản phẩm chỉ xuất hiện ở tập `test` (`target_future` hoặc `observed_history`) mà không có trong tập `train`, `build_observed_matrix` hiện tại xử lý thế nào? Tại sao phải làm vậy?
   > Trả lời:

---

## Phần 2: Item-based CF & ALS Fold-in
3. Trong `ItemCFModel.fit()`, tại sao ta phải chuẩn hóa L2 theo từng hàng của `item_user` rồi mới nhân `item_normed @ item_normed.T`, và tại sao phải `setdiag(0.0)`?
   > Trả lời:

4. Giải thích cơ chế `recalculate_user=True` trong `ALSFoldInModel.recommend_fold_in()`. Vì sao không dùng `userid` trực tiếp như user trong tập train?
   > Trả lời:

5. Nhìn vào kết quả mock data (`NDCG@10` tăng từ `0.0249` lên `0.0348` khi chỉnh `factors`, `regularization`, `iterations`), theo bạn trên dữ liệu thật 5.67 GB cần lưu ý gì khi chọn `factors` và `regularization`?
   > Trả lời:

---

## Phần 3: Hybrid Rule Boost, Cold-Start & Data Contract
6. Trong `HybridRetriever.retrieve_for_user()`, tại sao ta phải chuẩn hóa Min-Max (`_minmax_norm`) cho `als_score`, `item_cf_score`, và `rule_boost_score` trước khi nhân với trọng số $\alpha, \beta, \gamma$?
   > Trả lời:

7. Khi `user_row.nnz == 0` (user cold-start), `HybridRetriever` xử lý ra sao? Điều này giúp ích gì cho `candidates_val_test.parquet` khi chuyển sang LightGBM Reranker của TV2?
   > Trả lời:

8. Kiểm tra lại `docs/DATA_CONTRACT.md` §2.9 và §2.10: `candidates_val_test.parquet` và `recs_output.parquet` có những cột bắt buộc nào và kiểu dữ liệu của `retrieval_rank` / `rank` là gì?
   > Trả lời:
