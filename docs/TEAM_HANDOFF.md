# Hướng dẫn bàn giao dữ liệu TV1

Tài liệu này hướng dẫn nhóm nhận code, contract và bốn bảng Parquet Step 1–3.

## 1. Những file nên commit/push lên Git

Commit các file mã nguồn và tài liệu sau:

```text
docs/DATA_CONTRACT.md
docs/TEAM_HANDOFF.md
data/processed/README.md
scripts/normalize_raw.py
scripts/build_step1_3.py
scripts/verify_schema.py
scripts/verify_step1_3.py
scripts/qa_downstream.py
scripts/repro_check.py
scripts/eda_step1_3.py
report/task1_Hanh/step1_3_pipeline.md
report/task1_Hanh/bot_filter_summary.md
report/task1_Hanh/processed_manifest.sha256
report/task1_Hanh/downstream_qa.json
report/task1_Hanh/repro_check.json
report/step1_3_eda/EDA_REPORT.md
report/step1_3_eda/eda_summary.json
notebooks/step1_3_eda.ipynb
```

Các ảnh PNG trong `report/step1_3_eda/` cũng nên commit nếu nhóm muốn giữ biểu
đồ hiển thị trực tiếp trong báo cáo.

Không commit các file sau lên Git:

- `data/raw/2019-Oct.csv`.
- `data/processed/*.parquet`.
- `data/clustering/*.parquet`, `data/rules/*.parquet`, `data/recs/*.parquet`.
- File model `.pkl` và thư mục `.venv/`.

Các file lớn đã được chặn bởi `.gitignore`.

## 2. Bốn file Parquet cần gửi riêng cho nhóm

Gửi qua Drive, OneDrive, GitHub Release hoặc một kho artifact riêng:

```text
data/processed/products_meta.parquet
data/processed/users_features.parquet
data/processed/sessions_baskets.parquet
data/processed/interactions_split.parquet
```

Nếu cần dùng rule Bot/Crawler hoặc audit, gửi thêm:

```text
data/processed/events_normalized.parquet
```

File normalized lớn hơn nhiều và chỉ cần gửi khi thành viên cần tái kiểm tra
rule hoặc chạy lại toàn bộ pipeline.

## 3. Người nhận cần đặt file ở đâu

Sau khi clone/pull repository, đặt bốn file vào đúng thư mục:

```text
eCom-data-mining/
└── data/
    └── processed/
        ├── products_meta.parquet
        ├── users_features.parquet
        ├── sessions_baskets.parquet
        └── interactions_split.parquet
```

Nếu nhận cả normalized Parquet, đặt thêm:

```text
data/processed/events_normalized.parquet
```

Sau khi copy bốn file, đối chiếu SHA-256 với
`report/task1_Hanh/processed_manifest.sha256`:

```powershell
Get-FileHash data/processed/products_meta.parquet -Algorithm SHA256
Get-FileHash data/processed/users_features.parquet -Algorithm SHA256
Get-FileHash data/processed/sessions_baskets.parquet -Algorithm SHA256
Get-FileHash data/processed/interactions_split.parquet -Algorithm SHA256
```

## 4. Cách kiểm tra sau khi nhận

Từ thư mục gốc repository:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python scripts/verify_schema.py --stage processed
python scripts/verify_step1_3.py
python scripts/qa_downstream.py
python scripts/repro_check.py
```

Kết quả mong đợi:

```text
Data Contract: PASS
verify_step1_3: "ok": true
repro_check: "ok": true
```

`qa_downstream.py` sẽ báo `warning` nếu các file Step 4/6 chưa được bàn giao.
Khi đã có `user_clusters.parquet` và `candidates_val_test.parquet`, chạy thêm:

```powershell
python scripts/qa_downstream.py --require-downstream
python scripts/repro_check.py --require-downstream
```

Khi đó QA sẽ kiểm tra cả việc các feature LightGBM không thay đổi khi
`target_future` được truyền vào; `target_future` chỉ được phép tạo nhãn
`is_hit`, không được trở thành feature.

## 5. Nếu cần tái tạo dữ liệu từ raw

Raw CSV không bị sửa. Chạy lần lượt:

```powershell
python scripts/normalize_raw.py
python scripts/build_step1_3.py --max-users 80000 --seed 42 --overwrite
python scripts/verify_schema.py --stage processed
python scripts/verify_step1_3.py
python scripts/eda_step1_3.py
```

Lệnh build phải chạy từ thư mục gốc để các đường dẫn tương đối trong contract
được giữ nguyên.

## 6. Nội dung bàn giao hiện tại

- Rule Bot/Crawler: `100` event hợp lệ/User và trung bình `50` event trên mỗi
  `user_session` gốc.
- User bị cờ không xuất hiện trong bốn bảng mô hình.
- User ít event vẫn được giữ để đánh giá cold-start.
- Rare/Unseen Item vẫn được giữ trong `target_future`.
- Val/Test features chỉ dùng `observed_history`.
