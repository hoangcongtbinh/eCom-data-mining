# eCom-data-mining: Khai phá hành vi mua sắm eCommerce & Hệ khuyến nghị Hybrid theo cụm khách hàng

Dự án môn học **Khai phá và Phân tích Dữ liệu** — Phân tích hành vi mua sắm trực tuyến và xây dựng Hệ thống Khuyến nghị Đa tầng (Hybrid Recommender System) trên bộ dữ liệu eCommerce REES46 (`2019-Oct.csv`).

---

## Tài liệu Dự án

- [Kế hoạch Dự án & Phân công Công việc (Project Plan)](docs/project_plan.md): Lộ trình 5 tuần, phân rã công việc cho 5 thành viên, trọng số đóng góp và các mốc chuyển pha.
- [Data Contract & Schema Specification](docs/DATA_CONTRACT.md): Quy chuẩn 100% schema, định dạng Parquet, quy ước kiểu dữ liệu và cam kết phòng chống Data Leakage.

---

## Cấu trúc Thư mục

```text
ecom-data-mining/
├── app/                  # Mã nguồn ứng dụng web demo Streamlit (Step 7)
├── data/                 # Thư mục dữ liệu (không commit các file data lớn lên git)
│   ├── raw/              # Chứa file 2019-Oct.csv gốc (5.67 GB)
│   ├── processed/        # 4 file Parquet sạch sau ETL & chống Leakage (Step 1-3)
│   ├── clustering/       # user_clusters.parquet (Step 4)
│   ├── rules/            # rules_by_cluster.parquet & seq_patterns (Step 5)
│   └── recs/             # candidates, recs_output & eval_metrics (Step 6)
├── docs/                 # Tài liệu quy chuẩn kỹ thuật & kế hoạch
│   ├── DATA_CONTRACT.md
│   └── project_plan.md
├── notebooks/            # Jupyter Notebooks phục vụ EDA và thử nghiệm mô hình
├── report/               # Mã nguồn báo cáo LaTeX, slide thuyết trình và hình ảnh
├── scripts/              # Script hỗ trợ (download data, kiểm tra schema)
├── src/                  # Mã nguồn Python tái sử dụng (evaluate.py, rule_scorer.py,...)
├── .gitignore            # Cấu hình bỏ qua file tạm, môi trường ảo và dữ liệu lớn
├── README.md             # Tài liệu giới thiệu tổng quan dự án
└── requirements.txt      # Danh sách thư viện phụ thuộc của dự án
```

---

## Cài đặt Môi trường

```bash
# Khởi tạo môi trường ảo
python -m venv venv
source venv/bin/activate  # Trên Linux/macOS
# hoặc: .\venv\Scripts\activate  # Trên Windows

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

## Chạy và kiểm tra pipeline TV1

Chi tiết bàn giao nằm trong [TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md). Từ thư
mục gốc project, chạy:

```powershell
python scripts/normalize_raw.py
python scripts/build_step1_3.py --max-users 80000 --seed 42 --overwrite
python scripts/verify_schema.py --stage processed
python scripts/verify_step1_3.py
python scripts/qa_downstream.py
python scripts/repro_check.py
```

Bốn file Parquet trong `data/processed/` là artifact lớn và không commit lên
Git; gửi riêng qua kho dữ liệu của nhóm. Quy tắc schema và chống leakage xem
trong [DATA_CONTRACT.md](docs/DATA_CONTRACT.md).
