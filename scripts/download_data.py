"""
Script: scripts/download_data.py
Muc dich: Chi tai duy nhat file '2019-Oct.csv' tu Kaggle ve thu muc data/raw/
URL: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store?select=2019-Oct.csv
"""

import sys
import shutil
import argparse
import subprocess
from pathlib import Path

DATASET_SLUG = "mkechinov/ecommerce-behavior-data-from-multi-category-store"
TARGET_FILE = "2019-Oct.csv"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TARGET_PATH = RAW_DIR / TARGET_FILE


def check_existing() -> bool:
    if TARGET_PATH.exists() and TARGET_PATH.stat().st_size > 0:
        size_gb = TARGET_PATH.stat().st_size / (1024 ** 3)
        print(f"[OK] File da ton tai: {TARGET_PATH} ({size_gb:.2f} GB)")
        return True
    return False


def download_data(force: bool = False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(f"Chi tai duy nhat: {TARGET_FILE} (bo qua cac file khac)")
    print(f"Dataset: {DATASET_SLUG}")
    print(f"Thu muc luu: {TARGET_PATH}")
    print("=" * 65)

    # 1. Tai bang kagglehub voi chi dinh ro file '2019-Oct.csv'
    try:
        import kagglehub
    except ImportError:
        print("[INFO] Chua cai dat 'kagglehub'. Dang tien hanh cai dat...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kagglehub"])
        import kagglehub

    try:
        print(f"[INFO] Dang tai file '{TARGET_FILE}' qua kagglehub...")
        downloaded = kagglehub.dataset_download(
            DATASET_SLUG,
            path=TARGET_FILE,
            force_download=force
        )
        downloaded_path = Path(downloaded)

        if downloaded_path.is_file():
            source_file = downloaded_path
        else:
            source_file = downloaded_path / TARGET_FILE

        if source_file.exists():
            if source_file.resolve() != TARGET_PATH.resolve():
                print(f"[INFO] Dang sao chep file vao {TARGET_PATH}...")
                shutil.copy2(source_file, TARGET_PATH)
            size_gb = TARGET_PATH.stat().st_size / (1024 ** 3)
            print(f"[OK] Hoan tat. File da luu tai: {TARGET_PATH} ({size_gb:.2f} GB)")
            return
        else:
            print(f"[WARN] File {TARGET_FILE} khong tim thay tai: {downloaded_path}")
    except Exception as e:
        print(f"[WARN] Tai qua kagglehub that bai ({e}), chuyen sang Kaggle CLI...")

    # 2. Phuong thuc du phong: Kaggle CLI voi co -f 2019-Oct.csv
    try:
        print(f"[INFO] Thu tai bang Kaggle CLI: kaggle datasets download -f {TARGET_FILE}...")
        cmd = [
            "kaggle", "datasets", "download",
            "-d", DATASET_SLUG,
            "-f", TARGET_FILE,
            "-p", str(RAW_DIR),
            "--unzip"
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0 and TARGET_PATH.exists():
            size_gb = TARGET_PATH.stat().st_size / (1024 ** 3)
            print(f"[OK] Tai thanh cong qua Kaggle CLI: {TARGET_PATH} ({size_gb:.2f} GB)")
            return
    except Exception as e:
        print(f"[ERROR] Kaggle CLI that bai: {e}")

    # 3. Huong dan neu chua cau hinh token
    print("\n" + "=" * 65)
    print("[ERROR] Khong the tai tu dong. Vui long kiem tra:")
    print("1. Da dat token Kaggle 'kaggle.json' tai ~/.kaggle/kaggle.json")
    print(f"2. Hoac tai thu cong file '{TARGET_FILE}' tu web va luu vao:")
    print(f"   {TARGET_PATH}")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description=f"Tai duy nhat file {TARGET_FILE} ve data/raw/")
    parser.add_argument("--force", action="store_true", help="Bat buoc tai lai du file da ton tai")
    args = parser.parse_args()

    if not args.force and check_existing():
        print("Bo qua tai du lieu. Dung co '--force' neu muon tai lai.")
        return

    download_data(force=args.force)


if __name__ == "__main__":
    main()
