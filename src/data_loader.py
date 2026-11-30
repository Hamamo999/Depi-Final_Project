import os
import json
import zipfile
import hashlib
import urllib.request
from datetime import datetime
import pandas as pd

# إعدادات المسارات ومصدر البيانات الرسمي
RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
RAW_CSV_PATH = os.path.join(RAW_DIR, "concrete_data.csv")
METADATA_PATH = os.path.join(RAW_DIR, "dataset_metadata.json")

DATASET_PAGE_URL = "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength"
DIRECT_ZIP_URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"

CLEAN_COLUMNS = [
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
    "compressive_strength",
]


def calculate_file_hash(filepath: str) -> str:
    """حساب بصمة SHA-256 للملف لضمان تطابق نسخة البيانات عند جميع أعضاء الفريق."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def download_and_verify_data() -> pd.DataFrame:
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # 1. التحميل التلقائي من UCI لو الملف مش موجود محلياً
    if not os.path.exists(RAW_CSV_PATH):
        zip_path = os.path.join(RAW_DIR, "concrete_data.zip")
        print(f"Downloading dataset from {DIRECT_ZIP_URL}...")
        urllib.request.urlretrieve(DIRECT_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(RAW_DIR)
        os.remove(zip_path)

    # 2. قراءة الملف وتوحيد أسماء الأعمدة
    df = pd.read_csv(RAW_CSV_PATH)
    if list(df.columns) != CLEAN_COLUMNS:
        df.columns = CLEAN_COLUMNS
        df.to_csv(RAW_CSV_PATH, index=False)

    # 3. التأكد من سلامة البيانات
    if df.empty or df.shape != (1030, 9):
        raise ValueError(f"Data verification failed! Expected (1030, 9), got {df.shape}")

    # 4. تسجيل مصدر البيانات وتاريخ التحميل وبصمة الملف تلقائياً
    metadata = {
        "dataset_name": "Concrete Compressive Strength (UCI ID: 165)",
        "problem_type": "Regression",
        "target_column": "compressive_strength",
        "source_page": DATASET_PAGE_URL,
        "direct_download_url": DIRECT_ZIP_URL,
        "file_path": RAW_CSV_PATH,
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "columns": CLEAN_COLUMNS,
        "sha256_hash": calculate_file_hash(RAW_CSV_PATH),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"[SUCCESS] Data verified! Shape: {df.shape}")
    print(f"[SUCCESS] Metadata saved at: {METADATA_PATH}")
    return df


def load_raw_data() -> pd.DataFrame:
    """الدالة الموحدة التي يستدعيها الـ Data Analyst لتحميل البيانات الخام."""
    if not os.path.exists(RAW_CSV_PATH):
        return download_and_verify_data()
    return pd.read_csv(RAW_CSV_PATH)


if __name__ == "__main__":
    download_and_verify_data()