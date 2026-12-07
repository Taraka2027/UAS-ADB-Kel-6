"""
run_all.py
Menjalankan seluruh pipeline secara berurutan (01 -> 06).
Pemakaian (dari folder proyek):  python src/run_all.py
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["01_load_clean.py", "02_eda.py", "03_features.py", "04_model.py", "05_shap.py",
         "06_report_tables.py"]

for step in STEPS:
    print(f"\n{'=' * 70}\n>> {step}\n{'=' * 70}", flush=True)
    result = subprocess.run([sys.executable, step], cwd=SRC)
    if result.returncode != 0:
        sys.exit(f"Gagal di {step} (exit code {result.returncode})")
print("\nPipeline selesai. Lihat outputs/ringkasan_hasil.md")
