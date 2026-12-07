"""
01_load_clean.py
Membaca data mentah, membersihkan kolom harga, mem-parsing tanggal, lalu
menghitung penjualan (sales) dan laba (profit) per pesanan.

Keluaran: data/sales_clean.csv
"""
import pandas as pd

from config import CLEAN_CSV, RAW_CSV, TAB_DIR

DATE_COLS = ["ProcuredDate", "OrderDate", "ShipDate", "DeliveryDate"]


def to_number(series: pd.Series) -> pd.Series:
    """Mengubah teks seperti "1,001.18" menjadi angka 1001.18."""
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False).str.strip())


def main():
    # encoding utf-8-sig: file mentah diawali BOM, tanpa ini nama kolom
    # pertama terbaca sebagai "﻿OrderNumber"
    df = pd.read_csv(RAW_CSV, encoding="utf-8-sig")
    print(f"Data mentah: {df.shape[0]} baris x {df.shape[1]} kolom")

    # --- Cek kualitas data dasar ---
    n_missing = int(df.isna().sum().sum())
    n_dup = int(df.duplicated().sum())
    n_dup_order = int(df["OrderNumber"].duplicated().sum())
    print(f"Nilai kosong: {n_missing} | baris duplikat: {n_dup} | OrderNumber duplikat: {n_dup_order}")

    # --- Harga: teks dengan koma ribuan -> angka ---
    for col in ["Unit Cost", "Unit Price"]:
        df[col] = to_number(df[col])

    # --- Tanggal format d/m/yy (contoh 31/5/18) ---
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%y")

    # --- Variabel turunan ---
    # Penjualan bersih per pesanan setelah diskon
    df["Sales"] = df["Order Quantity"] * df["Unit Price"] * (1 - df["Discount Applied"])
    # Laba = penjualan - total biaya pokok
    df["Profit"] = df["Sales"] - df["Order Quantity"] * df["Unit Cost"]

    # Lead time (hari) untuk fitur Operations
    df["days_procure_to_order"] = (df["OrderDate"] - df["ProcuredDate"]).dt.days
    df["days_order_to_ship"] = (df["ShipDate"] - df["OrderDate"]).dt.days
    df["days_ship_to_deliver"] = (df["DeliveryDate"] - df["ShipDate"]).dt.days

    # Sanity check: urutan tanggal harus logis
    bad = (df[["days_procure_to_order", "days_order_to_ship", "days_ship_to_deliver"]] < 0).sum()
    print("Jumlah lead time negatif (harus 0):", bad.to_dict())

    df = df.sort_values(["OrderDate", "OrderNumber"]).reset_index(drop=True)
    df.to_csv(CLEAN_CSV, index=False)

    quality = pd.DataFrame({
        "pemeriksaan": ["jumlah_baris", "jumlah_kolom_mentah", "nilai_kosong", "baris_duplikat",
                        "ordernumber_duplikat", "orderdate_min", "orderdate_max"],
        "nilai": [len(df), 16, n_missing, n_dup, n_dup_order,
                  df["OrderDate"].min().date(), df["OrderDate"].max().date()],
    })
    quality.to_csv(TAB_DIR / "01_data_quality.csv", index=False)
    print(quality.to_string(index=False))
    print(f"Disimpan: {CLEAN_CSV}")


if __name__ == "__main__":
    main()
