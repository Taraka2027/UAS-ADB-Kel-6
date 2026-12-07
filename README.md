# Prediktabilitas Penjualan antar Sales Channel (Hybrid Holt-Winters–XGBoost + SHAP)

Tugas UAS mata kuliah **Analisis Data Bisnis** — S1 Sistem Informasi, Universitas Airlangga (Kelompok 6).
Topik: *Sales Channel Analytics*. Data: [US Regional Sales Data (Kaggle)](https://www.kaggle.com/datasets/talhabu/us-regional-sales-data).

## Ringkasan

Repositori ini memuat kode dan hasil untuk memprediksi **penjualan mingguan** (USD) pada empat *sales channel*
(In-Store, Online, Distributor, Wholesale) dengan:

- **Hybrid**: Holt-Winters (level + tren; musiman hanya jika lolos uji ACF dan AICc) lalu XGBoost memprediksi residualnya
  dari fitur *Customer Purchase*, *Promotion*, dan *Operations* (semua di-*lag*), lima spesifikasi S1–S5.
- **Pembanding**: XGBoost murni, Holt-Winters murni, ARIMA(1,0,1), naif (minggu lalu), dan rata-rata data latih.
- **Evaluasi**: RMSE, NRMSE, R², MAPE; uji Diebold–Mariano; sensitivitas (tanpa minggu 136, *multi-step*);
  *rolling-origin* 3 lipatan; SHAP pada komponen residual.

Data: 7.991 pesanan (31 Mei 2018 – 30 Desember 2020), diagregasi menjadi 136 minggu per channel.
Latih = minggu 1–102, uji = minggu 103–136 (34 minggu).

**Temuan utama:** penjualan mingguan per channel hampir tidak dapat diprediksi dari riwayatnya (R² di sekitar nol atau negatif).
Model hybrid tidak lebih baik daripada pembanding; ARIMA(1,0,1) paling konsisten pada analisis *rolling-origin*.
Rincian lengkap ada di laporan.

## Struktur

```
src/
  hybrid_config.py, config.py   konfigurasi
  hybrid_data.py                panel mingguan 136 minggu, fitur lag, cek kebocoran
  hybrid_models.py              deteksi musiman, Holt-Winters, ARIMA, model residual XGBoost
  xgb_wrapper.py                XGBoost dengan early stopping
  run_hybrid.py                 alur utama (latih, evaluasi, DM, SHAP, tabel, gambar)
  run_robustness.py             pembanding naif/rata-rata + rolling-origin 3 lipatan
  plot_style.py                 gaya grafik
  01_load_clean.py ... 06_report_tables.py, run_all.py
                                alur awal (134 minggu); tidak dipakai untuk angka laporan
outputs_hybrid/
  tables/    metrik, uji Diebold–Mariano, SHAP, cek anti-kebocoran, robustness_*.csv
  figures/   h01–h06
  models/    model hasil latih (.joblib)
  README_hybrid.md
requirements.txt
```

## Cara menjalankan

1. Pasang pustaka:
   ```bash
   pip install -r requirements.txt
   ```
2. Unduh dataset dari Kaggle (tautan di atas) dan simpan sebagai `data/US_Regional_Sales_Data.csv`.
   Dataset tidak disertakan di repositori ini.
3. Jalankan alur utama:
   ```bash
   python -m src.run_hybrid
   ```
4. Jalankan analisis ketahanan (sekitar 3 menit):
   ```bash
   python -m src.run_robustness
   ```

Jika di Windows muncul galat *heap corruption* / `TerminatedWorkerError` dari joblib, jalankan secara sekuensial:

```powershell
$env:LOKY_MAX_CPU_COUNT = "1"; python -m src.run_robustness
```

Penalaan memakai biji acak tetap; hasil lipatan 3 pada `run_robustness` identik dengan hasil utama (`metrics_all.csv`).

## Keluaran utama

| File | Isi |
|---|---|
| `outputs_hybrid/tables/metrics_all.csv` | RMSE, NRMSE, R², MAPE seluruh model (one-step dan multi-step) |
| `outputs_hybrid/tables/diebold_mariano.csv` | Uji Diebold–Mariano pada data uji |
| `outputs_hybrid/tables/metrics_tanpa_minggu136.csv` | Sensitivitas tanpa minggu 136 yang parsial |
| `outputs_hybrid/tables/shap_hybrid_S5_mean_abs.csv` | Rata-rata \|SHAP\| per fitur (Hybrid S5) |
| `outputs_hybrid/tables/anti_leak_checks.csv` | 25 pemeriksaan anti-kebocoran data |
| `outputs_hybrid/tables/robustness_*.csv` | Hasil *rolling-origin* 3 lipatan, uji DM per lipatan |
| `outputs_hybrid/figures/h01`–`h06` | Gambar hasil |

## Catatan

- Hasil SHAP menjelaskan perilaku model pada komponen residual, **bukan** hubungan sebab-akibat.
- Minggu pertama (4 hari) dan terakhir (3 hari) bersifat parsial; pengaruhnya diuji pada analisis sensitivitas.
- Deskripsi halaman Kaggle (17.992 baris, 15 kolom) berbeda dari berkas yang dianalisis (7.991 baris, 16 kolom).

## Anggota Kelompok 6

Datok Radja Mulya (187231110), Muhammad Herjuna Taraka (187231042),
Sebastian Rafael Bevan (187231089), Raesutha Arya C (187231104).
