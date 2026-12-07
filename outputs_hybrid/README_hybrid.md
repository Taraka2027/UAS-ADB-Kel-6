# Model Hybrid Holt-Winters-XGBoost — Sales Channel Analytics

*File ini dibuat otomatis oleh `src/run_hybrid.py`. Semua angka berasal dari run tersebut
(lihat `outputs_hybrid/tables/`). Hasil pipeline lama di `outputs/` tidak diubah.*

## 1. Cara menjalankan ulang

Dari folder proyek (venv yang sama dengan pipeline lama, lihat `requirements.txt`):

```bash
.venv/Scripts/python -m src.run_hybrid
```

Modul: `src/hybrid_config.py` (pengaturan), `src/hybrid_data.py` (panel & fitur, memakai ulang
`01_load_clean.py` dan `aggregate_by()` dari `03_features.py`), `src/hybrid_models.py`
(Holt-Winters, ARIMA, XGBoost residual, uji Diebold-Mariano; memakai ulang `XGBEarlyStop` dan
`metrics()`), `src/run_hybrid.py` (alur utama). `random_state = 42`.

## 2. Ringkasan metode

- **Data & pembagian waktu**: minggu kalender Senin-Minggu, 136 minggu per channel.
  Latih = minggu 1-102 (2018-05-28/2018-06-03 s.d. 2020-05-04/2020-05-10); uji = minggu 103-136 (2020-05-11/2020-05-17 s.d. 2020-12-28/2021-01-03). Data uji hanya dipakai untuk evaluasi akhir.
- **Fitur** (semua dari minggu t-1 atau lebih awal untuk memprediksi minggu t):
  Lag (t-1, t-2, t-4); Customer Purchase (pelanggan unik, jumlah pesanan, total kuantitas,
  `avg_qty_per_order`, produk unik, toko unik, harga satuan rata-rata); Promotion (rata-rata
  diskon, porsi pesanan dengan diskon > median latih = 0.075);
  Operations (hari order→ship, ship→delivery, procured→order, gudang aktif, tim sales aktif).
  `avg_qty_per_order` = rata-rata kuantitas per pesanan, **bukan** jumlah item keranjang
  (1 baris = 1 pesanan = 1 produk).
- **Hybrid**: (a) Holt-Winters aditif (level + tren; musiman hanya jika terdeteksi) dilatih pada
  minggu latih; (b) residual = aktual − prediksi HW; (c) XGBoost memprediksi residual dari lag
  residual (t-1, t-2, t-4) + kelompok fitur sesuai spesifikasi; (d) prediksi = HW + residual.
- **Spesifikasi** (S3 & S4 tidak kumulatif): S1 Lag; S2 Lag + Customer Purchase; S3 Lag +
  Promotion; S4 Lag + Operations; S5 Full Model. "Lag" = lag residual (hybrid) atau lag
  penjualan (XGBoost murni).
- **Pembanding**: XGBoost murni S1-S5 (target penjualan), Holt-Winters murni, ARIMA(1, 0, 1).
- **Tuning** (data latih saja): RandomizedSearchCV 20 kandidat, TimeSeriesSplit 3-fold, skor
  MAPE; learning_rate {0.01, 0.05, 0.1}, max_depth {3, 5, 7}, reg_alpha {0, 0.1, 1},
  reg_lambda {1, 5, 10}; n_estimators = 500 + early stopping 30 dengan 20% akhir data latih
  (fold) sebagai validasi. Baris latih XGBoost = 98 minggu (minggu awal tanpa lag-4 dibuang).
- **Evaluasi**: RMSE, NRMSE (RMSE / rata-rata penjualan uji), R2, MAPE; uji Diebold-Mariano
  (loss kuadrat, h = 1, koreksi Harvey-Leybourne-Newbold, distribusi t dengan n-1 df).

## 3. Keputusan desain

1. **Protokol uji one-step-ahead.** Parameter Holt-Winters dan ARIMA(1, 0, 1) diestimasi sekali
   pada minggu 1-102 lalu dibekukan. Untuk tiap minggu uji t, state diperbarui dengan
   penjualan aktual s.d. t-1 (HW: model dibangun ulang dengan state awal & parameter latih,
   `optimized=False`; ARIMA: `results.append(..., refit=False)`), lalu memprediksi t. Residual
   minggu t-1 di data uji = aktual(t-1) − prediksi HW(t-1) yang sudah tersedia saat itu. HW murni
   dan ARIMA diperlakukan identik. **Sensitivitas**: versi multi-step statis (fit sekali,
   ramalan 34 minggu sekaligus) untuk HW murni dan ARIMA (Tabel 4.3).
2. **Deteksi musiman.** Periode 52 tidak dipakai (102 minggu < 2 siklus). Kandidat
   [4, 13, 26] (semuanya ≥ 2 siklus penuh). Musiman dipakai hanya jika (i) ACF deret latih
   yang sudah dibuang tren linearnya pada lag = periode > 1,96/√n, **dan** (ii) AICc HW dengan
   musiman < AICc HW tren saja. Bila lebih dari satu lolos, dipilih AICc terkecil.
3. **Skor MAPE untuk hybrid** dihitung pada skala penjualan (HW + prediksi residual), bukan
   pada residual: MAPE residual tidak stabil karena residual bisa mendekati nol. XGBoost tetap
   dilatih pada residual (lihat `ResidualXGB`).
4. **Anti-bocor** (semua berupa `assert`, hasilnya di `tables/anti_leak_checks.csv`): fitur =
   kolom dasar `.shift(k)` dengan k ≥ 1; HW/ARIMA dilatih hanya pada 102 minggu; fitted latih HW
   one-step identik dengan fit latih; uji perturbasi (aktual setelah minggu k diubah ekstrem →
   prediksi s.d. minggu k tidak berubah); baris fit/tuning XGBoost hanya minggu latih; median
   diskon dari pesanan latih saja; **tidak ada scaling** (XGBoost tidak memerlukannya).

## 4. Hasil

### 4.1 Keputusan musiman per channel
- In-Store: tanpa musiman (level + tren)
- Online: tanpa musiman (level + tren)
- Distributor: tanpa musiman (level + tren)
- Wholesale: tanpa musiman (level + tren)

| channel     |   periode |   siklus_penuh_latih |   acf_detrended |   batas_acf | lolos_acf   |   aicc_tren_saja |   aicc_dengan_musiman | lolos_aicc   | lolos_keduanya   |
|:------------|----------:|---------------------:|----------------:|------------:|:------------|-----------------:|----------------------:|:-------------|:-----------------|
| In-Store    |         4 |                   25 |          -0.078 |       0.194 | False       |         2251.309 |              2262.496 | False        | False            |
| In-Store    |        13 |                    7 |          -0.088 |       0.194 | False       |         2251.309 |              2283.292 | False        | False            |
| In-Store    |        26 |                    3 |          -0.157 |       0.194 | False       |         2251.309 |              2335.661 | False        | False            |
| Online      |         4 |                   25 |          -0.137 |       0.194 | False       |         2226.492 |              2244.616 | False        | False            |
| Online      |        13 |                    7 |           0.048 |       0.194 | False       |         2226.492 |              2255.279 | False        | False            |
| Online      |        26 |                    3 |          -0.113 |       0.194 | False       |         2226.492 |              2296.921 | False        | False            |
| Distributor |         4 |                   25 |          -0.093 |       0.194 | False       |         2200.346 |              2210.394 | False        | False            |
| Distributor |        13 |                    7 |           0.003 |       0.194 | False       |         2200.346 |              2236.458 | False        | False            |
| Distributor |        26 |                    3 |           0.037 |       0.194 | False       |         2200.346 |              2278.522 | False        | False            |
| Wholesale   |         4 |                   25 |           0.013 |       0.194 | False       |         2111.837 |              2121.030 | False        | False            |
| Wholesale   |        13 |                    7 |          -0.055 |       0.194 | False       |         2111.837 |              2137.275 | False        | False            |
| Wholesale   |        26 |                    3 |          -0.060 |       0.194 | False       |         2111.837 |              2183.154 | False        | False            |

### 4.2 Metrik data uji (one-step-ahead, 34 minggu)

| channel     | model_spesifikasi   |   RMSE |   NRMSE |      R2 |   MAPE |
|:------------|:--------------------|-------:|--------:|--------:|-------:|
| In-Store    | Hybrid S1           | 51,821 |  0.2507 | -0.0745 | 0.2554 |
| In-Store    | XGB murni S1        | 54,197 |  0.2622 | -0.1753 | 0.2666 |
| In-Store    | Hybrid S2           | 61,401 |  0.2970 | -0.5084 | 0.3091 |
| In-Store    | XGB murni S2        | 54,328 |  0.2628 | -0.1810 | 0.2677 |
| In-Store    | Hybrid S3           | 51,740 |  0.2503 | -0.0711 | 0.2564 |
| In-Store    | XGB murni S3        | 54,043 |  0.2614 | -0.1686 | 0.2670 |
| In-Store    | Hybrid S4           | 46,983 |  0.2273 |  0.1168 | 0.2251 |
| In-Store    | XGB murni S4        | 54,216 |  0.2623 | -0.1761 | 0.2665 |
| In-Store    | Hybrid S5           | 51,351 |  0.2484 | -0.0551 | 0.2535 |
| In-Store    | XGB murni S5        | 53,745 |  0.2600 | -0.1557 | 0.2622 |
| In-Store    | Holt-Winters murni  | 50,944 |  0.2465 | -0.0384 | 0.2492 |
| In-Store    | ARIMA(1, 0, 1)      | 52,046 |  0.2518 | -0.0838 | 0.2539 |
| Online      | Hybrid S1           | 47,990 |  0.2994 | -0.0018 | 0.2965 |
| Online      | XGB murni S1        | 47,934 |  0.2991 |  0.0005 | 0.2995 |
| Online      | Hybrid S2           | 49,875 |  0.3112 | -0.0821 | 0.2959 |
| Online      | XGB murni S2        | 48,877 |  0.3050 | -0.0392 | 0.2946 |
| Online      | Hybrid S3           | 48,037 |  0.2997 | -0.0038 | 0.2941 |
| Online      | XGB murni S3        | 47,925 |  0.2990 |  0.0009 | 0.2990 |
| Online      | Hybrid S4           | 48,080 |  0.3000 | -0.0056 | 0.2941 |
| Online      | XGB murni S4        | 48,440 |  0.3023 | -0.0207 | 0.2973 |
| Online      | Hybrid S5           | 48,088 |  0.3001 | -0.0059 | 0.2935 |
| Online      | XGB murni S5        | 47,973 |  0.2993 | -0.0011 | 0.2992 |
| Online      | Holt-Winters murni  | 47,974 |  0.2993 | -0.0011 | 0.2973 |
| Online      | ARIMA(1, 0, 1)      | 44,438 |  0.2773 |  0.1410 | 0.2785 |
| Distributor | Hybrid S1           | 52,423 |  0.5233 | -0.0608 | 0.7417 |
| Distributor | XGB murni S1        | 50,982 |  0.5090 | -0.0033 | 0.6809 |
| Distributor | Hybrid S2           | 56,487 |  0.5639 | -0.2317 | 0.8157 |
| Distributor | XGB murni S2        | 51,058 |  0.5097 | -0.0063 | 0.6853 |
| Distributor | Hybrid S3           | 52,845 |  0.5276 | -0.0780 | 0.7836 |
| Distributor | XGB murni S3        | 51,008 |  0.5092 | -0.0043 | 0.6846 |
| Distributor | Hybrid S4           | 52,333 |  0.5224 | -0.0571 | 0.7821 |
| Distributor | XGB murni S4        | 51,081 |  0.5099 | -0.0072 | 0.6867 |
| Distributor | Hybrid S5           | 56,663 |  0.5657 | -0.2394 | 0.8621 |
| Distributor | XGB murni S5        | 51,668 |  0.5158 | -0.0305 | 0.6986 |
| Distributor | Holt-Winters murni  | 52,655 |  0.5257 | -0.0702 | 0.7693 |
| Distributor | ARIMA(1, 0, 1)      | 50,064 |  0.4998 |  0.0325 | 0.6724 |
| Wholesale   | Hybrid S1           | 35,540 |  0.5732 | -0.1651 | 0.6366 |
| Wholesale   | XGB murni S1        | 32,864 |  0.5300 |  0.0037 | 0.6002 |
| Wholesale   | Hybrid S2           | 34,114 |  0.5502 | -0.0735 | 0.5814 |
| Wholesale   | XGB murni S2        | 32,675 |  0.5270 |  0.0151 | 0.5849 |
| Wholesale   | Hybrid S3           | 38,482 |  0.6206 | -0.3661 | 0.7114 |
| Wholesale   | XGB murni S3        | 34,073 |  0.5495 | -0.0710 | 0.6052 |
| Wholesale   | Hybrid S4           | 35,448 |  0.5717 | -0.1591 | 0.6182 |
| Wholesale   | XGB murni S4        | 33,035 |  0.5328 | -0.0067 | 0.5873 |
| Wholesale   | Hybrid S5           | 34,439 |  0.5554 | -0.0941 | 0.5912 |
| Wholesale   | XGB murni S5        | 33,017 |  0.5325 | -0.0056 | 0.5841 |
| Wholesale   | Holt-Winters murni  | 34,125 |  0.5504 | -0.0742 | 0.5822 |
| Wholesale   | ARIMA(1, 0, 1)      | 34,122 |  0.5503 | -0.0740 | 0.5975 |

### 4.3 Sensitivitas: multi-step statis (HW murni & ARIMA)

| channel     | model              |   RMSE |   NRMSE |      R2 |   MAPE |
|:------------|:-------------------|-------:|--------:|--------:|-------:|
| In-Store    | Holt-Winters murni | 56,594 |  0.2738 | -0.2815 | 0.2785 |
| In-Store    | ARIMA(1, 0, 1)     | 53,703 |  0.2598 | -0.1539 | 0.2629 |
| Online      | Holt-Winters murni | 47,974 |  0.2993 | -0.0011 | 0.2973 |
| Online      | ARIMA(1, 0, 1)     | 47,917 |  0.2990 |  0.0012 | 0.2994 |
| Distributor | Holt-Winters murni | 51,650 |  0.5156 | -0.0297 | 0.7494 |
| Distributor | ARIMA(1, 0, 1)     | 51,081 |  0.5099 | -0.0072 | 0.6828 |
| Wholesale   | Holt-Winters murni | 32,605 |  0.5258 |  0.0194 | 0.5328 |
| Wholesale   | ARIMA(1, 0, 1)     | 33,117 |  0.5341 | -0.0117 | 0.5840 |

### 4.4 Sensitivitas: tanpa minggu 136 (parsial, 3 hari)

| channel     | model                         |   RMSE |   NRMSE |      R2 |   MAPE |
|:------------|:------------------------------|-------:|--------:|--------:|-------:|
| In-Store    | Hybrid S1                     | 46,260 |  0.2193 | -0.0954 | 0.1968 |
| In-Store    | XGB murni S1                  | 47,388 |  0.2246 | -0.1495 | 0.2006 |
| In-Store    | Hybrid S2                     | 51,705 |  0.2451 | -0.3684 | 0.2262 |
| In-Store    | XGB murni S2                  | 47,116 |  0.2233 | -0.1363 | 0.1998 |
| In-Store    | Hybrid S3                     | 46,295 |  0.2194 | -0.0970 | 0.1984 |
| In-Store    | XGB murni S3                  | 46,672 |  0.2212 | -0.1150 | 0.1986 |
| In-Store    | Hybrid S4                     | 42,861 |  0.2032 |  0.0597 | 0.1764 |
| In-Store    | XGB murni S4                  | 47,250 |  0.2240 | -0.1428 | 0.1998 |
| In-Store    | Hybrid S5                     | 45,888 |  0.2175 | -0.0779 | 0.1956 |
| In-Store    | XGB murni S5                  | 46,808 |  0.2219 | -0.1215 | 0.1959 |
| In-Store    | Holt-Winters murni            | 45,452 |  0.2154 | -0.0574 | 0.1913 |
| In-Store    | ARIMA(1, 0, 1)                | 45,875 |  0.2174 | -0.0772 | 0.1921 |
| In-Store    | Holt-Winters murni multi-step | 49,285 |  0.2336 | -0.2433 | 0.2087 |
| In-Store    | ARIMA(1, 0, 1) multi-step     | 46,796 |  0.2218 | -0.1209 | 0.1967 |
| Online      | Hybrid S1                     | 48,176 |  0.2981 | -0.0055 | 0.2947 |
| Online      | XGB murni S1                  | 48,068 |  0.2975 | -0.0010 | 0.2973 |
| Online      | Hybrid S2                     | 50,181 |  0.3105 | -0.0909 | 0.2948 |
| Online      | XGB murni S2                  | 48,728 |  0.3015 | -0.0287 | 0.2895 |
| Online      | Hybrid S3                     | 48,269 |  0.2987 | -0.0094 | 0.2927 |
| Online      | XGB murni S3                  | 48,057 |  0.2974 | -0.0005 | 0.2968 |
| Online      | Hybrid S4                     | 48,254 |  0.2986 | -0.0088 | 0.2920 |
| Online      | XGB murni S4                  | 48,576 |  0.3006 | -0.0223 | 0.2949 |
| Online      | Hybrid S5                     | 48,244 |  0.2985 | -0.0084 | 0.2913 |
| Online      | XGB murni S5                  | 48,097 |  0.2976 | -0.0022 | 0.2969 |
| Online      | Holt-Winters murni            | 48,143 |  0.2979 | -0.0042 | 0.2953 |
| Online      | ARIMA(1, 0, 1)                | 44,738 |  0.2769 |  0.1329 | 0.2783 |
| Online      | Holt-Winters murni multi-step | 48,143 |  0.2979 | -0.0042 | 0.2953 |
| Online      | ARIMA(1, 0, 1) multi-step     | 48,040 |  0.2973 |  0.0001 | 0.2971 |
| Distributor | Hybrid S1                     | 51,613 |  0.5029 | -0.0817 | 0.6448 |
| Distributor | XGB murni S1                  | 49,908 |  0.4863 | -0.0114 | 0.5754 |
| Distributor | Hybrid S2                     | 55,444 |  0.5402 | -0.2482 | 0.7056 |
| Distributor | XGB murni S2                  | 50,023 |  0.4874 | -0.0161 | 0.5811 |
| Distributor | Hybrid S3                     | 51,644 |  0.5032 | -0.0829 | 0.6736 |
| Distributor | XGB murni S3                  | 49,973 |  0.4869 | -0.0140 | 0.5805 |
| Distributor | Hybrid S4                     | 50,882 |  0.4958 | -0.0512 | 0.6651 |
| Distributor | XGB murni S4                  | 50,052 |  0.4877 | -0.0172 | 0.5827 |
| Distributor | Hybrid S5                     | 54,477 |  0.5308 | -0.2050 | 0.7181 |
| Distributor | XGB murni S5                  | 50,359 |  0.4907 | -0.0297 | 0.5847 |
| Distributor | Holt-Winters murni            | 51,530 |  0.5021 | -0.0782 | 0.6618 |
| Distributor | ARIMA(1, 0, 1)                | 48,689 |  0.4744 |  0.0374 | 0.5585 |
| Distributor | Holt-Winters murni multi-step | 50,089 |  0.4880 | -0.0187 | 0.6294 |
| Distributor | ARIMA(1, 0, 1) multi-step     | 50,093 |  0.4881 | -0.0189 | 0.5801 |
| Wholesale   | Hybrid S1                     | 35,938 |  0.5804 | -0.1566 | 0.6475 |
| Wholesale   | XGB murni S1                  | 33,356 |  0.5387 |  0.0036 | 0.6173 |
| Wholesale   | Hybrid S2                     | 34,541 |  0.5578 | -0.0684 | 0.5925 |
| Wholesale   | XGB murni S2                  | 33,154 |  0.5354 |  0.0157 | 0.6001 |
| Wholesale   | Hybrid S3                     | 39,044 |  0.6305 | -0.3652 | 0.7298 |
| Wholesale   | XGB murni S3                  | 34,571 |  0.5583 | -0.0703 | 0.6208 |
| Wholesale   | Hybrid S4                     | 35,871 |  0.5793 | -0.1523 | 0.6294 |
| Wholesale   | XGB murni S4                  | 33,528 |  0.5415 | -0.0067 | 0.6037 |
| Wholesale   | Hybrid S5                     | 34,882 |  0.5633 | -0.0897 | 0.6030 |
| Wholesale   | XGB murni S5                  | 33,513 |  0.5412 | -0.0058 | 0.6017 |
| Wholesale   | Holt-Winters murni            | 34,557 |  0.5581 | -0.0694 | 0.5934 |
| Wholesale   | ARIMA(1, 0, 1)                | 34,587 |  0.5586 | -0.0713 | 0.6107 |
| Wholesale   | Holt-Winters murni multi-step | 33,088 |  0.5344 |  0.0196 | 0.5472 |
| Wholesale   | ARIMA(1, 0, 1) multi-step     | 33,602 |  0.5427 | -0.0111 | 0.5991 |

### 4.5 Uji Diebold-Mariano (loss kuadrat, h = 1, HLN)
DM negatif → model_1 lebih akurat. **n uji hanya 34 minggu, sehingga daya uji rendah**:
selisih akurasi yang nyata pun bisa tidak signifikan.

| channel     | model_1   | model_2            |   n |   rata2_selisih_loss |   DM_HLN |   p_value | lebih_akurat       | signifikan_5%   |
|:------------|:----------|:-------------------|----:|---------------------:|---------:|----------:|:-------------------|:----------------|
| In-Store    | Hybrid S5 | XGB murni S5       |  34 |      -251568374.8936 |  -1.2792 |    0.2097 | Hybrid S5          | False           |
| In-Store    | Hybrid S5 | Holt-Winters murni |  34 |        41655465.0838 |   0.8572 |    0.3975 | Holt-Winters murni | False           |
| In-Store    | Hybrid S5 | ARIMA(1, 0, 1)     |  34 |       -71871098.5811 |  -0.5267 |    0.6019 | Hybrid S5          | False           |
| Online      | Hybrid S5 | XGB murni S5       |  34 |        11111347.3481 |   0.2159 |    0.8304 | XGB murni S5       | False           |
| Online      | Hybrid S5 | Holt-Winters murni |  34 |        11004872.6216 |   0.2638 |    0.7935 | Holt-Winters murni | False           |
| Online      | Hybrid S5 | ARIMA(1, 0, 1)     |  34 |       337717489.9716 |   1.5969 |    0.1198 | ARIMA(1, 0, 1)     | False           |
| Distributor | Hybrid S5 | XGB murni S5       |  34 |       541178460.5231 |   1.5439 |    0.1322 | XGB murni S5       | False           |
| Distributor | Hybrid S5 | Holt-Winters murni |  34 |       438191328.5566 |   1.3596 |    0.1832 | Holt-Winters murni | False           |
| Distributor | Hybrid S5 | ARIMA(1, 0, 1)     |  34 |       704259940.4158 |   2.0070 |    0.0530 | ARIMA(1, 0, 1)     | False           |
| Wholesale   | Hybrid S5 | XGB murni S5       |  34 |        95949560.6531 |   0.7956 |    0.4319 | XGB murni S5       | False           |
| Wholesale   | Hybrid S5 | Holt-Winters murni |  34 |        21512600.1321 |   2.4919 |    0.0179 | Holt-Winters murni | True            |
| Wholesale   | Hybrid S5 | ARIMA(1, 0, 1)     |  34 |        21737452.2666 |   0.2975 |    0.7679 | ARIMA(1, 0, 1)     | False           |

### 4.6 Model terbaik per channel dan signifikansinya
- **In-Store**: model terbaik menurut RMSE uji = **Hybrid S4** (RMSE 46,983, R2 0.117); peringkat ke-2 = Holt-Winters murni (RMSE 50,944). DM terbaik vs ke-2: statistik -1.029, p = 0.311 -> **tidak signifikan** pada 5%. Hybrid S5: RMSE 51,351, R2 -0.055; lebih akurat daripada XGB murni S5, ARIMA(1, 0, 1); kalah dari Holt-Winters murni.
- **Online**: model terbaik menurut RMSE uji = **ARIMA(1, 0, 1)** (RMSE 44,438, R2 0.141); peringkat ke-2 = XGB murni S3 (RMSE 47,925). DM terbaik vs ke-2: statistik -1.592, p = 0.121 -> **tidak signifikan** pada 5%. Hybrid S5: RMSE 48,088, R2 -0.006; lebih akurat daripada tidak satu pun pembanding; kalah dari XGB murni S5, Holt-Winters murni, ARIMA(1, 0, 1).
- **Distributor**: model terbaik menurut RMSE uji = **ARIMA(1, 0, 1)** (RMSE 50,064, R2 0.032); peringkat ke-2 = XGB murni S1 (RMSE 50,982). DM terbaik vs ke-2: statistik -0.759, p = 0.453 -> **tidak signifikan** pada 5%. Hybrid S5: RMSE 56,663, R2 -0.239; lebih akurat daripada tidak satu pun pembanding; kalah dari XGB murni S5, Holt-Winters murni, ARIMA(1, 0, 1).
- **Wholesale**: model terbaik menurut RMSE uji = **XGB murni S2** (RMSE 32,675, R2 0.015); peringkat ke-2 = XGB murni S1 (RMSE 32,864). DM terbaik vs ke-2: statistik -0.269, p = 0.790 -> **tidak signifikan** pada 5%. Hybrid S5: RMSE 34,439, R2 -0.094; lebih akurat daripada tidak satu pun pembanding; kalah dari XGB murni S5, Holt-Winters murni, ARIMA(1, 0, 1).

Catatan: "terbaik" dipilih dengan melihat data uji, jadi bersifat deskriptif, bukan prosedur
pemilihan model.

### 4.7 Hyperparameter terpilih (Hybrid S5)

| channel     | hyperparameter                                                                                         |
|:------------|:-------------------------------------------------------------------------------------------------------|
| In-Store    | {"reg_lambda": 5, "reg_alpha": 0, "max_depth": 3, "learning_rate": 0.05, "n_estimators_terpilih": 1}   |
| Online      | {"reg_lambda": 1, "reg_alpha": 0.1, "max_depth": 5, "learning_rate": 0.01, "n_estimators_terpilih": 7} |
| Distributor | {"reg_lambda": 5, "reg_alpha": 1, "max_depth": 3, "learning_rate": 0.1, "n_estimators_terpilih": 13}   |
| Wholesale   | {"reg_lambda": 5, "reg_alpha": 0.1, "max_depth": 7, "learning_rate": 0.05, "n_estimators_terpilih": 1} |

Semua hyperparameter (setiap model × spesifikasi) ada di `tables/metrics_all.csv`.

### 4.8 SHAP (XGBoost residual, Hybrid S5)
**SHAP di sini menjelaskan komponen residual (penjualan − Holt-Winters), bukan penjualan
total.** Dihitung pada semua baris latih + uji yang dipakai model.

- **Distributor** (13 pohon): 1. `avg_procure_to_order_lag1` (Operations, 5,557 USD = 14.6% rata-rata |residual|); 2. `resid_lag4` (Lag, 4,277 USD = 11.2% rata-rata |residual|); 3. `avg_unit_price_lag1` (Customer Purchase, 3,083 USD = 8.1% rata-rata |residual|); 4. `resid_lag2` (Lag, 2,621 USD = 6.9% rata-rata |residual|); 5. `avg_ship_to_deliver_lag1` (Operations, 2,032 USD = 5.3% rata-rata |residual|)
- **In-Store** (1 pohon): 1. `avg_procure_to_order_lag1` (Operations, 783 USD = 1.7% rata-rata |residual|); 2. `resid_lag1` (Lag, 412 USD = 0.9% rata-rata |residual|); 3. `avg_unit_price_lag1` (Customer Purchase, 196 USD = 0.4% rata-rata |residual|); 4. `n_customers_lag1` (Customer Purchase, 65 USD = 0.1% rata-rata |residual|); 5. `resid_lag2` (Lag, 33 USD = 0.1% rata-rata |residual|)
- **Online** (7 pohon): 1. `n_orders_lag1` (Customer Purchase, 746 USD = 1.9% rata-rata |residual|); 2. `share_high_disc_lag1` (Promotion, 709 USD = 1.8% rata-rata |residual|); 3. `avg_unit_price_lag1` (Customer Purchase, 649 USD = 1.6% rata-rata |residual|); 4. `avg_order_to_ship_lag1` (Operations, 391 USD = 1.0% rata-rata |residual|); 5. `avg_qty_per_order_lag1` (Customer Purchase, 370 USD = 0.9% rata-rata |residual|)
- **Wholesale** (1 pohon): 1. `avg_discount_lag1` (Promotion, 365 USD = 1.5% rata-rata |residual|); 2. `resid_lag2` (Lag, 249 USD = 1.0% rata-rata |residual|); 3. `avg_qty_per_order_lag1` (Customer Purchase, 182 USD = 0.7% rata-rata |residual|); 4. `avg_ship_to_deliver_lag1` (Operations, 164 USD = 0.7% rata-rata |residual|); 5. `share_high_disc_lag1` (Promotion, 75 USD = 0.3% rata-rata |residual|)

## 5. Peringatan interpretasi
- **In-Store**: hybrid S5 tidak lebih baik daripada Holt-Winters murni; R2 hybrid S5 = -0.055 (< 0.1). Hasil SHAP untuk channel ini **tidak boleh ditafsirkan sebagai temuan substantif**.
- **Online**: hybrid S5 tidak lebih baik daripada XGB murni S5, Holt-Winters murni, ARIMA(1, 0, 1); R2 hybrid S5 = -0.006 (< 0.1). Hasil SHAP untuk channel ini **tidak boleh ditafsirkan sebagai temuan substantif**.
- **Distributor**: hybrid S5 tidak lebih baik daripada XGB murni S5, Holt-Winters murni, ARIMA(1, 0, 1); R2 hybrid S5 = -0.239 (< 0.1). Hasil SHAP untuk channel ini **tidak boleh ditafsirkan sebagai temuan substantif**.
- **Wholesale**: hybrid S5 tidak lebih baik daripada XGB murni S5, Holt-Winters murni, ARIMA(1, 0, 1); R2 hybrid S5 = -0.094 (< 0.1). Hasil SHAP untuk channel ini **tidak boleh ditafsirkan sebagai temuan substantif**.

(Peringatan dipicu bila hybrid S5 tidak lebih akurat daripada XGBoost murni S5, Holt-Winters
murni, **atau** ARIMA(1, 0, 1), atau bila R2 hybrid S5 < 0.1.)

## 6. Keterbatasan

- **Residual latih in-sample, residual uji out-of-sample.** Residual latih berasal dari HW yang
  parameternya diestimasi pada data yang sama, sehingga cenderung lebih kecil/halus daripada
  residual uji. XGBoost dilatih pada distribusi residual yang sedikit berbeda dari yang dihadapi
  saat uji. Lag residual dalam fold CV juga memakai HW yang diestimasi pada seluruh 102 minggu
  latih (bukan per fold); ini hanya memengaruhi tuning, bukan data uji.
- **Minggu parsial.** Minggu 1 hanya mencakup 4 hari dan minggu
  136 (data uji) hanya 3 hari, sehingga penjualannya rendah
  secara mekanis. Pembagian 136 minggu mengikuti PPT; Tabel 4.4 menunjukkan metrik tanpa
  minggu 136.
- **Daya uji DM rendah** (n = 34).
- Hanya 50 pelanggan, tidak ada data kompetitor, transaksi mingguan sedikit per channel.
- Hasil pipeline lama (`outputs/`) memakai skema berbeda (134 minggu lengkap, split 96/36,
  satu lag, S3/S4 kumulatif), sehingga angkanya tidak bisa dibandingkan langsung.

## 7. Daftar keluaran (`outputs_hybrid/`)
- `tables/metrics_all.csv` — semua model, spesifikasi, protokol, metrik, hyperparameter
- `tables/metrics_tanpa_minggu136.csv` — sensitivitas minggu parsial
- `tables/diebold_mariano.csv`, `tables/seasonality_decision.csv`
- `tables/predictions_test.csv` — prediksi per minggu uji
- `tables/shap_hybrid_S5_mean_abs.csv`, `tables/anti_leak_checks.csv`, `tables/data_info.json`
- `figures/h01_r2_per_spesifikasi.png`, `figures/h02_nrmse_per_spesifikasi.png`,
  `figures/h03_aktual_vs_prediksi_uji.png`, `figures/h04_shap_bar_hybrid_S5.png`,
  `figures/h05_shap_summary_*.png` (200 dpi)
- `models/hybrid_<channel>_<S1-S5>.joblib`
