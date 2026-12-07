"""
06_report_tables.py
Menggabungkan semua hasil menjadi tabel siap tempel ke laporan (CSV + Markdown)
dan menulis outputs/ringkasan_hasil.md.

Semua angka dan kalimat kesimpulan di sini DIHITUNG dari file keluaran
skrip 01-05; tidak ada angka yang diketik manual.
"""
import json

import pandas as pd

from config import (CHANNELS, CLEAN_CSV, FULL_SPEC, GRANULARITY_JSON, OUT_DIR, ROOT, SPECS,
                    TAB_DIR)

SPEC_LIST = list(SPECS)

# Format angka per kolom (kolom pertama = indeks/teks)
FMT_OBS = ("", ".0f", ".0f", ".0f", ".1f", ",.0f", ",.0f")
FMT_BENCH = ("", "", ",.0f", ".4f", ".4f")
FMT_HP = ("", ".2f", ".0f", ".1f", ".0f", ".0f", ".4f")


def fmt_int(x):
    return f"{x:,.0f}"


def md(df, floatfmt=".4f", index=False):
    return df.to_markdown(index=index, floatfmt=floatfmt)


def main():
    gran = json.loads(GRANULARITY_JSON.read_text(encoding="utf-8"))
    split = json.loads((TAB_DIR / "03_split_info.json").read_text(encoding="utf-8"))
    obs = pd.read_csv(TAB_DIR / "03_observasi_per_channel.csv", index_col=0)
    met = pd.read_csv(TAB_DIR / "04_metrics_xgb.csv")
    hp = pd.read_csv(TAB_DIR / "04_hyperparameter_terpilih.csv")
    bench = pd.read_csv(TAB_DIR / "04_metrics_pembanding_arima_naive.csv")
    sens = pd.read_csv(TAB_DIR / "04_sensitivitas_tanpa_early_stopping.csv")
    diag = pd.read_csv(TAB_DIR / "04_diagnostik_autokorelasi_latih.csv").set_index("channel")
    top5 = pd.read_csv(TAB_DIR / "05_top5_fitur_full_model.csv")
    shap_grp = pd.read_csv(TAB_DIR / "05_shap_porsi_kelompok_full_model_persen.csv", index_col=0)
    sens_shap = pd.read_csv(TAB_DIR / "05_sensitivitas_mean_abs_shap_full_model.csv")
    clean = pd.read_csv(CLEAN_CSV)

    # ------------------------------------------------------------------
    # Tabel A: metrik uji per channel x spesifikasi (format panjang)
    # ------------------------------------------------------------------
    tA = met[["channel", "spesifikasi", "n_fitur", "RMSE", "NRMSE", "R2", "MAPE"]].copy()
    tA["channel"] = pd.Categorical(tA["channel"], CHANNELS, ordered=True)
    tA = tA.sort_values(["channel", "spesifikasi"])
    tA.to_csv(TAB_DIR / "06_tabel_metrik_xgb.csv", index=False)

    # Tabel B: format lebar (channel x spesifikasi) untuk tiap metrik
    wide = {}
    for m in ["RMSE", "NRMSE", "R2"]:
        w = met.pivot(index="channel", columns="spesifikasi", values=m).reindex(CHANNELS)[SPEC_LIST]
        w.to_csv(TAB_DIR / f"06_tabel_{m}_channel_x_spesifikasi.csv")
        wide[m] = w

    # Tabel C: XGBoost vs pembanding
    rows = []
    for ch in CHANNELS:
        b = bench[bench["channel"] == ch]
        mfull = met[(met["channel"] == ch) & (met["spesifikasi"] == FULL_SPEC)].iloc[0]
        mbase = met[(met["channel"] == ch) & (met["spesifikasi"] == SPEC_LIST[0])].iloc[0]
        rows.append({"channel": ch, "model": "XGBoost (a) Baseline", "RMSE": mbase.RMSE,
                     "NRMSE": mbase.NRMSE, "R2": mbase.R2})
        rows.append({"channel": ch, "model": "XGBoost (e) Full Model", "RMSE": mfull.RMSE,
                     "NRMSE": mfull.NRMSE, "R2": mfull.R2})
        for _, r in b.iterrows():
            rows.append({"channel": ch, "model": r.model, "RMSE": r.RMSE, "NRMSE": r.NRMSE, "R2": r.R2})
    tC = pd.DataFrame(rows)
    tC.to_csv(TAB_DIR / "06_tabel_xgb_vs_pembanding.csv", index=False)

    # Tabel D: hyperparameter terpilih Full Model per channel
    tD = hp[hp["spesifikasi"] == FULL_SPEC].drop(columns="spesifikasi").set_index("channel")
    tD = tD.reindex(CHANNELS)[["learning_rate", "max_depth", "reg_alpha", "reg_lambda",
                               "n_estimators_terpilih", "CV_MAPE_terbaik"]]
    tD.to_csv(TAB_DIR / "06_tabel_hyperparameter_full_model.csv")

    # Tabel E: peringkat channel
    best_idx = met.groupby("channel")["NRMSE"].idxmin()
    best = met.loc[best_idx].set_index("channel").reindex(CHANNELS)
    mean_bench = bench[bench["model"].str.startswith("Rata-rata")].set_index("channel")
    arima1 = bench[bench["model"].str.contains("one-step")].set_index("channel")
    tE = pd.DataFrame({
        "NRMSE_full_model": wide["NRMSE"][FULL_SPEC],
        "spesifikasi_terbaik": best["spesifikasi"],
        "NRMSE_terbaik": best["NRMSE"],
        "R2_terbaik": best["R2"],
        "NRMSE_ARIMA_one_step": arima1["NRMSE"],
        "NRMSE_rata2_latih": mean_bench["NRMSE"],
        "perbaikan_RMSE_full_vs_rata2_latih_%": (1 - wide["RMSE"][FULL_SPEC] / mean_bench["RMSE"]) * 100,
        "koef_variasi_latih": diag["koef_variasi_latih"],
        "ljungbox_p_lag4": diag["ljungbox_p_lag4"],
    }).reindex(CHANNELS)
    tE["peringkat_full_model"] = tE["NRMSE_full_model"].rank().astype(int)
    tE = tE.sort_values("peringkat_full_model")
    tE.to_csv(TAB_DIR / "06_tabel_peringkat_channel.csv")

    # Tabel F: sensitivitas
    tF = sens.pivot(index="channel", columns="spesifikasi", values="NRMSE").reindex(CHANNELS)[SPEC_LIST]
    tF.to_csv(TAB_DIR / "06_tabel_sensitivitas_NRMSE.csv")

    # Tabel G: delta NRMSE terhadap Baseline
    tG = wide["NRMSE"].sub(wide["NRMSE"][SPEC_LIST[0]], axis=0)
    tG.to_csv(TAB_DIR / "06_tabel_delta_NRMSE_vs_baseline.csv")

    # Semua tabel dalam satu file Markdown siap tempel
    short = {s: s.split(")")[0] + ")" for s in SPEC_LIST}
    legend = "\n".join(f"- {short[s]} = {s[4:]}" for s in SPEC_LIST)
    md_tables = "\n\n".join([
        "# Tabel siap tempel (dihasilkan otomatis oleh 06_report_tables.py)",
        f"Keterangan spesifikasi:\n{legend}",
        "## Tabel 3. Jumlah observasi per channel\n" + md(obs, FMT_OBS, index=True),
        "## Tabel 4. RMSE periode uji\n" + md(wide["RMSE"].rename(columns=short), ",.0f", True),
        "## Tabel 5. NRMSE periode uji\n" + md(wide["NRMSE"].rename(columns=short), ".4f", True),
        "## Tabel 6. R2 periode uji\n" + md(wide["R2"].rename(columns=short), ".4f", True),
        "## Tabel 7. XGBoost vs pembanding (ARIMA, naive, rata-rata latih)\n" + md(tC, FMT_BENCH),
        "## Tabel 8. Hyperparameter terpilih (Full Model)\n" + md(tD, FMT_HP, True),
        "## Tabel 9. Peringkat channel (NRMSE Full Model, kecil = lebih mudah diprediksi)\n"
        + md(tE, ".4f", True),
        "## Tabel 10. 5 fitur terpenting per channel (mean |SHAP|, Full Model)\n" + md(top5, ".3f"),
        "## Tabel 11. Porsi mean |SHAP| per kelompok fitur (%, Full Model)\n" + md(shap_grp, ".1f", True),
        "## Tabel 12. Sensitivitas tanpa early stopping (NRMSE uji)\n"
        + md(tF.rename(columns=short), ".4f", True),
    ])
    (TAB_DIR / "06_tabel_laporan.md").write_text(md_tables, encoding="utf-8")

    # ------------------------------------------------------------------
    # Kesimpulan yang diturunkan dari angka
    # ------------------------------------------------------------------
    order = list(tE.index)
    concl = [
        f"Berdasarkan NRMSE Full Model pada periode uji, urutan channel dari paling mudah ke "
        f"paling sulit diprediksi: {' < '.join(f'{c} ({tE.loc[c, 'NRMSE_full_model']:.3f})' for c in order)}.",
    ]
    order_best = list(tE["NRMSE_terbaik"].sort_values().index)
    order_arima = list(tE["NRMSE_ARIMA_one_step"].sort_values().index)
    concl.append("Urutan yang sama " + ("juga" if order_best == order else "TIDAK")
                 + " muncul bila memakai spesifikasi terbaik tiap channel, dan "
                 + ("juga" if order_arima == order else "TIDAK") + " muncul pada ARIMA one-step.")
    order_cv = list(tE["koef_variasi_latih"].sort_values().index)
    concl.append(f"Urutan koefisien variasi penjualan mingguan (periode latih) adalah "
                 f"{' < '.join(order_cv)}; urutan ini "
                 + ("sama dengan" if order_cv == order else "berbeda dari")
                 + " urutan NRMSE, sehingga perbedaan kemudahan prediksi antar channel "
                 + ("terutama mencerminkan tingkat fluktuasi (volatilitas) relatif tiap channel."
                    if order_cv == order else "tidak sepenuhnya dijelaskan oleh volatilitas."))
    r2max = met["R2"].max()
    r2row = met.loc[met["R2"].idxmax()]
    concl.append(f"R2 uji tertinggi dari seluruh 20 model XGBoost hanya {r2max:.3f} "
                 f"({r2row.channel}, {r2row.spesifikasi}); R2 ARIMA one-step tertinggi "
                 f"{arima1['R2'].max():.3f} ({arima1['R2'].idxmax()}). Artinya model hanya sedikit "
                 f"atau sama sekali tidak menjelaskan variasi penjualan mingguan di atas rata-ratanya.")
    imp = tE["perbaikan_RMSE_full_vs_rata2_latih_%"]
    concl.append("Dibanding prediksi konstan rata-rata periode latih, XGBoost Full Model "
                 "mengubah RMSE sebesar: "
                 + ", ".join(f"{c} {imp[c]:+.1f}%" for c in CHANNELS)
                 + " (positif = lebih baik).")
    n_one_tree = int((hp["n_estimators_terpilih"] <= 1).sum())
    concl.append(f"Early stopping memilih hanya 1 pohon pada {n_one_tree} dari {len(hp)} model; "
                 "prediksi model seperti ini praktis konstan (mendekati rata-rata latih).")
    lb_sig = [c for c in CHANNELS if diag.loc[c, "ljungbox_p_lag4"] < 0.05]
    concl.append("Uji Ljung-Box (lag 4) pada penjualan latih: "
                 + ", ".join(f"{c} p={diag.loc[c, 'ljungbox_p_lag4']:.3f}" for c in CHANNELS)
                 + (f". Autokorelasi signifikan (p<0,05) hanya pada {', '.join(lb_sig)}."
                    if lb_sig else ". Tidak ada channel dengan autokorelasi signifikan (p<0,05)."))
    rel = tG[FULL_SPEC] / wide["NRMSE"][SPEC_LIST[0]] * 100
    concl.append("Perubahan NRMSE Full Model terhadap Baseline (negatif = lebih baik): "
                 + ", ".join(f"{c} {tG.loc[c, FULL_SPEC]:+.4f} ({rel[c]:+.1f}%)" for c in CHANNELS)
                 + ".")
    best_spec_counts = best["spesifikasi"].value_counts()
    concl.append("Spesifikasi dengan NRMSE terendah per channel: "
                 + ", ".join(f"{c}: {best.loc[c, 'spesifikasi']}" for c in CHANNELS)
                 + f" ({best_spec_counts.index[0]} terbaik di {best_spec_counts.iloc[0]} channel). "
                 "Catatan: 'terbaik' di sini dilihat dari periode uji, jadi hanya deskriptif "
                 "(bukan pemilihan model) dan tidak dipakai untuk perbandingan lain.")
    xgb_vs_arima = [c for c in CHANNELS
                    if tE.loc[c, "NRMSE_full_model"] < tE.loc[c, "NRMSE_ARIMA_one_step"]]
    concl.append("XGBoost Full Model memiliki NRMSE lebih rendah daripada ARIMA one-step pada: "
                 + (", ".join(xgb_vs_arima) or "tidak ada") + "; ARIMA one-step lebih baik pada: "
                 + (", ".join(c for c in CHANNELS if c not in xgb_vs_arima) or "tidak ada") + ".")

    # ------------------------------------------------------------------
    # ringkasan_hasil.md
    # ------------------------------------------------------------------
    n_cust = clean["_CustomerID"].nunique()
    cust_per_ch = ", ".join(f"{c} {n}" for c, n in
                            clean.groupby("Sales Channel")["_CustomerID"].nunique()[CHANNELS].items())
    acf_txt = ", ".join(f"{c} {diag.loc[c, 'autokorelasi_lag1']:.3f}" for c in CHANNELS)
    lb_txt = ", ".join(lb_sig) or "tidak ada channel"
    files = sorted(p.relative_to(ROOT).as_posix() for p in OUT_DIR.rglob("*")
                   if p.is_file() and "models" not in p.parts and p.name != "ringkasan_hasil.md")
    files.append("outputs/ringkasan_hasil.md")
    n_models = len(list((OUT_DIR / "models").glob("*.joblib")))

    top5_lines = []
    for ch in CHANNELS:
        t = top5[top5["channel"] == ch].sort_values("peringkat")
        top5_lines.append(f"**{ch}** (Full Model, {int(t['n_pohon'].iloc[0])} pohon): "
                          + "; ".join(f"{r.peringkat}. `{r.fitur}` ({r.kelompok}, "
                                      f"{r.mean_abs_shap:,.1f} USD = {r['mean_abs_shap_%_rata2_penjualan']:.3f}% "
                                      f"rata-rata penjualan)" for _, r in t.iterrows()))
    sens5 = []
    for ch in CHANNELS:
        t = sens_shap[(sens_shap["channel"] == ch) & (sens_shap["peringkat"] <= 5)]
        sens5.append(f"**{ch}** ({int(t['n_pohon'].iloc[0])} pohon): "
                     + ", ".join(f"`{r.fitur}`" for _, r in t.iterrows()))

    report = f"""# Ringkasan Hasil - Sales Channel Analytics

*Dokumen ini dihasilkan otomatis oleh `src/06_report_tables.py` dari output pipeline. Semua angka berasal dari kode yang dijalankan.*

## 1. Granularitas yang dipakai

**{gran['granularitas']}** (minggu Senin-Minggu, frekuensi pandas `{gran['pandas_freq']}`).

Alasan (hasil `02_eda.py`):
{chr(10).join('- ' + a for a in gran['alasan'])}

Detail cek kelayakan: `outputs/tables/02_granularity_check.csv`, gambar `outputs/figures/fig05_cek_granularitas.png`.

## 2. Jumlah observasi per channel

- Minggu lengkap: {gran['jumlah_periode_lengkap']}; {split['periode_awal_dibuang']} minggu awal dibuang karena fitur lag belum tersedia -> {split['periode_efektif']} minggu efektif per channel.
- Periode latih: {split['periode_latih'][0]} s.d. {split['periode_latih'][1]} ({split['periode_latih'][2]} minggu).
- Periode uji (hold-out): {split['periode_uji'][0]} s.d. {split['periode_uji'][1]} ({split['periode_uji'][2]} minggu, {split['periode_uji'][2] / split['periode_efektif']:.1%}).
- Ambang "diskon tinggi" (median Discount Applied dari pesanan periode latih): {split['median_diskon_latih']}.

{md(obs, FMT_OBS, index=True)}

## 3. Tabel metrik periode uji (XGBoost)

Keterangan: {'; '.join(f'{short[s]} {s[4:]}' for s in SPEC_LIST)}. Spesifikasi (d) memakai kelompok **Operations sebagai pengganti Competition** karena data kompetitor tidak tersedia.

**RMSE (USD)**

{md(wide['RMSE'].rename(columns=short), ",.0f", True)}

**NRMSE (RMSE / rata-rata penjualan aktual periode uji)**

{md(wide['NRMSE'].rename(columns=short), ".4f", True)}

**R2**

{md(wide['R2'].rename(columns=short), ".4f", True)}

**Pembanding robustness**

{md(tC, FMT_BENCH)}

**Peringkat channel**

{md(tE, ".4f", True)}

**Hyperparameter terpilih (Full Model)**

{md(tD, FMT_HP, True)}

### Kesimpulan antar channel (diturunkan dari angka di atas)

{chr(10).join('- ' + c for c in concl)}

## 4. Lima fitur terpenting per channel (mean |SHAP|, Full Model)

{chr(10).join('- ' + t for t in top5_lines)}

Porsi mean |SHAP| per kelompok fitur (%):

{md(shap_grp, ".1f", True)}

**Catatan penting:** jumlah pohon Full Model per channel = {', '.join(f"{c} {int(tD.loc[c, 'n_estimators_terpilih'])}" for c in CHANNELS)}; mean |SHAP| terbesar hanya {top5['mean_abs_shap_%_rata2_penjualan'].max():.3f}% dari rata-rata penjualan mingguan. Dengan kontribusi sekecil ini, peringkat fitur di atas lemah dan tidak boleh ditafsirkan sebagai pendorong penjualan yang kuat.

Sebagai pembanding, pada analisis sensitivitas tanpa early stopping, 5 fitur teratas Full Model adalah:
{chr(10).join('- ' + t for t in sens5)}

NRMSE uji analisis sensitivitas:

{md(tF.rename(columns=short), ".4f", True)}

## 5. Keterbatasan data

- Hanya **{n_cust} pelanggan** unik; jumlah pelanggan unik per channel: {cust_per_ch}; fitur "Customer Purchase" (mis. jumlah pelanggan unik per minggu) karenanya bervariasi sempit.
- **Kolom kompetitor tidak ada**, sehingga kelompok fitur Competition pada paper rujukan diganti dengan kelompok Operations (lead time & sumber daya aktif). Hasil spesifikasi (d) dan (e) tidak bisa dibandingkan langsung dengan paper.
- **Data transaksi jarang**: {len(clean):,} pesanan dalam ~2,5 tahun; panel toko x minggu dan gudang x minggu terlalu banyak sel kosong, sehingga yang bisa dimodelkan hanya {split['periode_efektif']} minggu per channel ({split['periode_latih'][2]} latih). Data runtun waktu per channel menjadi pendek dan tidak ada dimensi panel (toko/produk) yang bisa dipakai.
- Autokorelasi penjualan mingguan lemah: autokorelasi lag-1 periode latih {acf_txt}; Ljung-Box lag 4 signifikan (p<0,05) hanya pada {lb_txt}. Akibatnya lag penjualan memberi sedikit informasi.
- Set validasi early stopping kecil (20% dari data latih fold), sehingga jumlah pohon terpilih sangat sensitif; analisis sensitivitas disertakan untuk menunjukkan hal ini.
- Semua harga dalam USD dan tidak ada informasi wilayah/kategori produk di file ini, sehingga variabel kontekstual lain tidak dapat ditambahkan.

## 6. Daftar file keluaran

{chr(10).join('- `' + f + '`' for f in files)}
- `outputs/models/` ({n_models} model .joblib: XGBoost utama `xgb_*` dan sensitivitas `xgbsens_*`)
- `data/sales_clean.csv`, `data/panel_features.csv`
"""
    (OUT_DIR / "ringkasan_hasil.md").write_text(report, encoding="utf-8")
    print(md_tables)
    print("\nKESIMPULAN:")
    for c in concl:
        print(" -", c)
    print(f"\nDisimpan: {OUT_DIR / 'ringkasan_hasil.md'}")


if __name__ == "__main__":
    main()
