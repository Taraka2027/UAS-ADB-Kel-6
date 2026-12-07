"""
run_hybrid.py
Pipeline model hybrid Holt-Winters-XGBoost (spesifikasi PPT).

Jalankan dari folder proyek (satu perintah):
    .venv/Scripts/python -m src.run_hybrid

Alur per channel:
  1. Panel mingguan 136 minggu; latih = minggu 1-102, uji = minggu 103-136.
  2. Deteksi musiman -> Holt-Winters (level + tren [+ musiman]) dilatih pada
     minggu 1-102; prediksi one-step dengan parameter beku untuk minggu uji.
  3. Residual = aktual - prediksi HW (latih: in-sample, uji: out-of-sample).
  4. XGBoost residual (hybrid) dan XGBoost murni untuk S1-S5; tuning hanya
     pada data latih.
  5. Pembanding: Holt-Winters murni, ARIMA(1,0,1) (one-step + multi-step).
  6. Metrik uji, uji Diebold-Mariano, SHAP hybrid S5, gambar, README_hybrid.md.
Semua keluaran ke outputs_hybrid/ (outputs/ lama tidak diubah).
"""
import json
import sys
from pathlib import Path

# Modul proyek ditulis dengan impor gaya skrip (from config import ...), jadi
# folder src ditambahkan ke sys.path agar "python -m src.run_hybrid" berjalan.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from hybrid_config import (ALL_FEATURES, ARIMA_ORDER, CHANNELS, GROUP_OF, H_DPI, H_FIG,  # noqa: E402
                           H_MODEL, H_OUT, H_TAB, N_TEST, N_TRAIN, N_WEEKS, RANDOM_STATE,
                           SEASON_CANDIDATES, SPEC_GROUPS, spec_features)
from hybrid_data import build_weekly, channel_frame, check_lags, load_clean, make_lags  # noqa: E402
from hybrid_models import (ResidualXGB, arima_one_step, assert_no_lookahead,  # noqa: E402
                           detect_seasonality, diebold_mariano, fit_arima, fit_hw, hw_one_step,
                           metrics, tune)
from plot_style import CHANNEL_COLORS, INK, INK_2, save  # noqa: E402
from xgb_wrapper import XGBEarlyStop  # noqa: E402

SPECS = list(SPEC_GROUPS)
ARIMA_NAME = f"ARIMA{ARIMA_ORDER}"
R2_NEAR_ZERO = 0.10  # ambang "R2 mendekati nol" untuk peringatan SHAP
checks = []  # catatan pengecekan anti-bocor


def log_check(channel, name, detail=""):
    checks.append({"channel": channel, "pengecekan": name, "status": "LULUS", "detail": detail})


def model_label(model, spec=None):
    return f"{model} {spec}" if spec else model


# ---------------------------------------------------------------------------
# 1-3. Panel, Holt-Winters, ARIMA, residual
# ---------------------------------------------------------------------------
def prepare():
    df = load_clean()
    panel, info = build_weekly(df)
    print(f"Panel: {N_WEEKS} minggu x {len(CHANNELS)} channel | latih {info['latih']} | uji {info['uji']}")
    print(f"Hari tercakup: minggu 1 = {info['hari_tercakup_minggu_1']} hari, "
          f"minggu 136 = {info['hari_tercakup_minggu_136']} hari (minggu parsial)")
    print(f"Median diskon (pesanan latih, n={info['n_pesanan_untuk_median']}): {info['median_diskon_latih']}")

    season_rows, base = [], {}
    panel["hw_pred"] = np.nan
    for ch in CHANNELS:
        d = channel_frame(panel, ch)
        y_all = d["sales"].to_numpy(float)
        y_tr = y_all[:N_TRAIN]
        assert len(y_tr) == N_TRAIN and (d["week"].iloc[:N_TRAIN] <= N_TRAIN).all()

        m, tab = detect_seasonality(y_tr)
        tab.insert(0, "channel", ch)
        tab["keputusan"] = (f"musiman periode {m}" if m else "tanpa musiman (level + tren)")
        season_rows.append(tab)
        print(f"\n[{ch}] keputusan musiman: {tab['keputusan'].iloc[0]}")
        print(tab[["periode", "acf_detrended", "batas_acf", "lolos_acf", "aicc_tren_saja",
                   "aicc_dengan_musiman", "lolos_aicc"]].round(3).to_string(index=False))

        # Holt-Winters: fit pada 102 minggu latih saja
        hw_res = fit_hw(y_tr, m)
        assert hw_res.model.nobs == N_TRAIN
        log_check(ch, "Holt-Winters dilatih hanya pada minggu latih", f"nobs={hw_res.model.nobs}")
        hw_pred = hw_one_step(hw_res, y_all, m)
        log_check(ch, "HW one-step: fitted latih identik dengan fit latih (parameter beku)")
        assert_no_lookahead(lambda y: hw_one_step(hw_res, y, m)[N_TRAIN:], y_all, N_TRAIN + 10)
        log_check(ch, "HW one-step tanpa look-ahead (uji perturbasi)")

        ar_res = fit_arima(y_tr)
        assert ar_res.nobs == N_TRAIN
        log_check(ch, f"{ARIMA_NAME} dilatih hanya pada minggu latih", f"nobs={ar_res.nobs}")
        ar_pred = arima_one_step(ar_res, y_all)
        assert_no_lookahead(lambda y: arima_one_step(ar_res, y), y_all, N_TRAIN + 10)
        log_check(ch, f"{ARIMA_NAME} one-step tanpa look-ahead, parameter beku")

        idx = d.index
        panel.loc[[(ch, p) for p in idx], "hw_pred"] = hw_pred
        p = hw_res.params
        base[ch] = {
            "season": m, "hw_res": hw_res, "hw_pred": hw_pred,
            "hw_multi": np.asarray(hw_res.forecast(N_TEST)),
            "ar_pred": ar_pred, "ar_multi": np.asarray(ar_res.forecast(N_TEST)),
            "hw_params": {k: float(p[k]) for k in ("smoothing_level", "smoothing_trend",
                                                   "smoothing_seasonal") if np.isfinite(p[k])},
            "ar_params": {k: float(v) for k, v in zip(ar_res.param_names, ar_res.params)},
        }

    # Residual: minggu latih = residual in-sample, minggu uji = aktual - prediksi
    # HW one-step. Untuk memprediksi minggu t hanya resid(t-1), resid(t-2),
    # resid(t-4) yang dipakai (lewat make_lags), yang sudah diketahui saat itu.
    panel["resid"] = panel["sales"] - panel["hw_pred"]
    panel = make_lags(panel, ALL_FEATURES)
    check_lags(panel, ALL_FEATURES)
    log_check("semua", "Semua fitur = kolom dasar.shift(k), k>=1 (dicek ulang)",
              f"{len(ALL_FEATURES)} fitur")
    pd.concat(season_rows).to_csv(H_TAB / "seasonality_decision.csv", index=False)
    return panel, info, base


# ---------------------------------------------------------------------------
# 4-5. Model per channel
# ---------------------------------------------------------------------------
def run_models(panel, base):
    metric_rows, preds, models = [], [], {}
    for ch in CHANNELS:
        d = channel_frame(panel, ch)
        feats_all = ALL_FEATURES + ["hw_pred"]
        tr = d[(d["split"] == "train")].dropna(subset=feats_all)
        te = d[d["split"] == "test"]
        # Anti-bocor: baris latih hanya minggu <= 102, uji lengkap 34 minggu
        assert tr["week"].max() <= N_TRAIN and te["week"].min() == N_TRAIN + 1
        assert len(te) == N_TEST and te[feats_all].notna().all().all()
        log_check(ch, "Baris fit/tuning XGBoost hanya minggu latih",
                  f"minggu {tr['week'].min()}-{tr['week'].max()} ({len(tr)} baris)")
        y_tr, y_te = tr["sales"].to_numpy(float), te["sales"].to_numpy(float)
        pr = pd.DataFrame({"channel": ch, "week": te["week"].to_numpy(),
                           "period": te.index.astype(str), "actual": y_te})
        print(f"\n===== {ch}: baris latih XGBoost {len(tr)} (minggu {tr['week'].min()}-"
              f"{tr['week'].max()}), uji {len(te)} =====")

        common = {"channel": ch, "n_minggu_latih": N_TRAIN, "n_minggu_uji": N_TEST}
        for spec in SPECS:
            for model in ("Hybrid", "XGB murni"):
                if model == "Hybrid":
                    feats = spec_features(spec, "hybrid")
                    cols = feats + ["hw_pred"]  # hw_pred = offset, bukan fitur
                    search = tune(ResidualXGB(), tr[cols], y_tr)
                    yhat = search.best_estimator_.predict(te[cols])
                else:
                    feats = spec_features(spec, "xgb")
                    search = tune(XGBEarlyStop(), tr[feats], y_tr)
                    yhat = search.best_estimator_.predict(te[feats])
                est = search.best_estimator_
                hp = {**search.best_params_, "n_estimators_terpilih": int(est.best_n_estimators_)}
                m = metrics(y_te, yhat)
                metric_rows.append({**common, "model": model, "spesifikasi": spec,
                                    "nama_spesifikasi": SPEC_GROUPS[spec][0], "protokol": "one-step",
                                    **m, "CV_MAPE_latih": -search.best_score_,
                                    "n_baris_latih_xgb": len(tr), "fitur": ";".join(feats),
                                    "hyperparameter": json.dumps(hp)})
                pr[model_label(model, spec)] = yhat
                models[(ch, model, spec)] = est
                print(f"{model:<10} {spec} RMSE={m['RMSE']:>10,.0f} NRMSE={m['NRMSE']:.3f} "
                      f"R2={m['R2']:>7.3f} MAPE={m['MAPE']:.3f} | {hp}")
            joblib.dump(models[(ch, "Hybrid", spec)], H_MODEL / f"hybrid_{ch}_{spec}.joblib")

        b = base[ch]
        hw_te = b["hw_pred"][N_TRAIN:]
        hw_hp = json.dumps({"musiman": b["season"], **b["hw_params"]})
        ar_hp = json.dumps({"order": list(ARIMA_ORDER), **b["ar_params"]})
        for name, proto, yhat, hp in [
            ("Holt-Winters murni", "one-step", hw_te, hw_hp),
            (ARIMA_NAME, "one-step", b["ar_pred"], ar_hp),
            ("Holt-Winters murni", "multi-step (sensitivitas)", b["hw_multi"], hw_hp),
            (ARIMA_NAME, "multi-step (sensitivitas)", b["ar_multi"], ar_hp),
        ]:
            m = metrics(y_te, yhat)
            metric_rows.append({**common, "model": name, "spesifikasi": "-",
                                "nama_spesifikasi": "tanpa fitur eksternal", "protokol": proto,
                                **m, "CV_MAPE_latih": np.nan, "n_baris_latih_xgb": np.nan,
                                "fitur": "-", "hyperparameter": hp})
            pr[name if proto == "one-step" else f"{name} multi-step"] = yhat
            print(f"{name + ' ' + proto:<44} RMSE={m['RMSE']:>10,.0f} NRMSE={m['NRMSE']:.3f} "
                  f"R2={m['R2']:>7.3f} MAPE={m['MAPE']:.3f}")
        pr["Holt-Winters (komponen hybrid)"] = hw_te
        preds.append(pr)
    return pd.DataFrame(metric_rows), pd.concat(preds, ignore_index=True), models


# ---------------------------------------------------------------------------
# 6. Uji Diebold-Mariano
# ---------------------------------------------------------------------------
def dm_tests(pred, met):
    rows = []
    pairs = [("Hybrid S5", "XGB murni S5"), ("Hybrid S5", "Holt-Winters murni"),
             ("Hybrid S5", ARIMA_NAME)]
    main = met[met["protokol"] == "one-step"].copy()
    main["label"] = np.where(main["spesifikasi"] == "-", main["model"],
                             main["model"] + " " + main["spesifikasi"])
    best = {}
    for ch in CHANNELS:
        p = pred[pred["channel"] == ch]
        mc = main[main["channel"] == ch].sort_values("RMSE")
        b1, b2 = mc["label"].iloc[0], mc["label"].iloc[1]
        best[ch] = (b1, b2)
        for a, b, jenis in [(a, b, "wajib (PPT)") for a, b in pairs] + [(b1, b2, "terbaik vs ke-2")]:
            r = diebold_mariano(p["actual"], p[a], p[b])
            rows.append({"channel": ch, "jenis": jenis, "model_1": a, "model_2": b, **r,
                         "lebih_akurat": a if r["rata2_selisih_loss"] < 0 else b,
                         "signifikan_5%": r["p_value"] < 0.05})
    out = pd.DataFrame(rows)
    out.to_csv(H_TAB / "diebold_mariano.csv", index=False)
    return out, best


# ---------------------------------------------------------------------------
# SHAP pada XGBoost residual hybrid S5
# ---------------------------------------------------------------------------
def run_shap(panel, models):
    rows, svs = [], {}
    for ch in CHANNELS:
        est = models[(ch, "Hybrid", "S5")]
        feats = list(est.feature_names_in_)
        d = channel_frame(panel, ch).dropna(subset=ALL_FEATURES + ["hw_pred"])
        sv = shap.TreeExplainer(est.inner_.model_)(d[feats])
        svs[ch] = sv
        mean_resid = float(np.abs(d["resid"]).mean())
        for f, v in zip(feats, np.abs(sv.values).mean(axis=0)):
            rows.append({"channel": ch, "fitur": f, "kelompok": GROUP_OF[f], "mean_abs_shap": float(v),
                         "persen_rata2_abs_residual": float(v / mean_resid * 100),
                         "persen_rata2_penjualan": float(v / d["sales"].mean() * 100),
                         "n_pohon": int(est.best_n_estimators_), "n_baris": len(d)})
    tab = pd.DataFrame(rows)
    tab["peringkat"] = tab.groupby("channel")["mean_abs_shap"].rank(ascending=False,
                                                                    method="first").astype(int)
    tab = tab.sort_values(["channel", "peringkat"])
    tab.to_csv(H_TAB / "shap_hybrid_S5_mean_abs.csv", index=False)
    return tab, svs


# ---------------------------------------------------------------------------
# Gambar
# ---------------------------------------------------------------------------
GREY = "#9a998f"
HW_C, AR_C = INK, "#6250d6"


def fig_metric_by_spec(met, metric, fname, title, ylabel):
    one = met[met["protokol"] == "one-step"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=(metric == "NRMSE"))
    x = np.arange(len(SPECS))
    for ax, ch in zip(axes.ravel(), CHANNELS):
        m = one[one["channel"] == ch]
        hy = m[m["model"] == "Hybrid"].set_index("spesifikasi").loc[SPECS, metric]
        xg = m[m["model"] == "XGB murni"].set_index("spesifikasi").loc[SPECS, metric]
        ax.bar(x - 0.19, hy, 0.36, color=CHANNEL_COLORS[ch], label="Hybrid HW-XGBoost")
        ax.bar(x + 0.19, xg, 0.36, color=GREY, label="XGBoost murni")
        hw = m.loc[m["model"] == "Holt-Winters murni", metric].iloc[0]
        ar = m.loc[m["model"] == ARIMA_NAME, metric].iloc[0]
        ax.axhline(hw, color=HW_C, linestyle="--", linewidth=1.3, label=f"Holt-Winters murni ({hw:.3f})")
        ax.axhline(ar, color=AR_C, linestyle=":", linewidth=1.6, label=f"{ARIMA_NAME} ({ar:.3f})")
        ax.axhline(0, color=INK, linewidth=0.9)
        ax.set_xticks(x, SPECS)
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=7, loc="lower left" if metric == "R2" else "upper right")
    fig.suptitle(title, fontweight="bold")
    save(fig, fname, out_dir=H_FIG, dpi=H_DPI)


def fig_actual_vs_pred(pred):
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for ax, ch in zip(axes, CHANNELS):
        p = pred[pred["channel"] == ch]
        x = p["week"]
        ax.plot(x, p["actual"] / 1e3, color=CHANNEL_COLORS[ch], linewidth=2.2, label="Aktual")
        ax.plot(x, p["Hybrid S5"] / 1e3, color=INK, linewidth=1.4, label="Hybrid S5")
        ax.plot(x, p["XGB murni S5"] / 1e3, color=INK_2, linewidth=1.2, linestyle="--",
                label="XGBoost murni S5")
        ax.plot(x, p["Holt-Winters murni"] / 1e3, color=AR_C, linewidth=1.3, linestyle=":",
                label="Holt-Winters murni")
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_ylabel("Ribu USD")
        ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    axes[-1].set_xlabel("Minggu ke- (data uji, one-step-ahead)")
    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.suptitle("Aktual vs prediksi data uji (minggu 103-136)", fontweight="bold", y=1.02)
    save(fig, "h03_aktual_vs_prediksi_uji.png", out_dir=H_FIG, dpi=H_DPI)


def fig_shap(tab, svs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, ch in zip(axes.ravel(), CHANNELS):
        s = tab[tab["channel"] == ch].sort_values("mean_abs_shap")
        ax.barh(s["fitur"], s["mean_abs_shap"], color=CHANNEL_COLORS[ch], height=0.6)
        ax.set_title(f"{ch} ({int(s['n_pohon'].iloc[0])} pohon)", loc="left", fontsize=10)
        ax.set_xlabel("mean |SHAP| (USD, komponen residual)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("Mean |SHAP| XGBoost residual - Hybrid S5", fontweight="bold")
    save(fig, "h04_shap_bar_hybrid_S5.png", out_dir=H_FIG, dpi=H_DPI)
    for ch, sv in svs.items():
        plt.figure()
        shap.summary_plot(sv, show=False, max_display=20, plot_size=(8, 6))
        fig = plt.gcf()
        fig.axes[0].set_title(f"SHAP summary residual - {ch} (Hybrid S5)", fontweight="bold")
        save(fig, f"h05_shap_summary_{ch.replace('-', '').lower()}.png", out_dir=H_FIG, dpi=H_DPI)


# ---------------------------------------------------------------------------
# README_hybrid.md (seluruh angka diambil dari tabel hasil run ini)
# ---------------------------------------------------------------------------
def write_readme(info, met, met_ex, dm, best, season, shap_tab, checks_df):
    one = met[met["protokol"] == "one-step"].copy()
    one["model_spesifikasi"] = np.where(one["spesifikasi"] == "-", one["model"],
                                        one["model"] + " " + one["spesifikasi"])
    show = one[["channel", "model_spesifikasi", "RMSE", "NRMSE", "R2", "MAPE"]]
    multi = met[met["protokol"] != "one-step"][["channel", "model", "RMSE", "NRMSE", "R2", "MAPE"]]
    fmt = ("", "", "", ",.0f", ".4f", ".4f", ".4f")

    season_short = season.groupby("channel", sort=False)["keputusan"].first()
    seas_tab = season[["channel", "periode", "siklus_penuh_latih", "acf_detrended", "batas_acf",
                       "lolos_acf", "aicc_tren_saja", "aicc_dengan_musiman", "lolos_aicc",
                       "lolos_keduanya"]]

    # Ringkasan per channel + peringatan
    lines, warn = [], []
    for ch in CHANNELS:
        m = one[one["channel"] == ch].set_index("model_spesifikasi")
        hy = m.loc["Hybrid S5"]
        comp = {k: m.loc[k, "RMSE"] for k in ("XGB murni S5", "Holt-Winters murni", ARIMA_NAME)}
        beaten = [k for k, v in comp.items() if hy["RMSE"] < v]
        not_beaten = [k for k in comp if k not in beaten]
        b1, b2 = best[ch]
        r = dm[(dm["channel"] == ch) & (dm["jenis"] == "terbaik vs ke-2")].iloc[0]
        lines.append(
            f"- **{ch}**: model terbaik menurut RMSE uji = **{b1}** (RMSE {m.loc[b1, 'RMSE']:,.0f}, "
            f"R2 {m.loc[b1, 'R2']:.3f}); peringkat ke-2 = {b2} (RMSE {m.loc[b2, 'RMSE']:,.0f}). "
            f"DM terbaik vs ke-2: statistik {r.DM_HLN:.3f}, p = {r.p_value:.3f} -> "
            + ("**signifikan** pada 5%." if r.p_value < 0.05 else "**tidak signifikan** pada 5%.")
            + f" Hybrid S5: RMSE {hy['RMSE']:,.0f}, R2 {hy['R2']:.3f}; lebih akurat daripada "
            + (", ".join(beaten) if beaten else "tidak satu pun pembanding")
            + (f"; kalah dari {', '.join(not_beaten)}." if not_beaten else "."))
        if not_beaten or hy["R2"] < R2_NEAR_ZERO:
            reason = []
            if not_beaten:
                reason.append(f"hybrid S5 tidak lebih baik daripada {', '.join(not_beaten)}")
            if hy["R2"] < R2_NEAR_ZERO:
                reason.append(f"R2 hybrid S5 = {hy['R2']:.3f} (< {R2_NEAR_ZERO})")
            warn.append(f"- **{ch}**: {'; '.join(reason)}. Hasil SHAP untuk channel ini **tidak "
                        f"boleh ditafsirkan sebagai temuan substantif**.")

    dm_req = dm[dm["jenis"] == "wajib (PPT)"][["channel", "model_1", "model_2", "n",
                                               "rata2_selisih_loss", "DM_HLN", "p_value",
                                               "lebih_akurat", "signifikan_5%"]]
    top = shap_tab[shap_tab["peringkat"] <= 5]
    top_lines = [f"- **{ch}** ({int(t['n_pohon'].iloc[0])} pohon): "
                 + "; ".join(f"{r.peringkat}. `{r.fitur}` ({r.kelompok}, {r.mean_abs_shap:,.0f} USD = "
                             f"{r.persen_rata2_abs_residual:.1f}% rata-rata |residual|)"
                             for _, r in t.iterrows())
                 for ch, t in top.groupby("channel", sort=False)]
    hy_hp = met[(met["model"] == "Hybrid") & (met["spesifikasi"] == "S5")][["channel", "hyperparameter"]]
    n_rows = int(met.loc[met["model"] == "Hybrid", "n_baris_latih_xgb"].iloc[0])

    txt = f"""# Model Hybrid Holt-Winters-XGBoost — Sales Channel Analytics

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
`metrics()`), `src/run_hybrid.py` (alur utama). `random_state = {RANDOM_STATE}`.

## 2. Ringkasan metode

- **Data & pembagian waktu**: minggu kalender Senin-Minggu, {N_WEEKS} minggu per channel.
  Latih = {info['latih']}; uji = {info['uji']}. Data uji hanya dipakai untuk evaluasi akhir.
- **Fitur** (semua dari minggu t-1 atau lebih awal untuk memprediksi minggu t):
  Lag (t-1, t-2, t-4); Customer Purchase (pelanggan unik, jumlah pesanan, total kuantitas,
  `avg_qty_per_order`, produk unik, toko unik, harga satuan rata-rata); Promotion (rata-rata
  diskon, porsi pesanan dengan diskon > median latih = {info['median_diskon_latih']});
  Operations (hari order→ship, ship→delivery, procured→order, gudang aktif, tim sales aktif).
  `avg_qty_per_order` = rata-rata kuantitas per pesanan, **bukan** jumlah item keranjang
  (1 baris = 1 pesanan = 1 produk).
- **Hybrid**: (a) Holt-Winters aditif (level + tren; musiman hanya jika terdeteksi) dilatih pada
  minggu latih; (b) residual = aktual − prediksi HW; (c) XGBoost memprediksi residual dari lag
  residual (t-1, t-2, t-4) + kelompok fitur sesuai spesifikasi; (d) prediksi = HW + residual.
- **Spesifikasi** (S3 & S4 tidak kumulatif): S1 Lag; S2 Lag + Customer Purchase; S3 Lag +
  Promotion; S4 Lag + Operations; S5 Full Model. "Lag" = lag residual (hybrid) atau lag
  penjualan (XGBoost murni).
- **Pembanding**: XGBoost murni S1-S5 (target penjualan), Holt-Winters murni, {ARIMA_NAME}.
- **Tuning** (data latih saja): RandomizedSearchCV 20 kandidat, TimeSeriesSplit 3-fold, skor
  MAPE; learning_rate {{0.01, 0.05, 0.1}}, max_depth {{3, 5, 7}}, reg_alpha {{0, 0.1, 1}},
  reg_lambda {{1, 5, 10}}; n_estimators = 500 + early stopping 30 dengan 20% akhir data latih
  (fold) sebagai validasi. Baris latih XGBoost = {n_rows} minggu (minggu awal tanpa lag-4 dibuang).
- **Evaluasi**: RMSE, NRMSE (RMSE / rata-rata penjualan uji), R2, MAPE; uji Diebold-Mariano
  (loss kuadrat, h = 1, koreksi Harvey-Leybourne-Newbold, distribusi t dengan n-1 df).

## 3. Keputusan desain

1. **Protokol uji one-step-ahead.** Parameter Holt-Winters dan {ARIMA_NAME} diestimasi sekali
   pada minggu 1-{N_TRAIN} lalu dibekukan. Untuk tiap minggu uji t, state diperbarui dengan
   penjualan aktual s.d. t-1 (HW: model dibangun ulang dengan state awal & parameter latih,
   `optimized=False`; ARIMA: `results.append(..., refit=False)`), lalu memprediksi t. Residual
   minggu t-1 di data uji = aktual(t-1) − prediksi HW(t-1) yang sudah tersedia saat itu. HW murni
   dan ARIMA diperlakukan identik. **Sensitivitas**: versi multi-step statis (fit sekali,
   ramalan {N_TEST} minggu sekaligus) untuk HW murni dan ARIMA (Tabel 4.3).
2. **Deteksi musiman.** Periode 52 tidak dipakai (102 minggu < 2 siklus). Kandidat
   {SEASON_CANDIDATES} (semuanya ≥ 2 siklus penuh). Musiman dipakai hanya jika (i) ACF deret latih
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
{chr(10).join(f'- {ch}: {season_short[ch]}' for ch in CHANNELS)}

{seas_tab.to_markdown(index=False, floatfmt='.3f')}

### 4.2 Metrik data uji (one-step-ahead, {N_TEST} minggu)

{show.to_markdown(index=False, floatfmt=fmt[1:])}

### 4.3 Sensitivitas: multi-step statis (HW murni & ARIMA)

{multi.to_markdown(index=False, floatfmt=fmt[1:])}

### 4.4 Sensitivitas: tanpa minggu 136 (parsial, {info['hari_tercakup_minggu_136']} hari)

{met_ex.to_markdown(index=False, floatfmt=fmt[1:])}

### 4.5 Uji Diebold-Mariano (loss kuadrat, h = 1, HLN)
DM negatif → model_1 lebih akurat. **n uji hanya {N_TEST} minggu, sehingga daya uji rendah**:
selisih akurasi yang nyata pun bisa tidak signifikan.

{dm_req.to_markdown(index=False, floatfmt='.4f')}

### 4.6 Model terbaik per channel dan signifikansinya
{chr(10).join(lines)}

Catatan: "terbaik" dipilih dengan melihat data uji, jadi bersifat deskriptif, bukan prosedur
pemilihan model.

### 4.7 Hyperparameter terpilih (Hybrid S5)

{hy_hp.to_markdown(index=False)}

Semua hyperparameter (setiap model × spesifikasi) ada di `tables/metrics_all.csv`.

### 4.8 SHAP (XGBoost residual, Hybrid S5)
**SHAP di sini menjelaskan komponen residual (penjualan − Holt-Winters), bukan penjualan
total.** Dihitung pada semua baris latih + uji yang dipakai model.

{chr(10).join(top_lines)}

## 5. Peringatan interpretasi
{chr(10).join(warn) if warn else '- Tidak ada channel yang memicu peringatan.'}

(Peringatan dipicu bila hybrid S5 tidak lebih akurat daripada XGBoost murni S5, Holt-Winters
murni, **atau** {ARIMA_NAME}, atau bila R2 hybrid S5 < {R2_NEAR_ZERO}.)

## 6. Keterbatasan

- **Residual latih in-sample, residual uji out-of-sample.** Residual latih berasal dari HW yang
  parameternya diestimasi pada data yang sama, sehingga cenderung lebih kecil/halus daripada
  residual uji. XGBoost dilatih pada distribusi residual yang sedikit berbeda dari yang dihadapi
  saat uji. Lag residual dalam fold CV juga memakai HW yang diestimasi pada seluruh 102 minggu
  latih (bukan per fold); ini hanya memengaruhi tuning, bukan data uji.
- **Minggu parsial.** Minggu 1 hanya mencakup {info['hari_tercakup_minggu_1']} hari dan minggu
  136 (data uji) hanya {info['hari_tercakup_minggu_136']} hari, sehingga penjualannya rendah
  secara mekanis. Pembagian 136 minggu mengikuti PPT; Tabel 4.4 menunjukkan metrik tanpa
  minggu 136.
- **Daya uji DM rendah** (n = {N_TEST}).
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
"""
    (H_OUT / "README_hybrid.md").write_text(txt, encoding="utf-8")


# ---------------------------------------------------------------------------
def main():
    panel, info, base = prepare()
    met, pred, models = run_models(panel, base)
    met.to_csv(H_TAB / "metrics_all.csv", index=False)
    pred.to_csv(H_TAB / "predictions_test.csv", index=False)

    # Sensitivitas pelaporan: metrik tanpa minggu 136 (minggu parsial)
    rows = []
    keep = pred[pred["week"] < N_WEEKS]
    model_cols = [c for c in pred.columns if c not in ("channel", "week", "period", "actual",
                                                      "Holt-Winters (komponen hybrid)")]
    for ch in CHANNELS:
        p = keep[keep["channel"] == ch]
        for c in model_cols:
            rows.append({"channel": ch, "model": c, **{k: v for k, v in metrics(p["actual"], p[c]).items()
                                                       if k in ("RMSE", "NRMSE", "R2", "MAPE")}})
    met_ex = pd.DataFrame(rows)
    met_ex.to_csv(H_TAB / "metrics_tanpa_minggu136.csv", index=False)

    dm, best = dm_tests(pred, met)
    shap_tab, svs = run_shap(panel, models)

    fig_metric_by_spec(met, "R2", "h01_r2_per_spesifikasi.png",
                       "R² data uji per channel dan spesifikasi", "R² (uji)")
    fig_metric_by_spec(met, "NRMSE", "h02_nrmse_per_spesifikasi.png",
                       "NRMSE data uji per channel dan spesifikasi (lebih rendah = lebih akurat)",
                       "NRMSE (uji)")
    fig_actual_vs_pred(pred)
    fig_shap(shap_tab, svs)

    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(H_TAB / "anti_leak_checks.csv", index=False)
    (H_TAB / "data_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    season = pd.read_csv(H_TAB / "seasonality_decision.csv")
    write_readme(info, met, met_ex, dm, best, season, shap_tab, checks_df)

    # Ringkasan akhir di layar
    print("\n" + "=" * 78 + "\nRINGKASAN: model terbaik per channel (RMSE uji, protokol one-step)")
    for ch in CHANNELS:
        b1, b2 = best[ch]
        r = dm[(dm["channel"] == ch) & (dm["jenis"] == "terbaik vs ke-2")].iloc[0]
        print(f"{ch:<12} terbaik: {b1:<22} ke-2: {b2:<22} DM={r.DM_HLN:7.3f} p={r.p_value:.3f} "
              + ("(signifikan)" if r.p_value < 0.05 else "(tidak signifikan)"))
    print("\nUji DM wajib (Hybrid S5 vs pembanding):")
    print(dm[dm["jenis"] == "wajib (PPT)"][["channel", "model_2", "DM_HLN", "p_value",
                                            "lebih_akurat"]].round(4).to_string(index=False))
    print(f"\nPengecekan anti-bocor lulus: {len(checks_df)}")
    print(f"README: {H_OUT / 'README_hybrid.md'}")


if __name__ == "__main__":
    main()
