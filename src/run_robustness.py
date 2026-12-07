"""
run_robustness.py
Analisis ketahanan (UAS) untuk model hybrid Holt-Winters-XGBoost.

Menambahkan dua hal pada hasil UTS tanpa mengubah keluaran lama:
  1. Pembanding naif: "naif minggu lalu" (prediksi minggu t = aktual minggu t-1)
     dan "rata-rata latih" (rata-rata penjualan data latih, konstan).
  2. Evaluasi rolling-origin (expanding window) dengan 3 lipatan. Tiap lipatan
     melatih ulang SEMUA model (Holt-Winters, ARIMA, XGBoost, hybrid; deteksi
     musiman, median diskon, dan tuning) hanya dari minggu 1..T lalu menguji
     one-step-ahead pada 34 minggu berikutnya:
        lipatan 1: latih 1-68,  uji 69-102
        lipatan 2: latih 1-85,  uji 86-119
        lipatan 3: latih 1-102, uji 103-136  (= pembagian utama UTS)
     Lipatan 3 harus identik dengan outputs_hybrid/tables/metrics_all.csv
     (dicek di akhir skrip).

Jalankan dari folder proyek:
    python -m src.run_robustness
Keluaran: outputs_hybrid/tables/robustness_*.csv dan
          outputs_hybrid/figures/h06_robustness_nrmse_lipatan.png
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.holtwinters import ExponentialSmoothing  # noqa: E402

import hybrid_data as hd  # noqa: E402
from hybrid_config import (ALL_FEATURES, ARIMA_ORDER, CHANNELS, H_DPI, H_FIG, H_TAB,  # noqa: E402
                           N_WEEKS, SPEC_GROUPS, spec_features)
from hybrid_models import (ResidualXGB, detect_seasonality, diebold_mariano, fit_arima,  # noqa: E402
                           fit_hw, metrics, tune)
from plot_style import CHANNEL_COLORS, INK, INK_2, save  # noqa: E402
from xgb_wrapper import XGBEarlyStop  # noqa: E402

H = 34                       # panjang jendela uji tiap lipatan
ORIGINS = [68, 85, 102]      # akhir data latih tiap lipatan
SPECS = list(SPEC_GROUPS)
ARIMA_NAME = f"ARIMA{ARIMA_ORDER}"


def hw_one_step(res_tr, y, m, T):
    """Prediksi one-step Holt-Winters (parameter latih beku) untuk seluruh y."""
    p = res_tr.params
    init = dict(initial_level=p["initial_level"], initial_trend=p["initial_trend"])
    smooth = dict(smoothing_level=p["smoothing_level"], smoothing_trend=p["smoothing_trend"])
    kw = dict(trend="add", seasonal="add" if m else None, seasonal_periods=m)
    if m:
        init["initial_seasonal"] = p["initial_seasons"]
        smooth["smoothing_seasonal"] = p["smoothing_seasonal"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(np.asarray(y, float), initialization_method="known", **kw, **init)
        pred = np.asarray(model.fit(optimized=False, **smooth).fittedvalues)
    assert np.allclose(pred[:T], res_tr.fittedvalues, rtol=1e-9, atol=1e-6)
    return pred


def arima_one_step(res_tr, y, T):
    y = np.asarray(y, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = res_tr.append(y[T:], refit=False)
        pred = full.get_prediction(start=T, end=len(y) - 1).predicted_mean
    assert np.allclose(full.params, res_tr.params)
    return np.asarray(pred)


def run_fold(df, fold, T):
    hd.N_TRAIN = T                      # median diskon & split ikut lipatan ini
    panel, _ = hd.build_weekly(df)
    last = T + H
    panel["hw_pred"] = np.nan
    base, season_rows = {}, []
    for ch in CHANNELS:
        d = hd.channel_frame(panel, ch)
        y_all = d["sales"].to_numpy(float)[:last]   # tidak ada data setelah jendela uji
        y_tr = y_all[:T]
        m, tab = detect_seasonality(y_tr)
        tab.insert(0, "channel", ch)
        tab.insert(0, "lipatan", fold)
        tab["keputusan"] = f"musiman periode {m}" if m else "tanpa musiman (level + tren)"
        season_rows.append(tab)
        hw_res = fit_hw(y_tr, m)
        hw_pred = hw_one_step(hw_res, y_all, m, T)
        ar_res = fit_arima(y_tr)
        ar_pred = arima_one_step(ar_res, y_all, T)
        hw_full = np.full(N_WEEKS, np.nan)
        hw_full[:last] = hw_pred
        panel.loc[[(ch, p) for p in d.index], "hw_pred"] = hw_full
        base[ch] = dict(hw=hw_pred[T:], ar=ar_pred,
                        naive=y_all[T - 1:last - 1], mean=np.full(H, y_tr.mean()))
    panel["resid"] = panel["sales"] - panel["hw_pred"]
    panel = hd.make_lags(panel, ALL_FEATURES)
    hd.check_lags(panel, ALL_FEATURES)

    rows, preds = [], []
    for ch in CHANNELS:
        d = hd.channel_frame(panel, ch)
        feats_all = ALL_FEATURES + ["hw_pred"]
        tr = d[d["week"] <= T].dropna(subset=feats_all)
        te = d[(d["week"] > T) & (d["week"] <= last)]
        assert tr["week"].max() == T and len(te) == H and te[feats_all].notna().all().all()
        y_tr, y_te = tr["sales"].to_numpy(float), te["sales"].to_numpy(float)
        common = dict(lipatan=fold, akhir_latih=T, minggu_uji=f"{T + 1}-{last}", channel=ch)
        pr = pd.DataFrame({"lipatan": fold, "channel": ch, "week": te["week"].to_numpy(), "actual": y_te})
        for spec in SPECS:
            for model in ("Hybrid", "XGB murni"):
                if model == "Hybrid":
                    cols = spec_features(spec, "hybrid") + ["hw_pred"]
                    search = tune(ResidualXGB(), tr[cols], y_tr)
                    yhat = search.best_estimator_.predict(te[cols])
                else:
                    cols = spec_features(spec, "xgb")
                    search = tune(XGBEarlyStop(), tr[cols], y_tr)
                    yhat = search.best_estimator_.predict(te[cols])
                rows.append({**common, "model": model, "spesifikasi": spec,
                             **metrics(y_te, yhat),
                             "n_pohon": int(search.best_estimator_.best_n_estimators_)})
                pr[f"{model} {spec}"] = yhat
            print(f"  lipatan {fold} {ch} {spec} selesai", flush=True)
        for name, yhat in [("Holt-Winters murni", base[ch]["hw"]), (ARIMA_NAME, base[ch]["ar"]),
                           ("Naif minggu lalu", base[ch]["naive"]),
                           ("Rata-rata latih", base[ch]["mean"])]:
            rows.append({**common, "model": name, "spesifikasi": "-", **metrics(y_te, yhat),
                         "n_pohon": np.nan})
            pr[name] = yhat
        preds.append(pr)
    return rows, pd.concat(preds, ignore_index=True), pd.concat(season_rows)


def main():
    df = hd.load_clean()
    all_rows, all_pred, all_season = [], [], []
    for fold, T in enumerate(ORIGINS, start=1):
        print(f"=== Lipatan {fold}: latih 1-{T}, uji {T + 1}-{T + H} ===", flush=True)
        r, p, s = run_fold(df, fold, T)
        all_rows += r
        all_pred.append(p)
        all_season.append(s)
    hd.N_TRAIN = 102
    met = pd.DataFrame(all_rows)
    pred = pd.concat(all_pred, ignore_index=True)
    met["label"] = np.where(met["spesifikasi"] == "-", met["model"], met["model"] + " " + met["spesifikasi"])
    met.to_csv(H_TAB / "robustness_metrics.csv", index=False)
    pd.concat(all_season).to_csv(H_TAB / "robustness_seasonality.csv", index=False)
    pred.to_csv(H_TAB / "robustness_predictions.csv", index=False)

    # Ringkasan: rata-rata lintas lipatan untuk model utama
    keep = ["Hybrid S5", "XGB murni S5", "Hybrid S1", "XGB murni S1", "Holt-Winters murni",
            ARIMA_NAME, "Naif minggu lalu", "Rata-rata latih"]
    s = met[met["label"].isin(keep)].groupby(["channel", "label"])[["NRMSE", "R2"]].agg(["mean", "min", "max"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().to_csv(H_TAB / "robustness_summary.csv", index=False)

    # Model dengan RMSE terkecil per lipatan x channel (deskriptif) dan jumlah kemenangan
    best = met.loc[met.groupby(["lipatan", "channel"])["RMSE"].idxmin(), ["lipatan", "channel", "label", "RMSE", "NRMSE", "R2"]]
    best.to_csv(H_TAB / "robustness_best_per_fold.csv", index=False)

    # Diebold-Mariano per lipatan: Hybrid S5 vs pembanding
    dm_rows = []
    for (fold, ch), p in pred.groupby(["lipatan", "channel"]):
        for other in ["XGB murni S5", "Holt-Winters murni", ARIMA_NAME, "Naif minggu lalu"]:
            r = diebold_mariano(p["actual"], p["Hybrid S5"], p[other])
            dm_rows.append({"lipatan": fold, "channel": ch, "model_1": "Hybrid S5", "model_2": other, **r,
                            "lebih_akurat": "Hybrid S5" if r["rata2_selisih_loss"] < 0 else other,
                            "signifikan_5%": r["p_value"] < 0.05})
    pd.DataFrame(dm_rows).to_csv(H_TAB / "robustness_dm.csv", index=False)

    # Cek: lipatan 3 harus sama dengan hasil utama UTS
    ref = pd.read_csv(H_TAB / "metrics_all.csv")
    ref = ref[ref["protokol"] == "one-step"].copy()
    ref["label"] = np.where(ref["spesifikasi"] == "-", ref["model"], ref["model"] + " " + ref["spesifikasi"])
    f3 = met[met["lipatan"] == 3].merge(ref[["channel", "label", "RMSE", "R2"]], on=["channel", "label"],
                                         suffixes=("", "_utama"))
    f3["selisih_RMSE"] = (f3["RMSE"] - f3["RMSE_utama"]).abs()
    f3[["channel", "label", "RMSE", "RMSE_utama", "selisih_RMSE"]].to_csv(
        H_TAB / "robustness_cek_lipatan3.csv", index=False)
    print("Maks selisih RMSE lipatan 3 vs hasil utama:", float(f3["selisih_RMSE"].max()),
          "| baris dibandingkan:", len(f3))

    # Gambar: NRMSE per lipatan
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    style = {"Hybrid S5": (INK, "-", "o"), "XGB murni S5": (INK_2, "--", "s"),
             "Holt-Winters murni": ("#6250d6", ":", "^"), ARIMA_NAME: ("#c0392b", "-.", "D"),
             "Naif minggu lalu": ("#9a998f", "-", "x")}
    for ax, ch in zip(axes.ravel(), CHANNELS):
        for lab, (c, ls, mk) in style.items():
            q = met[(met["channel"] == ch) & (met["label"] == lab)].sort_values("lipatan")
            ax.plot(q["lipatan"], q["NRMSE"], color=c, linestyle=ls, marker=mk, label=lab)
        ax.set_xticks([1, 2, 3], ["1 (uji 69-102)", "2 (uji 86-119)", "3 (uji 103-136)"], fontsize=8)
        ax.set_title(ch, loc="left", fontsize=10, color=CHANNEL_COLORS[ch])
        ax.set_ylabel("NRMSE")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("NRMSE per lipatan rolling-origin (lebih rendah = lebih akurat)", fontweight="bold")
    save(fig, "h06_robustness_nrmse_lipatan.png", out_dir=H_FIG, dpi=H_DPI)


if __name__ == "__main__":
    main()
