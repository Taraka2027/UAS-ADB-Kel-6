"""
04_model.py
Untuk SETIAP channel dan SETIAP dari 5 spesifikasi fitur:
  1. Tuning XGBoost (RandomizedSearchCV, 20 kandidat, TimeSeriesSplit 3-fold,
     skor MAPE) HANYA pada periode latih.
  2. Model terbaik dilatih ulang pada seluruh periode latih.
  3. Evaluasi pada periode uji (hold-out): RMSE, NRMSE, R2 (+ MAE, MAPE).
Pembanding robustness: ARIMA (orde dipilih dari data latih), naive
(penjualan minggu lalu apa adanya), dan rata-rata periode latih (konstan).
Diagnostik: autokorelasi lag-1 dan uji Ljung-Box pada penjualan periode latih
untuk melihat seberapa besar pola waktu yang memang bisa dipelajari.
Sensitivitas (tambahan, bukan metode utama): tuning tanpa early stopping
dengan n_estimators ikut dicari, lihat tune_no_early_stopping().

Early stopping (n_estimators=500, patience 30) dijelaskan di xgb_wrapper.py.
"""
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller
from xgboost import XGBRegressor

from config import (CHANNELS, CV_SPLITS, FULL_SPEC, MODEL_DIR, N_ITER, PANEL_CSV, PARAM_DIST,
                    RANDOM_STATE, SPECS, TAB_DIR)
from plot_style import CHANNEL_COLORS, INK_2, save
from xgb_wrapper import XGBEarlyStop


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "RMSE": rmse,
        "NRMSE": rmse / float(np.mean(y_true)),  # RMSE dibagi rata-rata penjualan aktual
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def spec_code(spec):
    return spec[1]  # "(a) Baseline" -> "a"


def tune_and_fit(X_tr, y_tr):
    search = RandomizedSearchCV(
        XGBEarlyStop(), param_distributions=PARAM_DIST, n_iter=N_ITER,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS), scoring="neg_mean_absolute_percentage_error",
        refit=True, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_tr, y_tr)
    return search


def tune_no_early_stopping(X_tr, y_tr):
    """ANALISIS SENSITIVITAS (bukan metode utama paper). Early stopping dengan
    set validasi kecil bisa berhenti sangat dini sehingga model hampir konstan.
    Di sini n_estimators ikut dicari oleh RandomizedSearchCV (tanpa early
    stopping) dengan CV dan skor yang sama, untuk melihat apakah fitur memberi
    sinyal bila model 'dipaksa' belajar lebih banyak pohon."""
    search = RandomizedSearchCV(
        XGBRegressor(objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=1),
        param_distributions={**PARAM_DIST, "n_estimators": [50, 100, 200, 500]}, n_iter=N_ITER,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS), scoring="neg_mean_absolute_percentage_error",
        refit=True, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_tr, y_tr)
    return search


def fit_arima(y_tr, y_te):
    """ARIMA: d dari uji ADF (p<0,05 -> d=0, selain itu d=1), lalu p,q (0..3)
    dipilih dengan AIC terkecil. Semua dipilih dari data latih saja.
    Prediksi uji:
      - one-step  : tiap minggu uji diprediksi memakai data aktual s.d. minggu
                    sebelumnya, parameter TETAP dari data latih (setara dengan
                    informasi yang dipakai XGBoost: lag 1 minggu).
      - multi-step: ramalan 36 minggu sekaligus dari akhir periode latih."""
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_p = float(adfuller(y_tr, autolag="AIC")[1])
        d = 0 if adf_p < 0.05 else 1
        trend = "c" if d == 0 else "n"
        for p in range(4):
            for q in range(4):
                try:
                    res = ARIMA(y_tr, order=(p, d, q), trend=trend).fit()
                except Exception:
                    continue
                if best is None or res.aic < best[1].aic:
                    best = ((p, d, q), res)
        order, res = best
        full = res.append(y_te, refit=False)
        one_step = full.get_prediction(start=len(y_tr), end=len(y_tr) + len(y_te) - 1).predicted_mean
        multi = res.forecast(steps=len(y_te))
    return {"order": order, "adf_p": adf_p, "aic": float(res.aic),
            "one_step": np.asarray(one_step), "multi_step": np.asarray(multi)}


def main():
    panel = pd.read_csv(PANEL_CSV)
    metric_rows, hp_rows, bench_rows, pred_frames, cv_rows, diag_rows = [], [], [], [], [], []
    sens_rows = []

    for ch in CHANNELS:
        d = panel[panel["channel"] == ch].sort_values("period")
        tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
        y_tr, y_te = tr["sales"].to_numpy(), te["sales"].to_numpy()
        preds = te[["channel", "period", "period_start"]].copy()
        preds["actual"] = y_te
        print(f"\n===== {ch}: latih {len(tr)} minggu, uji {len(te)} minggu =====")

        # Diagnostik pola waktu pada data latih
        lb = acorr_ljungbox(y_tr, lags=[4, 8], return_df=True)
        diag_rows.append({"channel": ch, "rata2_latih": y_tr.mean(), "sd_latih": y_tr.std(ddof=1),
                          "koef_variasi_latih": y_tr.std(ddof=1) / y_tr.mean(),
                          "autokorelasi_lag1": float(acf(y_tr, nlags=1)[1]),
                          "ljungbox_p_lag4": float(lb.loc[4, "lb_pvalue"]),
                          "ljungbox_p_lag8": float(lb.loc[8, "lb_pvalue"])})

        for spec, feats in SPECS.items():
            search = tune_and_fit(tr[feats], y_tr)
            model = search.best_estimator_
            yhat = model.predict(te[feats])
            m = metrics(y_te, yhat)
            m_tr = metrics(y_tr, model.predict(tr[feats]))
            metric_rows.append({"channel": ch, "spesifikasi": spec, "n_fitur": len(feats), **m,
                                "RMSE_latih": m_tr["RMSE"], "R2_latih": m_tr["R2"],
                                "CV_MAPE": -search.best_score_})
            hp_rows.append({"channel": ch, "spesifikasi": spec, **search.best_params_,
                            "n_estimators_terpilih": model.best_n_estimators_,
                            "CV_MAPE_terbaik": -search.best_score_})
            cv = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score",
                                                   "rank_test_score"]]
            cv.insert(0, "spesifikasi", spec)
            cv.insert(0, "channel", ch)
            cv_rows.append(cv)
            preds[f"xgb_{spec_code(spec)}"] = yhat
            joblib.dump({"model": model, "features": feats},
                        MODEL_DIR / f"xgb_{ch}_{spec_code(spec)}.joblib")
            print(f"{spec:<48} RMSE={m['RMSE']:>11,.0f} NRMSE={m['NRMSE']:.3f} R2={m['R2']:>7.3f} "
                  f"| params={search.best_params_} n_trees={model.best_n_estimators_}")

            # Sensitivitas: tanpa early stopping, n_estimators ikut di-tuning
            s_search = tune_no_early_stopping(tr[feats], y_tr)
            s_model = s_search.best_estimator_
            s_m = metrics(y_te, s_model.predict(te[feats]))
            sens_rows.append({"channel": ch, "spesifikasi": spec, **s_m,
                              "R2_latih": metrics(y_tr, s_model.predict(tr[feats]))["R2"],
                              "CV_MAPE": -s_search.best_score_, **s_search.best_params_})
            joblib.dump({"model": s_model, "features": feats},
                        MODEL_DIR / f"xgbsens_{ch}_{spec_code(spec)}.joblib")

        # --- Pembanding: naive & ARIMA ---
        naive = te["sales_lag1"].to_numpy()
        mean_fc = np.full(len(y_te), y_tr.mean())
        ar = fit_arima(y_tr, y_te)
        preds["naive_lag1"] = naive
        preds["mean_train"] = mean_fc
        preds["arima_one_step"] = ar["one_step"]
        preds["arima_multi_step"] = ar["multi_step"]
        for name, yhat, info in [
            ("Naive (penjualan minggu lalu)", naive, ""),
            ("Rata-rata periode latih (konstan)", mean_fc, ""),
            (f"ARIMA{ar['order']} one-step", ar["one_step"], f"ADF p={ar['adf_p']:.3f}; AIC={ar['aic']:.1f}"),
            (f"ARIMA{ar['order']} multi-step", ar["multi_step"], f"ADF p={ar['adf_p']:.3f}; AIC={ar['aic']:.1f}"),
        ]:
            m = metrics(y_te, yhat)
            bench_rows.append({"channel": ch, "model": name, **m, "keterangan": info})
            print(f"{name:<48} RMSE={m['RMSE']:>11,.0f} NRMSE={m['NRMSE']:.3f} R2={m['R2']:>7.3f}")
        pred_frames.append(preds)

    # --- Simpan tabel ---
    met = pd.DataFrame(metric_rows)
    met.to_csv(TAB_DIR / "04_metrics_xgb.csv", index=False)
    hp = pd.DataFrame(hp_rows)
    hp.to_csv(TAB_DIR / "04_hyperparameter_terpilih.csv", index=False)
    bench = pd.DataFrame(bench_rows)
    bench.to_csv(TAB_DIR / "04_metrics_pembanding_arima_naive.csv", index=False)
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(TAB_DIR / "04_sensitivitas_tanpa_early_stopping.csv", index=False)
    print("\nSensitivitas tanpa early stopping (NRMSE uji):")
    print(sens.pivot(index="channel", columns="spesifikasi", values="NRMSE")
          .reindex(CHANNELS).round(4).to_string())
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(TAB_DIR / "04_diagnostik_autokorelasi_latih.csv", index=False)
    print("\nDiagnostik autokorelasi (periode latih):")
    print(diag.round(4).to_string(index=False))
    pred = pd.concat(pred_frames, ignore_index=True)
    pred.to_csv(TAB_DIR / "04_prediksi_periode_uji.csv", index=False)
    cvres = pd.concat(cv_rows, ignore_index=True)
    cvres["params"] = cvres["params"].apply(json.dumps)
    cvres.to_csv(TAB_DIR / "04_cv_results_semua_kandidat.csv", index=False)

    # --- Gambar: aktual vs prediksi pada periode uji ---
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for ax, ch in zip(axes, CHANNELS):
        p = pred[pred["channel"] == ch]
        x = pd.to_datetime(p["period_start"])
        ax.plot(x, p["actual"] / 1e3, color=CHANNEL_COLORS[ch], linewidth=2.2, label="Aktual")
        ax.plot(x, p["xgb_e"] / 1e3, color="#0b0b0b", linewidth=1.4, label="XGBoost Full Model")
        ax.plot(x, p["xgb_a"] / 1e3, color=INK_2, linewidth=1.2, linestyle="--",
                label="XGBoost Baseline")
        ax.plot(x, p["arima_one_step"] / 1e3, color="#6250d6", linewidth=1.2, linestyle=":",
                label="ARIMA one-step")
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_ylabel("Ribu USD")
        ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.suptitle("Aktual vs prediksi pada periode uji (hold-out)", fontweight="bold", y=1.02)
    save(fig, "fig06_aktual_vs_prediksi_uji.png")

    # --- Gambar: NRMSE per channel per spesifikasi ---
    piv = met.pivot(index="channel", columns="spesifikasi", values="NRMSE").reindex(CHANNELS)
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.15
    greys = ["#c3c2b7", "#9a998f", "#74736b", "#52514e", "#0b0b0b"]
    for i, spec in enumerate(SPECS):
        ax.bar(np.arange(len(CHANNELS)) + (i - 2) * width, piv[spec], width * 0.9,
               color=greys[i], label=spec)
    ax.set_xticks(np.arange(len(CHANNELS)), CHANNELS)
    ax.set_ylabel("NRMSE (periode uji)")
    ax.set_title("NRMSE per channel dan spesifikasi (lebih rendah = lebih akurat)")
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    save(fig, "fig07_nrmse_per_channel_spesifikasi.png")

    print("\nTabel NRMSE (periode uji):")
    print(piv.round(4).to_string())
    print(f"\nFull Model = {FULL_SPEC}")


if __name__ == "__main__":
    main()
