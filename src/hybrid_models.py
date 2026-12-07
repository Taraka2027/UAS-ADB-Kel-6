"""
hybrid_models.py
Komponen model hybrid Holt-Winters-XGBoost dan pembandingnya.

PROTOKOL PREDIKSI DATA UJI: one-step-ahead.
  Parameter Holt-Winters dan ARIMA diestimasi SEKALI pada minggu 1-102 lalu
  dibekukan. Untuk tiap minggu uji t, state model diperbarui dengan penjualan
  aktual s.d. minggu t-1, lalu memprediksi minggu t.
  - Holt-Winters: model dibangun ulang pada seluruh deret dengan
    initialization_method="known" (state awal dari fit latih) dan
    fit(optimized=False) memakai parameter pemulusan dari fit latih. Nilai
    fittedvalues-nya = prediksi one-step. Pada minggu 1-102 hasilnya diuji
    (assert) identik dengan fittedvalues fit latih.
  - ARIMA: results.append(data_uji, refit=False) lalu get_prediction one-step.
  - Pengecekan tanpa look-ahead: deret aktual setelah minggu k diganti nilai
    acak/ekstrem; prediksi s.d. minggu k harus tidak berubah.
  Versi multi-step statis (forecast 34 minggu sekaligus) dihitung untuk
  Holt-Winters murni dan ARIMA sebagai analisis sensitivitas.
"""
import importlib
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf

from config import CV_SPLITS, N_ITER, PARAM_DIST, RANDOM_STATE
from hybrid_config import (ACF_Z, ARIMA_ORDER, MIN_FULL_CYCLES, N_TRAIN, SEASON_CANDIDATES)
from xgb_wrapper import XGBEarlyStop

# metrics() dipakai ulang dari pipeline lama (RMSE, NRMSE, R2, MAE, MAPE)
metrics = importlib.import_module("04_model").metrics


# ---------------------------------------------------------------------------
# Holt-Winters
# ---------------------------------------------------------------------------
def _hw_kwargs(m):
    return dict(trend="add", seasonal="add" if m else None, seasonal_periods=m)


def fit_hw(y_tr, m=None):
    """Holt-Winters aditif: level + tren (+ musiman periode m bila m tidak None)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ExponentialSmoothing(np.asarray(y_tr, float), initialization_method="estimated",
                                    **_hw_kwargs(m)).fit()


def detect_seasonality(y_tr):
    """Musiman dipakai hanya jika (i) ACF deret latih yang sudah di-detrend pada
    lag = periode melewati batas 1,96/sqrt(n), DAN (ii) AICc model dengan
    musiman < AICc model tren saja. Kandidat periode wajib >= 2 siklus penuh.
    Bila beberapa kandidat lolos, dipilih AICc terkecil."""
    y_tr = np.asarray(y_tr, float)
    n = len(y_tr)
    t = np.arange(n)
    detr = y_tr - np.polyval(np.polyfit(t, y_tr, 1), t)  # buang tren linear
    max_lag = max(SEASON_CANDIDATES)
    r = acf(detr, nlags=max_lag, fft=False)
    bound = ACF_Z / np.sqrt(n)
    aicc_trend = fit_hw(y_tr, None).aicc
    rows = []
    for m in SEASON_CANDIDATES:
        cycles = n // m
        eligible = cycles >= MIN_FULL_CYCLES
        aicc_s = fit_hw(y_tr, m).aicc if eligible else np.nan
        acf_ok = bool(eligible and r[m] > bound)
        aicc_ok = bool(eligible and aicc_s < aicc_trend)
        rows.append({"periode": m, "siklus_penuh_latih": cycles, "memenuhi_min_siklus": eligible,
                     "acf_detrended": float(r[m]), "batas_acf": float(bound), "lolos_acf": acf_ok,
                     "aicc_tren_saja": float(aicc_trend), "aicc_dengan_musiman": float(aicc_s),
                     "lolos_aicc": aicc_ok, "lolos_keduanya": acf_ok and aicc_ok})
    tab = pd.DataFrame(rows)
    passed = tab[tab["lolos_keduanya"]]
    m_sel = None if passed.empty else int(passed.loc[passed["aicc_dengan_musiman"].idxmin(), "periode"])
    return m_sel, tab


def hw_one_step(res_tr, y_all, m):
    """Prediksi one-step untuk seluruh deret dengan parameter latih yang dibekukan."""
    p = res_tr.params
    init = dict(initial_level=p["initial_level"], initial_trend=p["initial_trend"])
    smooth = dict(smoothing_level=p["smoothing_level"], smoothing_trend=p["smoothing_trend"])
    if m:
        init["initial_seasonal"] = p["initial_seasons"]
        smooth["smoothing_seasonal"] = p["smoothing_seasonal"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(np.asarray(y_all, float), initialization_method="known",
                                     **_hw_kwargs(m), **init)
        pred = np.asarray(model.fit(optimized=False, **smooth).fittedvalues)
    # Pada minggu latih harus identik dengan fitted value fit latih
    assert np.allclose(pred[:N_TRAIN], res_tr.fittedvalues, rtol=1e-9, atol=1e-6)
    return pred


# ---------------------------------------------------------------------------
# ARIMA (order tetap)
# ---------------------------------------------------------------------------
def fit_arima(y_tr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(np.asarray(y_tr, float), order=ARIMA_ORDER, trend="c").fit()


def arima_one_step(res_tr, y_all):
    """Prediksi one-step minggu 103-136; parameter latih dibekukan (refit=False)."""
    y_all = np.asarray(y_all, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = res_tr.append(y_all[N_TRAIN:], refit=False)
        pred = full.get_prediction(start=N_TRAIN, end=len(y_all) - 1).predicted_mean
    assert np.allclose(full.params, res_tr.params)  # parameter tidak berubah
    return np.asarray(pred)


def assert_no_lookahead(predict_fn, y_all, k, n_check=None):
    """Anti-bocor: ubah aktual mulai minggu indeks k (0-based) menjadi nilai
    ekstrem; prediksi untuk indeks <= k harus tetap sama (prediksi minggu k
    hanya boleh memakai aktual s.d. minggu k-1)."""
    y_all = np.asarray(y_all, float)
    base = predict_fn(y_all)
    pert = y_all.copy()
    pert[k:] = pert[k:] * 50 + 1e7
    alt = predict_fn(pert)
    # predict_fn mengembalikan prediksi minggu uji saja (indeks N_TRAIN..)
    upto = k - N_TRAIN + 1 if n_check is None else n_check
    assert np.allclose(base[:upto], alt[:upto]), "Prediksi memakai data masa depan!"
    assert not np.allclose(base[upto:], alt[upto:]), "Uji perturbasi tidak efektif"
    return True


# ---------------------------------------------------------------------------
# XGBoost residual (bagian ML dari hybrid)
# ---------------------------------------------------------------------------
class ResidualXGB(BaseEstimator, RegressorMixin):
    """Komponen XGBoost pada hybrid.

    X harus memuat kolom offset 'hw_pred' (prediksi Holt-Winters minggu yang
    sama; untuk data latih = fitted in-sample, untuk data uji = one-step).
    Target internal = y - hw_pred (residual), dipelajari oleh XGBEarlyStop
    (early stopping pada 20% akhir data latih yang sedang dipakai).
    predict() mengembalikan hw_pred + prediksi residual (skala penjualan),
    sehingga skor MAPE di RandomizedSearchCV dihitung pada skala penjualan.
    MAPE langsung pada residual tidak stabil karena residual bisa mendekati 0.
    Kolom offset tidak dipakai sebagai fitur XGBoost."""

    def __init__(self, learning_rate=0.1, max_depth=3, reg_alpha=0.0, reg_lambda=1.0,
                 offset_col="hw_pred"):
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.offset_col = offset_col

    def _split(self, X):
        X = pd.DataFrame(X)
        return X.drop(columns=self.offset_col), X[self.offset_col].to_numpy(float)

    def fit(self, X, y):
        Xf, off = self._split(X)
        self.inner_ = XGBEarlyStop(learning_rate=self.learning_rate, max_depth=self.max_depth,
                                   reg_alpha=self.reg_alpha, reg_lambda=self.reg_lambda)
        self.inner_.fit(Xf, np.asarray(y, float) - off)
        self.best_n_estimators_ = self.inner_.best_n_estimators_
        self.feature_names_in_ = np.array(Xf.columns)
        return self

    def predict_residual(self, X):
        Xf, _ = self._split(X)
        return self.inner_.predict(Xf)

    def predict(self, X):
        Xf, off = self._split(X)
        return off + self.inner_.predict(Xf)


def tune(estimator, X_tr, y_tr):
    """RandomizedSearchCV 20 kandidat, TimeSeriesSplit 3-fold, skor MAPE.
    HANYA menerima data latih."""
    search = RandomizedSearchCV(
        estimator, param_distributions=PARAM_DIST, n_iter=N_ITER,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS), scoring="neg_mean_absolute_percentage_error",
        refit=True, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_tr, y_tr)
    return search


# ---------------------------------------------------------------------------
# Uji Diebold-Mariano (loss kuadrat, h=1, koreksi Harvey-Leybourne-Newbold)
# ---------------------------------------------------------------------------
def diebold_mariano(actual, pred1, pred2, h=1):
    """d_t = e1_t^2 - e2_t^2. DM negatif -> model 1 lebih akurat.
    Statistik HLN dibandingkan dengan distribusi t (n-1 df), dua sisi."""
    actual = np.asarray(actual, float)
    d = (actual - np.asarray(pred1)) ** 2 - (actual - np.asarray(pred2)) ** 2
    n = len(d)
    dbar = d.mean()
    # varians jangka panjang: autokovarians lag 0..h-1 (h=1 -> hanya lag 0)
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    lrv = gamma[0] + 2 * sum(gamma[1:])
    dm = dbar / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"n": n, "rata2_selisih_loss": float(dbar), "DM_HLN": float(stat), "p_value": float(p)}
