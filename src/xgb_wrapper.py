"""
xgb_wrapper.py
XGBRegressor dengan early stopping yang aman dari kebocoran data.

Early stopping (n_estimators=500, patience 30) butuh set validasi. Set
validasi diambil dari 20% observasi TERAKHIR (berurutan waktu) di dalam data
latih yang sedang dipakai (fold CV atau seluruh periode latih), sehingga
periode uji tidak pernah disentuh. Setelah jumlah pohon optimal ditemukan,
model dilatih ulang pada seluruh data latih tersebut dengan jumlah pohon itu.

Kelas ini sengaja berada di modul terpisah supaya model yang disimpan dengan
joblib di 04_model.py bisa dimuat lagi di 05_shap.py.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from xgboost import XGBRegressor

from config import EARLY_STOPPING, ES_VALID_FRAC, N_ESTIMATORS, RANDOM_STATE


class XGBEarlyStop(BaseEstimator, RegressorMixin):
    """XGBRegressor dengan early stopping pada potongan akhir data latih."""

    def __init__(self, learning_rate=0.1, max_depth=3, reg_alpha=0.0, reg_lambda=1.0,
                 n_estimators=N_ESTIMATORS, early_stopping_rounds=EARLY_STOPPING,
                 valid_frac=ES_VALID_FRAC, random_state=RANDOM_STATE):
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.valid_frac = valid_frac
        self.random_state = random_state

    def _make(self, n_estimators, early_stopping_rounds=None):
        return XGBRegressor(
            objective="reg:squarederror", n_estimators=n_estimators,
            learning_rate=self.learning_rate, max_depth=self.max_depth,
            reg_alpha=self.reg_alpha, reg_lambda=self.reg_lambda,
            early_stopping_rounds=early_stopping_rounds, eval_metric="rmse",
            random_state=self.random_state, n_jobs=1)

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y, dtype=float)
        n_val = max(2, int(round(len(X) * self.valid_frac)))
        es = self._make(self.n_estimators, self.early_stopping_rounds)
        es.fit(X.iloc[:-n_val], y[:-n_val], eval_set=[(X.iloc[-n_val:], y[-n_val:])],
               verbose=False)
        self.best_n_estimators_ = int(es.best_iteration) + 1
        # Latih ulang pada seluruh data latih dengan jumlah pohon optimal
        self.model_ = self._make(self.best_n_estimators_)
        self.model_.fit(X, y, verbose=False)
        self.feature_names_in_ = np.array(X.columns)
        return self

    def predict(self, X):
        return self.model_.predict(pd.DataFrame(X))
