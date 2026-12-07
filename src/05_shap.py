"""
05_shap.py
Interpretasi model dengan SHAP (TreeExplainer):
  - mean |SHAP| per fitur untuk SETIAP spesifikasi dan SETIAP channel
  - SHAP summary plot (beeswarm) per channel untuk Full Model
  - tabel mean |SHAP| Full Model per channel + per kelompok fitur

SHAP dihitung pada seluruh observasi panel (latih + uji). Ini hanya
penjelasan model yang sudah dilatih (tidak ada pelatihan ulang), jadi tidak
menimbulkan kebocoran.

Catatan interpretasi: bila early stopping memilih sangat sedikit pohon,
prediksi model hampir konstan dan nilai SHAP menjadi sangat kecil. Karena itu
tabel juga mencatat jumlah pohon dan mean |SHAP| relatif terhadap rata-rata
penjualan.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import CHANNELS, FEATURE_GROUP, FULL_SPEC, MODEL_DIR, PANEL_CSV, SPECS, TAB_DIR
from plot_style import save
import xgb_wrapper  # noqa: F401  (agar kelas XGBEarlyStop dikenali saat joblib.load)


def main():
    panel = pd.read_csv(PANEL_CSV)
    rows = []
    full_shap = {}

    for ch in CHANNELS:
        d = panel[panel["channel"] == ch].sort_values("period")
        mean_sales = d["sales"].mean()
        for spec, feats in SPECS.items():
            bundle = joblib.load(MODEL_DIR / f"xgb_{ch}_{spec[1]}.joblib")
            wrapper = bundle["model"]
            X = d[feats]
            explainer = shap.TreeExplainer(wrapper.model_)
            sv = explainer(X)
            mabs = np.abs(sv.values).mean(axis=0)
            for f, v in zip(feats, mabs):
                rows.append({"channel": ch, "spesifikasi": spec, "fitur": f,
                             "kelompok": FEATURE_GROUP[f], "mean_abs_shap": float(v),
                             "mean_abs_shap_%_rata2_penjualan": float(v / mean_sales * 100),
                             "n_pohon": wrapper.best_n_estimators_})
            if spec == FULL_SPEC:
                full_shap[ch] = sv

    res = pd.DataFrame(rows)
    res["peringkat"] = (res.groupby(["channel", "spesifikasi"])["mean_abs_shap"]
                        .rank(ascending=False, method="first").astype(int))
    res = res.sort_values(["channel", "spesifikasi", "peringkat"])
    res.to_csv(TAB_DIR / "05_mean_abs_shap_semua_spesifikasi.csv", index=False)

    full = res[res["spesifikasi"] == FULL_SPEC]
    wide = full.pivot(index="fitur", columns="channel", values="mean_abs_shap")[CHANNELS]
    wide.insert(0, "kelompok", wide.index.map(FEATURE_GROUP))
    wide = wide.sort_values(CHANNELS[0], ascending=False)
    wide.round(2).to_csv(TAB_DIR / "05_mean_abs_shap_full_model.csv")

    group = full.groupby(["channel", "kelompok"])["mean_abs_shap"].sum().unstack()
    group = group.reindex(CHANNELS)[["Baseline", "Customer Purchase", "Promotion", "Operations"]]
    group_share = group.div(group.sum(axis=1), axis=0) * 100
    group.round(2).to_csv(TAB_DIR / "05_shap_per_kelompok_full_model.csv")
    group_share.round(2).to_csv(TAB_DIR / "05_shap_porsi_kelompok_full_model_persen.csv")

    top5 = full[full["peringkat"] <= 5][["channel", "peringkat", "fitur", "kelompok",
                                         "mean_abs_shap", "mean_abs_shap_%_rata2_penjualan",
                                         "n_pohon"]]
    top5.to_csv(TAB_DIR / "05_top5_fitur_full_model.csv", index=False)
    print("5 fitur terpenting (Full Model):")
    print(top5.round(3).to_string(index=False))
    print("\nPorsi mean |SHAP| per kelompok fitur (%):")
    print(group_share.round(1).to_string())

    # --- Sensitivitas: Full Model tanpa early stopping (lihat 04_model.py) ---
    sens_rows = []
    for ch in CHANNELS:
        d = panel[panel["channel"] == ch].sort_values("period")
        bundle = joblib.load(MODEL_DIR / f"xgbsens_{ch}_{FULL_SPEC[1]}.joblib")
        feats = bundle["features"]
        sv = shap.TreeExplainer(bundle["model"])(d[feats])
        for f, v in zip(feats, np.abs(sv.values).mean(axis=0)):
            sens_rows.append({"channel": ch, "fitur": f, "kelompok": FEATURE_GROUP[f],
                              "mean_abs_shap": float(v),
                              "mean_abs_shap_%_rata2_penjualan": float(v / d["sales"].mean() * 100),
                              "n_pohon": bundle["model"].n_estimators})
    sens = pd.DataFrame(sens_rows)
    sens["peringkat"] = (sens.groupby("channel")["mean_abs_shap"]
                         .rank(ascending=False, method="first").astype(int))
    sens = sens.sort_values(["channel", "peringkat"])
    sens.to_csv(TAB_DIR / "05_sensitivitas_mean_abs_shap_full_model.csv", index=False)
    sens_group = sens.groupby(["channel", "kelompok"])["mean_abs_shap"].sum().unstack()
    sens_group = sens_group.reindex(CHANNELS)[["Baseline", "Customer Purchase", "Promotion",
                                               "Operations"]]
    (sens_group.div(sens_group.sum(axis=1), axis=0) * 100).round(2).to_csv(
        TAB_DIR / "05_sensitivitas_shap_porsi_kelompok_persen.csv")
    print("\n[Sensitivitas tanpa early stopping] 5 fitur terpenting (Full Model):")
    print(sens[sens["peringkat"] <= 5].round(3).to_string(index=False))

    # --- SHAP summary plot per channel (Full Model) ---
    for ch, sv in full_shap.items():
        plt.figure()
        shap.summary_plot(sv, show=False, max_display=15, plot_size=(8, 6))
        fig = plt.gcf()
        n_trees = int(full.loc[full["channel"] == ch, "n_pohon"].iloc[0])
        fig.axes[0].set_title(f"SHAP summary - {ch} (Full Model, {n_trees} pohon)",
                              fontweight="bold")
        save(fig, f"fig08_shap_summary_{ch.replace('-', '').lower()}.png")

    # --- Bar mean |SHAP| (Full Model), 4 panel ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, ch in zip(axes.ravel(), CHANNELS):
        s = full[full["channel"] == ch].sort_values("mean_abs_shap").tail(10)
        ax.barh(s["fitur"], s["mean_abs_shap"], color="#2a78d6", height=0.6)
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_xlabel("mean |SHAP| (USD)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("10 fitur dengan mean |SHAP| terbesar - Full Model", fontweight="bold")
    save(fig, "fig09_mean_abs_shap_full_model.png")


if __name__ == "__main__":
    main()
