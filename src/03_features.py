"""
03_features.py
Membangun panel sesuai granularitas yang dipilih di 02_eda.py (dibaca dari
outputs/tables/granularity_decision.json), lalu membuat fitur:
  - Baseline           : penjualan periode sebelumnya (lag 1)
  - Customer Purchase  : aktivitas pembelian periode sebelumnya
  - Promotion          : intensitas diskon periode sebelumnya
  - Operations         : (PENGGANTI Competition) lead time & sumber daya aktif
                         periode sebelumnya

ANTI KEBOCORAN DATA (data leakage):
  * Semua fitur adalah nilai periode t-1 untuk memprediksi penjualan periode t.
  * Lead time pengiriman/penerimaan dihitung berdasarkan TANGGAL KEJADIANNYA:
    "Order->Ship" dirata-rata dari pesanan yang DIKIRIM pada periode t-1, dan
    "Ship->Delivery" dari pesanan yang DITERIMA pada periode t-1. Kalau dihitung
    per tanggal pesanan, ShipDate/DeliveryDate pesanan minggu t-1 bisa jatuh
    setelah awal minggu t (belum diketahui saat prediksi dibuat).
  * Ambang "diskon di atas median" dihitung HANYA dari pesanan periode latih.
  * Pembagian latih/uji ditetapkan di sini dan disimpan sebagai kolom "split".

Keluaran: data/panel_features.csv, outputs/tables/03_*.csv
"""
import json

import numpy as np
import pandas as pd

from config import (CHANNELS, CLEAN_CSV, FEATURE_GROUP, GRANULARITY_JSON, PANEL_CSV, SPECS,
                    TAB_DIR, TEST_FRAC)

DATE_COLS = ["ProcuredDate", "OrderDate", "ShipDate", "DeliveryDate"]


def complete_periods(dates, freq):
    """Periode yang tercakup penuh oleh rentang OrderDate (sama seperti di 02_eda)."""
    periods = pd.period_range(dates.min(), dates.max(), freq=freq)
    keep = [p for p in periods if p.start_time >= dates.min().normalize()
            and p.end_time.normalize() <= dates.max().normalize()]
    return pd.PeriodIndex(keep, freq=freq)


def aggregate_by(df, date_col, freq, aggs, periods):
    """Agregasi per channel x periode berdasarkan kolom tanggal tertentu.
    Mengembalikan grid lengkap channel x periode (sel kosong = NaN)."""
    d = df.assign(period=df[date_col].dt.to_period(freq))
    out = d.groupby(["Sales Channel", "period"]).agg(**aggs)
    idx = pd.MultiIndex.from_product([CHANNELS, periods], names=["Sales Channel", "period"])
    return out.reindex(idx)


def main():
    decision = json.loads(GRANULARITY_JSON.read_text(encoding="utf-8"))
    freq = decision["pandas_freq"]
    if decision["entitas"] is not None:
        raise NotImplementedError("Pipeline ini disiapkan untuk panel satu deret per channel.")
    print(f"Granularitas: {decision['granularitas']} (freq pandas '{freq}')")

    df = pd.read_csv(CLEAN_CSV, parse_dates=DATE_COLS)
    periods = complete_periods(df["OrderDate"], freq)

    # --- 1. Agregat per periode berdasarkan TANGGAL PESANAN ---
    by_order = aggregate_by(df, "OrderDate", freq, dict(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        n_customers=("_CustomerID", "nunique"),
        n_orders=("OrderNumber", "count"),
        total_qty=("Order Quantity", "sum"),
        avg_basket_qty=("Order Quantity", "mean"),
        n_products=("_ProductID", "nunique"),
        n_stores=("_StoreID", "nunique"),
        avg_unit_price=("Unit Price", "mean"),
        avg_discount=("Discount Applied", "mean"),
        avg_procure_to_order=("days_procure_to_order", "mean"),
        n_warehouses=("WarehouseCode", "nunique"),
        n_salesteams=("_SalesTeamID", "nunique"),
    ), periods)
    # Periode tanpa pesanan: hitungan = 0, penjualan = 0
    count_cols = ["sales", "profit", "n_customers", "n_orders", "total_qty", "n_products",
                  "n_stores", "n_warehouses", "n_salesteams"]
    by_order[count_cols] = by_order[count_cols].fillna(0)

    # --- 2. Lead time berdasarkan tanggal kejadian (anti kebocoran) ---
    by_ship = aggregate_by(df, "ShipDate", freq,
                           dict(avg_order_to_ship=("days_order_to_ship", "mean")), periods)
    by_deliv = aggregate_by(df, "DeliveryDate", freq,
                            dict(avg_ship_to_deliver=("days_ship_to_deliver", "mean")), periods)
    panel = by_order.join(by_ship).join(by_deliv)

    # --- 3. Fitur lag 1 per channel ---
    # (share_high_disc dibuat di langkah 5 karena ambangnya butuh periode latih)
    base_cols = ["sales", "n_customers", "n_orders", "total_qty", "avg_basket_qty", "n_products",
                 "n_stores", "avg_unit_price", "avg_discount",
                 "avg_order_to_ship", "avg_ship_to_deliver", "avg_procure_to_order",
                 "n_warehouses", "n_salesteams"]
    panel = panel.sort_index()
    # Rata-rata yang kosong (tidak ada kejadian pada periode itu) diisi nilai
    # periode sebelumnya (forward fill) -> tetap hanya informasi masa lalu.
    # Sel di awal deret yang belum punya nilai sebelumnya tetap kosong.
    mean_cols = ["avg_basket_qty", "avg_unit_price", "avg_discount",
                 "avg_order_to_ship", "avg_ship_to_deliver", "avg_procure_to_order"]
    n_missing = int(panel[mean_cols].isna().sum().sum())
    panel[mean_cols] = panel.groupby(level="Sales Channel")[mean_cols].ffill()
    n_filled = n_missing - int(panel[mean_cols].isna().sum().sum())
    print(f"Sel rata-rata kosong: {n_missing}, diisi forward-fill: {n_filled}")

    lagged = panel.groupby(level="Sales Channel")[base_cols].shift(1)
    lagged.columns = [f"{c}_lag1" for c in base_cols]
    panel = panel[["sales", "profit"]].join(lagged)

    # --- 4. Tentukan periode efektif dan periode latih/uji ---
    # Periode efektif dimulai dari periode pertama di mana SEMUA fitur semua
    # channel sudah terisi (minggu awal belum punya lag / belum ada kejadian
    # kirim/terima). Tidak memakai backward fill karena itu berarti memakai
    # informasi masa depan.
    lag_cols = list(lagged.columns)
    complete = panel[lag_cols].notna().all(axis=1).groupby(level="period").all()
    first_ok = complete[complete].index.min()
    assert complete.loc[first_ok:].all(), "Ada fitur kosong di tengah deret"
    eff_periods = periods[periods >= first_ok]
    n_dropped = len(periods) - len(eff_periods)
    print(f"Periode lengkap: {len(periods)} | dibuang di awal (fitur lag belum tersedia): {n_dropped}")
    n_test = int(round(len(eff_periods) * TEST_FRAC))
    test_start = eff_periods[-n_test]
    train_periods = eff_periods[:-n_test]
    print(f"Periode efektif: {len(eff_periods)} | latih: {len(train_periods)} "
          f"({train_periods[0]} s.d. {train_periods[-1]}) | uji: {n_test} "
          f"({test_start} s.d. {eff_periods[-1]})")

    # --- 5. Promotion: ambang median diskon dari pesanan periode latih saja ---
    # Pesanan periode latih = pesanan dengan OrderDate sebelum awal periode uji
    train_orders = df[df["OrderDate"] < test_start.start_time]
    disc_median = float(train_orders["Discount Applied"].median())
    print(f"Median Discount Applied (pesanan periode latih): {disc_median}")
    high = aggregate_by(df.assign(high=(df["Discount Applied"] > disc_median).astype(float)),
                        "OrderDate", freq, dict(share_high_disc=("high", "mean")), periods)
    high = high.groupby(level="Sales Channel").ffill().groupby(level="Sales Channel").shift(1)
    panel = panel.join(high.rename(columns={"share_high_disc": "share_high_disc_lag1"}))

    panel = panel.reset_index()
    panel = panel[panel["period"].isin(eff_periods)].copy()
    panel["split"] = np.where(panel["period"] >= test_start, "test", "train")
    panel.insert(2, "period_start", panel["period"].dt.start_time.dt.date)
    panel = panel.rename(columns={"Sales Channel": "channel"})

    all_feats = SPECS["(e) Full Model"]
    assert panel[all_feats].notna().all().all(), "Masih ada fitur kosong"
    panel["period"] = panel["period"].astype(str)
    panel.to_csv(PANEL_CSV, index=False)
    print(f"Panel disimpan: {PANEL_CSV} ({len(panel)} baris)")

    # --- 6. Simpan & tabel ringkasan ---
    obs = (panel.groupby(["channel", "split"]).size().unstack()
           .reindex(CHANNELS)[["train", "test"]])
    obs["total"] = obs.sum(axis=1)
    obs["porsi_uji_%"] = (obs["test"] / obs["total"] * 100).round(1)
    obs["rata2_penjualan_latih"] = panel[panel.split == "train"].groupby("channel")["sales"].mean()
    obs["rata2_penjualan_uji"] = panel[panel.split == "test"].groupby("channel")["sales"].mean()
    obs.round(2).to_csv(TAB_DIR / "03_observasi_per_channel.csv")
    print(obs.round(2).to_string())

    feat_desc = pd.DataFrame({"fitur": all_feats,
                              "kelompok": [FEATURE_GROUP[f] for f in all_feats]})
    feat_desc.to_csv(TAB_DIR / "03_daftar_fitur.csv", index=False)

    split_info = {
        "granularitas": decision["granularitas"],
        "periode_efektif": len(eff_periods),
        "periode_latih": [str(train_periods[0]), str(train_periods[-1]), len(train_periods)],
        "periode_uji": [str(test_start), str(eff_periods[-1]), n_test],
        "test_frac_target": TEST_FRAC,
        "median_diskon_latih": disc_median,
        "sel_rata2_kosong": n_missing,
        "sel_rata2_forward_fill": n_filled,
        "periode_awal_dibuang": n_dropped,
    }
    (TAB_DIR / "03_split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    # Statistik deskriptif fitur (periode latih)
    desc = panel[panel.split == "train"].groupby("channel")[["sales"] + all_feats].mean().T
    desc[CHANNELS].round(3).to_csv(TAB_DIR / "03_rata2_fitur_latih_per_channel.csv")


if __name__ == "__main__":
    main()
