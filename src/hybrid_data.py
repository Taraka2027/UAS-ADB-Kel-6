"""
hybrid_data.py
Membangun panel mingguan channel x minggu (136 minggu kalender) untuk model
hybrid, memakai ulang:
  - data/sales_clean.csv dari 01_load_clean.py (dijalankan otomatis bila belum ada)
  - aggregate_by() dari 03_features.py

Fitur lag dibuat di make_lags() dengan groupby(channel).shift(k), k >= 1, dan
diverifikasi ulang oleh check_lags() (pengecekan anti-bocor).
"""
import importlib

import numpy as np
import pandas as pd

from hybrid_config import CHANNELS, CLEAN_CSV, FREQ, LAG_SPEC, N_TRAIN, N_WEEKS

_load_clean = importlib.import_module("01_load_clean")
_features = importlib.import_module("03_features")

DATE_COLS = ["ProcuredDate", "OrderDate", "ShipDate", "DeliveryDate"]
COUNT_COLS = ["sales", "n_customers", "n_orders", "total_qty", "n_products", "n_stores",
              "n_warehouses", "n_salesteams"]
MEAN_COLS = ["avg_qty_per_order", "avg_unit_price", "avg_discount", "share_high_disc",
             "avg_order_to_ship", "avg_ship_to_deliver", "avg_procure_to_order"]


def load_clean():
    if not CLEAN_CSV.exists():
        _load_clean.main()
    return pd.read_csv(CLEAN_CSV, parse_dates=DATE_COLS)


def build_weekly(df):
    """Agregat mingguan (belum di-lag) untuk 136 minggu kalender.

    Mengembalikan (panel, info). Panel berindeks (channel, period) dan memuat
    kolom 'week' (1..136) serta 'split' ('train' untuk minggu 1-102)."""
    aggregate_by = _features.aggregate_by
    periods = pd.period_range(df["OrderDate"].min(), df["OrderDate"].max(), freq=FREQ)
    assert len(periods) == N_WEEKS, f"Jumlah minggu {len(periods)} != {N_WEEKS}"
    test_start = periods[N_TRAIN]  # minggu ke-103

    by_order = aggregate_by(df, "OrderDate", FREQ, dict(
        sales=("Sales", "sum"),
        n_customers=("_CustomerID", "nunique"),
        n_orders=("OrderNumber", "count"),
        total_qty=("Order Quantity", "sum"),
        avg_qty_per_order=("Order Quantity", "mean"),
        n_products=("_ProductID", "nunique"),
        n_stores=("_StoreID", "nunique"),
        avg_unit_price=("Unit Price", "mean"),
        avg_discount=("Discount Applied", "mean"),
        avg_procure_to_order=("days_procure_to_order", "mean"),
        n_warehouses=("WarehouseCode", "nunique"),
        n_salesteams=("_SalesTeamID", "nunique"),
    ), periods)
    # Lead time menurut tanggal KEJADIAN (dikirim / diterima pada minggu itu),
    # sama seperti pipeline lama: informasinya sudah diketahui di akhir minggu.
    by_ship = aggregate_by(df, "ShipDate", FREQ,
                           dict(avg_order_to_ship=("days_order_to_ship", "mean")), periods)
    by_deliv = aggregate_by(df, "DeliveryDate", FREQ,
                            dict(avg_ship_to_deliver=("days_ship_to_deliver", "mean")), periods)

    # Ambang diskon tinggi = median Discount Applied pesanan DATA LATIH saja
    train_orders = df[df["OrderDate"] < test_start.start_time]
    assert train_orders["OrderDate"].dt.to_period(FREQ).max() <= periods[N_TRAIN - 1]
    disc_median = float(train_orders["Discount Applied"].median())
    high = aggregate_by(df.assign(high=(df["Discount Applied"] > disc_median).astype(float)),
                        "OrderDate", FREQ, dict(share_high_disc=("high", "mean")), periods)

    panel = by_order.join(by_ship).join(by_deliv).join(high).sort_index()
    panel[COUNT_COLS] = panel[COUNT_COLS].fillna(0)
    # Rata-rata kosong diisi nilai minggu sebelumnya (hanya informasi masa lalu)
    n_missing = int(panel[MEAN_COLS].isna().sum().sum())
    panel[MEAN_COLS] = panel.groupby(level="Sales Channel")[MEAN_COLS].ffill()

    week_of = {p: i + 1 for i, p in enumerate(periods)}
    panel["week"] = [week_of[p] for p in panel.index.get_level_values("period")]
    panel["split"] = np.where(panel["week"] <= N_TRAIN, "train", "test")

    first, last = periods[0], periods[-1]
    dmin, dmax = df["OrderDate"].min().normalize(), df["OrderDate"].max().normalize()
    info = {
        "periode_pertama": str(first), "periode_terakhir": str(last),
        "hari_tercakup_minggu_1": int((first.end_time.normalize() - dmin).days + 1),
        "hari_tercakup_minggu_136": int((dmax - last.start_time.normalize()).days + 1),
        "latih": f"minggu 1-{N_TRAIN} ({periods[0]} s.d. {periods[N_TRAIN - 1]})",
        "uji": f"minggu {N_TRAIN + 1}-{N_WEEKS} ({test_start} s.d. {periods[-1]})",
        "median_diskon_latih": disc_median,
        "n_pesanan_untuk_median": len(train_orders),
        "sel_rata2_kosong_sebelum_ffill": n_missing,
    }
    return panel, info


def make_lags(panel, names):
    """Tambahkan fitur lag yang didefinisikan di LAG_SPEC: nama -> (kolom, k)."""
    out = panel.copy()
    for name in names:
        col, k = LAG_SPEC[name]
        assert k >= 1, f"{name}: lag harus >= 1"
        out[name] = out.groupby(level="Sales Channel")[col].shift(k)
    return out


def check_lags(panel, names):
    """Anti-bocor: setiap fitur harus sama persis dengan kolom dasarnya yang
    digeser k >= 1 minggu di dalam channel yang sama."""
    for name in names:
        col, k = LAG_SPEC[name]
        assert k >= 1, f"{name} memakai lag {k}"
        expected = panel.groupby(level="Sales Channel")[col].shift(k)
        same = (panel[name].isna() & expected.isna()) | np.isclose(panel[name], expected)
        assert bool(same.all()), f"{name} tidak sama dengan {col}.shift({k})"
    return True


def channel_frame(panel, ch):
    """Potongan panel satu channel, berurutan minggu 1..136."""
    d = panel.xs(ch, level="Sales Channel").sort_values("week")
    assert list(d["week"]) == list(range(1, N_WEEKS + 1))
    return d


__all__ = ["CHANNELS", "load_clean", "build_weekly", "make_lags", "check_lags", "channel_frame"]
