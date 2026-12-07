"""
02_eda.py
Eksplorasi data:
  1. Tabel 2 laporan (nama atribut, deskripsi, rentang/satuan)
  2. Ringkasan dan distribusi pesanan per channel
  3. Tren penjualan per channel dari waktu ke waktu
  4. Boxplot diskon dan harga satuan per channel
  5. CEK KELAYAKAN GRANULARITAS -> keputusan disimpan ke
     outputs/tables/granularity_decision.json dan dipakai 03_features.py

Semua gambar PNG 300 dpi di outputs/figures/, tabel CSV di outputs/tables/.
"""
import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

from config import (CHANNELS, CLEAN_CSV, GRANULARITY_JSON, MAX_EMPTY_SHARE, MIN_MEDIAN_ORDERS,
                    MIN_PERIODS, TAB_DIR)
from plot_style import CHANNEL_COLORS, INK_2, save

DATE_COLS = ["ProcuredDate", "OrderDate", "ShipDate", "DeliveryDate"]

# Frekuensi periode pandas: minggu Senin-Minggu dan bulan kalender
FREQ = {"minggu": "W-SUN", "bulan": "M"}


def load():
    return pd.read_csv(CLEAN_CSV, parse_dates=DATE_COLS)


# ---------------------------------------------------------------------------
# 1. Tabel 2: deskripsi atribut
# ---------------------------------------------------------------------------
DESKRIPSI = {
    "OrderNumber": ("Nomor unik pesanan", "kode teks"),
    "Sales Channel": ("Saluran penjualan", "kategori"),
    "WarehouseCode": ("Kode gudang asal pengiriman", "kategori"),
    "ProcuredDate": ("Tanggal pengadaan barang", "tanggal"),
    "OrderDate": ("Tanggal pesanan dibuat", "tanggal"),
    "ShipDate": ("Tanggal pengiriman", "tanggal"),
    "DeliveryDate": ("Tanggal barang diterima", "tanggal"),
    "CurrencyCode": ("Mata uang transaksi", "kategori"),
    "_SalesTeamID": ("ID tim sales", "ID (kategori)"),
    "_CustomerID": ("ID pelanggan", "ID (kategori)"),
    "_StoreID": ("ID toko", "ID (kategori)"),
    "_ProductID": ("ID produk", "ID (kategori)"),
    "Order Quantity": ("Jumlah unit yang dipesan", "unit"),
    "Discount Applied": ("Proporsi diskon yang diberikan", "proporsi (0-1)"),
    "Unit Cost": ("Biaya pokok per unit", "USD per unit"),
    "Unit Price": ("Harga jual per unit sebelum diskon", "USD per unit"),
    "Sales": ("[Turunan] Order Quantity x Unit Price x (1 - Discount Applied)", "USD"),
    "Profit": ("[Turunan] Sales - Order Quantity x Unit Cost", "USD"),
}


def attribute_table(df):
    rows = []
    for col, (desc, unit) in DESKRIPSI.items():
        s = df[col]
        if col in DATE_COLS:
            rentang = f"{s.min().date()} s.d. {s.max().date()}"
        elif pd.api.types.is_numeric_dtype(s) and not col.startswith("_"):
            fmt = "{:,.3f}" if col == "Discount Applied" else "{:,.2f}"
            rentang = f"{fmt.format(s.min())} s.d. {fmt.format(s.max())}"
        elif col.startswith("_"):
            rentang = f"{s.min()} s.d. {s.max()} ({s.nunique()} nilai unik)"
        else:
            vals = s.unique()
            rentang = ", ".join(map(str, vals)) if len(vals) <= 6 else f"{len(vals)} nilai unik"
        rows.append({"Atribut": col, "Deskripsi": desc, "Rentang / nilai": rentang, "Satuan": unit})
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB_DIR / "02_table2_atribut.csv", index=False)
    print("\nTabel 2 - Deskripsi atribut")
    print(tab.to_string(index=False))


# ---------------------------------------------------------------------------
# 2. Ringkasan per channel
# ---------------------------------------------------------------------------
def channel_summary(df):
    g = df.groupby("Sales Channel")
    summ = pd.DataFrame({
        "jumlah_pesanan": g.size(),
        "porsi_pesanan_%": g.size() / len(df) * 100,
        "total_penjualan_usd": g["Sales"].sum(),
        "porsi_penjualan_%": g["Sales"].sum() / df["Sales"].sum() * 100,
        "total_laba_usd": g["Profit"].sum(),
        "margin_laba_%": g["Profit"].sum() / g["Sales"].sum() * 100,
        "rata2_kuantitas": g["Order Quantity"].mean(),
        "rata2_diskon": g["Discount Applied"].mean(),
        "rata2_harga_satuan": g["Unit Price"].mean(),
        "rata2_penjualan_per_pesanan": g["Sales"].mean(),
        "pelanggan_unik": g["_CustomerID"].nunique(),
        "toko_unik": g["_StoreID"].nunique(),
        "produk_unik": g["_ProductID"].nunique(),
    }).reindex(CHANNELS).round(3)
    summ.to_csv(TAB_DIR / "02_channel_summary.csv")
    print("\nRingkasan per channel")
    print(summ.T.to_string(float_format=lambda v: f"{v:,.3f}"))
    return summ


def fig_orders_per_channel(summ):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    vals = summ["jumlah_pesanan"]
    bars = ax.bar(vals.index, vals.values, width=0.6,
                  color=[CHANNEL_COLORS[c] for c in vals.index])
    for b, (n, p) in zip(bars, zip(vals.values, summ["porsi_pesanan_%"].values)):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{n:,} ({p:.1f}%)",
                ha="center", va="bottom", fontsize=9, color=INK_2)
    ax.set_title("Jumlah pesanan per channel")
    ax.set_ylabel("Jumlah pesanan")
    ax.grid(axis="x", visible=False)
    save(fig, "fig01_pesanan_per_channel.png")


# ---------------------------------------------------------------------------
# 3. Tren penjualan
# ---------------------------------------------------------------------------
def complete_periods(dates: pd.Series, freq: str) -> pd.PeriodIndex:
    """Hanya periode yang tercakup penuh oleh rentang data.
    Minggu/bulan pertama & terakhir yang terpotong dibuang agar penjualannya
    tidak tampak turun secara semu."""
    periods = pd.period_range(dates.min(), dates.max(), freq=freq)
    keep = [p for p in periods if p.start_time >= dates.min().normalize()
            and p.end_time.normalize() <= dates.max().normalize()]
    return pd.PeriodIndex(keep, freq=freq)


def fig_sales_trend(df):
    periods = complete_periods(df["OrderDate"], FREQ["minggu"])
    wk = (df.assign(p=df["OrderDate"].dt.to_period(FREQ["minggu"]))
            .groupby(["p", "Sales Channel"])["Sales"].sum().unstack()
            .reindex(index=periods, columns=CHANNELS).fillna(0))
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    x = wk.index.to_timestamp()
    for ax, ch in zip(axes, CHANNELS):
        ax.plot(x, wk[ch] / 1e3, color=CHANNEL_COLORS[ch], linewidth=1.0, alpha=0.45)
        ax.plot(x, wk[ch].rolling(4).mean() / 1e3, color=CHANNEL_COLORS[ch], linewidth=2)
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_ylabel("Ribu USD")
        ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    axes[0].text(1, 1.15, "garis tipis = mingguan, garis tebal = rata-rata bergerak 4 minggu",
                 transform=axes[0].transAxes, ha="right", fontsize=8, color=INK_2)
    fig.suptitle("Penjualan mingguan per channel", fontweight="bold")
    save(fig, "fig02_tren_penjualan_mingguan.png")

    mo = (df.assign(p=df["OrderDate"].dt.to_period("M"))
            .groupby(["p", "Sales Channel"])["Sales"].sum().unstack()
            .reindex(index=complete_periods(df["OrderDate"], "M"), columns=CHANNELS))
    fig, ax = plt.subplots(figsize=(9, 4))
    for ch in CHANNELS:
        ax.plot(mo.index.to_timestamp(), mo[ch] / 1e6, color=CHANNEL_COLORS[ch], label=ch,
                marker="o", markersize=3)
    ax.set_title("Penjualan bulanan per channel")
    ax.set_ylabel("Juta USD")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig03_tren_penjualan_bulanan.png")
    wk.to_csv(TAB_DIR / "02_penjualan_mingguan_per_channel.csv", index_label="minggu")


# ---------------------------------------------------------------------------
# 4. Boxplot diskon & harga
# ---------------------------------------------------------------------------
def fig_boxplots(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in [(axes[0], "Discount Applied", "Diskon per channel"),
                           (axes[1], "Unit Price", "Harga satuan per channel (USD)")]:
        data = [df.loc[df["Sales Channel"] == ch, col] for ch in CHANNELS]
        bp = ax.boxplot(data, tick_labels=CHANNELS, patch_artist=True, widths=0.55,
                        medianprops={"color": "#0b0b0b", "linewidth": 1.4},
                        flierprops={"markersize": 3, "markeredgecolor": INK_2})
        for patch, ch in zip(bp["boxes"], CHANNELS):
            patch.set_facecolor(CHANNEL_COLORS[ch])
            patch.set_alpha(0.6)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    save(fig, "fig04_boxplot_diskon_harga.png")


# ---------------------------------------------------------------------------
# 5. Cek kelayakan granularitas
# ---------------------------------------------------------------------------
# Kandidat dari paling rinci ke paling agregat. "entitas" = dimensi panel
# tambahan di dalam channel (None = satu deret waktu per channel).
CANDIDATES = [
    ("toko x minggu per channel", "minggu", "_StoreID"),
    ("gudang x minggu per channel", "minggu", "WarehouseCode"),
    ("minggu per channel", "minggu", None),
    ("bulan per channel", "bulan", None),
]


def granularity_stats(df, freq_name, entity):
    freq = FREQ[freq_name]
    periods = complete_periods(df["OrderDate"], freq)
    d = df.assign(p=df["OrderDate"].dt.to_period(freq))
    d = d[d["p"].isin(periods)]
    rows = []
    for ch in CHANNELS:
        dc = d[d["Sales Channel"] == ch]
        if entity is None:
            counts = dc.groupby("p").size().reindex(periods, fill_value=0)
        else:
            ents = df.loc[df["Sales Channel"] == ch, entity].unique()
            idx = pd.MultiIndex.from_product([ents, periods])
            counts = dc.groupby([entity, "p"]).size().reindex(idx, fill_value=0)
        rows.append({
            "channel": ch,
            "jumlah_periode": len(periods),
            "jumlah_observasi_panel": len(counts),
            "proporsi_kosong": float((counts == 0).mean()),
            "median_pesanan_per_sel": float(counts.median()),
            "rata2_pesanan_per_sel": float(counts.mean()),
            "min_pesanan_per_sel": int(counts.min()),
        })
    return pd.DataFrame(rows)


def granularity_check(df):
    print("\n=== CEK KELAYAKAN GRANULARITAS ===")
    print(f"Aturan: proporsi sel kosong <= {MAX_EMPTY_SHARE:.0%}, median pesanan/sel >= "
          f"{MIN_MEDIAN_ORDERS}, jumlah periode >= {MIN_PERIODS} (untuk setiap channel)")
    all_rows, chosen = [], None
    for name, freq_name, entity in CANDIDATES:
        st = granularity_stats(df, freq_name, entity)
        st.insert(0, "granularitas", name)
        ok = ((st["proporsi_kosong"] <= MAX_EMPTY_SHARE)
              & (st["median_pesanan_per_sel"] >= MIN_MEDIAN_ORDERS)
              & (st["jumlah_periode"] >= MIN_PERIODS))
        st["lolos"] = ok
        all_rows.append(st)
        print(f"\n-- {name}: {'LOLOS' if ok.all() else 'TIDAK LOLOS'}")
        print(st.drop(columns="granularitas").round(3).to_string(index=False))
        if chosen is None and ok.all():
            chosen = (name, freq_name, entity, st)
    table = pd.concat(all_rows, ignore_index=True)
    table.round(4).to_csv(TAB_DIR / "02_granularity_check.csv", index=False)

    if chosen is None:
        raise SystemExit("Tidak ada granularitas yang lolos aturan; periksa data.")
    name, freq_name, entity, st = chosen

    # Alasan keputusan disusun dari angka hasil perhitungan
    failed = table.loc[~table["lolos"]].groupby("granularitas", sort=False).agg(
        kosong_maks=("proporsi_kosong", "max"), median_min=("median_pesanan_per_sel", "min"))
    alasan = [f"Dipilih '{name}': kandidat paling rinci yang lolos aturan untuk semua channel."]
    for g, r in failed.iterrows():
        if CANDIDATES.index(next(c for c in CANDIDATES if c[0] == g)) < \
                CANDIDATES.index(next(c for c in CANDIDATES if c[0] == name)):
            alasan.append(f"'{g}' ditolak: proporsi sel kosong hingga {r.kosong_maks:.1%} dan "
                          f"median pesanan per sel serendah {r.median_min:.0f}.")
    alasan.append(f"Pada '{name}': proporsi periode kosong maksimum {st.proporsi_kosong.max():.1%}, "
                  f"median pesanan per periode minimum {st.median_pesanan_per_sel.min():.0f} "
                  f"(channel {st.loc[st.median_pesanan_per_sel.idxmin(), 'channel']}), "
                  f"{int(st.jumlah_periode.iloc[0])} periode lengkap per channel.")
    coarser = [c for c in CANDIDATES if CANDIDATES.index(c) > CANDIDATES.index(chosen[:3])]
    for cname, _, _ in coarser:
        n = int(table.loc[table["granularitas"] == cname, "jumlah_periode"].iloc[0])
        alasan.append(f"'{cname}' tidak dipakai karena hanya menghasilkan {n} periode per channel "
                      f"(terlalu sedikit untuk 3-fold time-series CV + hold-out).")

    decision = {
        "granularitas": name,
        "frekuensi": freq_name,
        "pandas_freq": FREQ[freq_name],
        "entitas": entity,
        "jumlah_periode_lengkap": int(st["jumlah_periode"].iloc[0]),
        "observasi_per_channel": dict(zip(st["channel"], st["jumlah_observasi_panel"].astype(int))),
        "alasan": alasan,
    }
    GRANULARITY_JSON.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nKEPUTUSAN:")
    for a in alasan:
        print(" -", a)
    print(f"Disimpan: {GRANULARITY_JSON}")

    # Gambar: distribusi jumlah pesanan per minggu dan per bulan per channel
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, freq_name_ in zip(axes, ["minggu", "bulan"]):
        periods = complete_periods(df["OrderDate"], FREQ[freq_name_])
        cnt = (df.assign(p=df["OrderDate"].dt.to_period(FREQ[freq_name_]))
                 .groupby(["p", "Sales Channel"]).size().unstack()
                 .reindex(index=periods, columns=CHANNELS).fillna(0))
        bp = ax.boxplot([cnt[c] for c in CHANNELS], tick_labels=CHANNELS, patch_artist=True,
                        widths=0.55, medianprops={"color": "#0b0b0b"})
        for patch, ch in zip(bp["boxes"], CHANNELS):
            patch.set_facecolor(CHANNEL_COLORS[ch])
            patch.set_alpha(0.6)
        ax.set_title(f"Pesanan per {freq_name_} ({len(periods)} {freq_name_} lengkap)")
        ax.set_ylabel("Jumlah pesanan")
        ax.grid(axis="x", visible=False)
    save(fig, "fig05_cek_granularitas.png")


def main():
    df = load()
    attribute_table(df)
    summ = channel_summary(df)
    fig_orders_per_channel(summ)
    fig_sales_trend(df)
    fig_boxplots(df)
    granularity_check(df)


if __name__ == "__main__":
    main()
