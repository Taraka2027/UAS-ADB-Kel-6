"""
hybrid_config.py
Konfigurasi khusus model hybrid Holt-Winters-XGBoost (spesifikasi PPT).
Konfigurasi umum (path data, channel, random_state, ruang tuning) diambil dari
config.py supaya konsisten dengan pipeline lama. Semua keluaran hybrid ditulis
ke outputs_hybrid/ sehingga hasil lama di outputs/ tidak tersentuh.
"""
from config import CHANNELS, CLEAN_CSV, RANDOM_STATE, ROOT  # noqa: F401  (dipakai modul lain)

# ---------------------------------------------------------------------------
# Folder keluaran (terpisah dari outputs/ lama)
# ---------------------------------------------------------------------------
H_OUT = ROOT / "outputs_hybrid"
H_FIG = H_OUT / "figures"
H_TAB = H_OUT / "tables"
H_MODEL = H_OUT / "models"
for d in (H_FIG, H_TAB, H_MODEL):
    d.mkdir(parents=True, exist_ok=True)
H_DPI = 200

# ---------------------------------------------------------------------------
# Pembagian waktu (PPT): minggu kalender Senin-Minggu, 136 minggu per channel.
# Minggu 1-102 = latih (75%), minggu 103-136 = uji (34 minggu).
# ---------------------------------------------------------------------------
FREQ = "W-SUN"
N_WEEKS = 136
N_TRAIN = 102
N_TEST = N_WEEKS - N_TRAIN

# ---------------------------------------------------------------------------
# Deteksi musiman Holt-Winters
# Periode 52 tidak dipakai (102 minggu latih < 2 siklus penuh).
# ---------------------------------------------------------------------------
SEASON_CANDIDATES = [4, 13, 26]
MIN_FULL_CYCLES = 2
ACF_Z = 1.96  # batas signifikansi ACF = 1,96 / sqrt(n)

# ARIMA pembanding: order TETAP (PPT)
ARIMA_ORDER = (1, 0, 1)

# ---------------------------------------------------------------------------
# Fitur. Setiap fitur didefinisikan sebagai (kolom dasar, lag k). Semua k >= 1
# sehingga minggu t hanya memakai informasi s.d. minggu t-1 (dicek dengan
# assert di hybrid_data.check_lags).
# ---------------------------------------------------------------------------
SALES_LAGS = {f"sales_lag{k}": ("sales", k) for k in (1, 2, 4)}
RESID_LAGS = {f"resid_lag{k}": ("resid", k) for k in (1, 2, 4)}

CUSTOMER_PURCHASE = {
    "n_customers_lag1": ("n_customers", 1),
    "n_orders_lag1": ("n_orders", 1),
    "total_qty_lag1": ("total_qty", 1),
    # Rata-rata kuantitas per pesanan. BUKAN jumlah item keranjang: di data ini
    # 1 baris = 1 pesanan = 1 produk, jadi tidak ada keranjang multi-produk.
    "avg_qty_per_order_lag1": ("avg_qty_per_order", 1),
    "n_products_lag1": ("n_products", 1),
    "n_stores_lag1": ("n_stores", 1),
    "avg_unit_price_lag1": ("avg_unit_price", 1),
}
PROMOTION = {
    "avg_discount_lag1": ("avg_discount", 1),
    "share_high_disc_lag1": ("share_high_disc", 1),  # median diskon dari data latih saja
}
OPERATIONS = {
    "avg_order_to_ship_lag1": ("avg_order_to_ship", 1),
    "avg_ship_to_deliver_lag1": ("avg_ship_to_deliver", 1),
    "avg_procure_to_order_lag1": ("avg_procure_to_order", 1),
    "n_warehouses_lag1": ("n_warehouses", 1),
    "n_salesteams_lag1": ("n_salesteams", 1),
}
LAG_SPEC = {**SALES_LAGS, **RESID_LAGS, **CUSTOMER_PURCHASE, **PROMOTION, **OPERATIONS}

GROUP_OF = {f: "Lag" for f in list(SALES_LAGS) + list(RESID_LAGS)}
GROUP_OF.update({f: "Customer Purchase" for f in CUSTOMER_PURCHASE})
GROUP_OF.update({f: "Promotion" for f in PROMOTION})
GROUP_OF.update({f: "Operations" for f in OPERATIONS})

CP, PR, OP = list(CUSTOMER_PURCHASE), list(PROMOTION), list(OPERATIONS)
# Lima spesifikasi (PPT). S3 dan S4 TIDAK kumulatif: Baseline + satu kelompok.
# "Lag" = lag residual untuk hybrid, lag penjualan untuk XGBoost murni.
SPEC_GROUPS = {
    "S1": ("Baseline", []),
    "S2": ("Baseline + Customer Purchase", CP),
    "S3": ("Baseline + Promotion", PR),
    "S4": ("Baseline + Operations", OP),
    "S5": ("Full Model", CP + PR + OP),
}


def spec_features(spec, model):
    """Daftar fitur untuk spesifikasi S1-S5; model = 'hybrid' atau 'xgb'."""
    lags = list(RESID_LAGS) if model == "hybrid" else list(SALES_LAGS)
    return lags + SPEC_GROUPS[spec][1]


ALL_FEATURES = list(LAG_SPEC)
