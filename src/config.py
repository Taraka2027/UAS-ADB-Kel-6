"""
config.py
Konfigurasi bersama untuk seluruh pipeline (path, random_state, definisi
kelompok fitur, dan lima spesifikasi model). Semua skrip mengimpor file ini
agar pengaturan konsisten dan hasil bisa direproduksi.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Path proyek
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "US_Regional_Sales_Data.csv"
CLEAN_CSV = DATA_DIR / "sales_clean.csv"
PANEL_CSV = DATA_DIR / "panel_features.csv"

OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
GRANULARITY_JSON = TAB_DIR / "granularity_decision.json"

for d in (DATA_DIR, FIG_DIR, TAB_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# Urutan channel dipakai konsisten di semua tabel dan gambar
CHANNELS = ["In-Store", "Online", "Distributor", "Wholesale"]

# ---------------------------------------------------------------------------
# Aturan cek kelayakan granularitas (dipakai di 02_eda.py)
# Sebuah granularitas dianggap layak bila, untuk SETIAP channel:
#   - proporsi periode kosong (0 pesanan) <= MAX_EMPTY_SHARE, dan
#   - median jumlah pesanan per periode >= MIN_MEDIAN_ORDERS, dan
#   - jumlah observasi (periode) >= MIN_PERIODS (agar split latih/uji dan
#     3-fold time-series CV masih masuk akal).
# Kandidat diperiksa dari yang paling rinci ke paling agregat; kandidat
# pertama yang lolos dipilih.
# ---------------------------------------------------------------------------
MAX_EMPTY_SHARE = 0.10
MIN_MEDIAN_ORDERS = 5
MIN_PERIODS = 60

# ---------------------------------------------------------------------------
# Pembagian waktu: sekitar 25-30% periode terakhir menjadi hold-out.
# Paper rujukan: 43 minggu latih + 14 minggu uji (~24,6% uji).
# ---------------------------------------------------------------------------
TEST_FRAC = 0.27

# ---------------------------------------------------------------------------
# Kelompok fitur. SEMUA fitur adalah nilai periode sebelumnya (t-1) supaya
# prediksi periode t hanya memakai informasi yang sudah tersedia.
# ---------------------------------------------------------------------------
BASELINE = ["sales_lag1"]

CUSTOMER_PURCHASE = [
    "n_customers_lag1",      # jumlah pelanggan unik
    "n_orders_lag1",         # jumlah pesanan
    "total_qty_lag1",        # total kuantitas
    "avg_basket_qty_lag1",   # rata-rata ukuran keranjang (unit per pesanan)
    "n_products_lag1",       # jumlah produk unik
    "n_stores_lag1",         # jumlah toko unik
    "avg_unit_price_lag1",   # rata-rata harga satuan
]

PROMOTION = [
    "avg_discount_lag1",       # rata-rata Discount Applied
    "share_high_disc_lag1",    # proporsi pesanan dengan diskon > median
]

# PENGGANTI kelompok "Competition" pada paper (data kompetitor tidak ada)
OPERATIONS = [
    "avg_order_to_ship_lag1",     # rata-rata hari OrderDate -> ShipDate
    "avg_ship_to_deliver_lag1",   # rata-rata hari ShipDate -> DeliveryDate
    "avg_procure_to_order_lag1",  # rata-rata hari ProcuredDate -> OrderDate
    "n_warehouses_lag1",          # jumlah gudang aktif
    "n_salesteams_lag1",          # jumlah tim sales aktif
]

# Lima spesifikasi bertingkat (mengikuti paper; (d) memakai Operations
# sebagai pengganti Competition)
SPECS = {
    "(a) Baseline": BASELINE,
    "(b) Baseline + Customer Purchase": BASELINE + CUSTOMER_PURCHASE,
    "(c) Baseline + Customer Purchase + Promotion": BASELINE + CUSTOMER_PURCHASE + PROMOTION,
    "(d) Baseline + Customer Purchase + Operations": BASELINE + CUSTOMER_PURCHASE + OPERATIONS,
    "(e) Full Model": BASELINE + CUSTOMER_PURCHASE + PROMOTION + OPERATIONS,
}
FULL_SPEC = "(e) Full Model"

FEATURE_GROUP = {f: "Baseline" for f in BASELINE}
FEATURE_GROUP.update({f: "Customer Purchase" for f in CUSTOMER_PURCHASE})
FEATURE_GROUP.update({f: "Promotion" for f in PROMOTION})
FEATURE_GROUP.update({f: "Operations" for f in OPERATIONS})

# ---------------------------------------------------------------------------
# Tuning XGBoost (sama dengan paper)
# ---------------------------------------------------------------------------
PARAM_DIST = {
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 5, 7],
    "reg_alpha": [0, 0.1, 1],
    "reg_lambda": [1, 5, 10],
}
N_ITER = 20
CV_SPLITS = 3
N_ESTIMATORS = 500
EARLY_STOPPING = 30
# Porsi akhir (berurutan waktu) dari data latih yang dipakai sebagai set
# validasi internal untuk early stopping
ES_VALID_FRAC = 0.2
