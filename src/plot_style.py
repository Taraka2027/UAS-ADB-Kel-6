"""
plot_style.py
Gaya grafik bersama: warna tetap per channel (warna mengikuti channel, bukan
peringkat), garis bantu tipis, dan penyimpanan PNG 300 dpi.
"""
import matplotlib

matplotlib.use("Agg")  # tanpa jendela GUI, supaya bisa dijalankan di terminal
import matplotlib.pyplot as plt

from config import CHANNELS, FIG_DIR

# Palet kategorikal tervalidasi (urutan tetap): biru, oranye, aqua, kuning
CHANNEL_COLORS = dict(zip(CHANNELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "font.size": 10,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def save(fig, name, out_dir=FIG_DIR, dpi=300):
    """Simpan gambar. Default (outputs/figures, 300 dpi) dipakai pipeline lama;
    pipeline hybrid memakai outputs_hybrid/figures dan 200 dpi."""
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Gambar disimpan: {path}")
    return path
