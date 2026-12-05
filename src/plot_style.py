"""Shared matplotlib style so every saved figure looks the same."""
import matplotlib

matplotlib.use("Agg")          # save PNGs without opening a window
import matplotlib.pyplot as plt  # noqa: E402

# Colour-blind-checked categorical palette, always used in this order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Each channel keeps the same colour in every chart.
CHANNEL_COLORS = dict(zip(["LinkedIn", "Referral", "Company Website", "Agency", "Job Board"], PALETTE))
CRITICAL = "#d03b3b"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
})
