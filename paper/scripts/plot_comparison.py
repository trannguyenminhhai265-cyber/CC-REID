"""
Generate the backbone-comparison figure for main.tex, visualizing
Table~\\ref{tab:comparison} directly (values transcribed verbatim from that
table; nothing estimated or simulated).

Palette and mark conventions match plot_results.py / the project's dataviz
skill: fixed categorical hue order (blue, orange, aqua), recessive hairline
gridlines, ink tokens for text.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# --- chrome & ink (validated default palette, light surface) --------------
SURFACE   = "#fcfcfb"
INK_PRI   = "#0b0b0b"
INK_SEC   = "#52514e"
INK_MUTED = "#898781"
GRID      = "#e1e0d9"
AXIS      = "#c3c2b7"

BLUE   = "#2a78d6"   # slot 1: identification loss only (ResNet-50)
ORANGE = "#eb6834"   # slot 2: CAL (ResNet-50), Gu et al. (literature)
CRIMSON = "#d1495b"  # slot 3: CAL (ResNet-50), reproduced by us (independent rerun)
AQUA   = "#1baf7a"   # slot 4: CAL (CNN + transformer), this report

plt.rcParams.update({
    "font.size": 10,
    "text.color": INK_PRI,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SEC,
    "axes.titlecolor": INK_PRI,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

# --- values transcribed from Table~\ref{tab:comparison} -------------------
METHODS = [
    "identification loss only\n(ResNet-50)",
    "CAL, ResNet-50\n(Gu et al., literature)",
    "CAL, ResNet-50\n(reproduced, ours)",
    "CAL, CNN + transformer\n(this report)",
]
COLORS = [BLUE, ORANGE, CRIMSON, AQUA]

sc_top1 = [99.8, 100.0, 99.9, 100.0]
sc_map  = [97.9, 99.8, 98.5, 99.5]
cc_top1 = [45.6, 55.2, 46.4, 55.1]
cc_map  = [43.3, 55.8, 46.6, 55.1]

fig, (ax_sc, ax_cc) = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=160)

def grouped_bars(ax, series_a, series_b, label_a, label_b, ylim, title):
    x = np.arange(2)  # two metric groups: top-1, mAP
    n = len(METHODS)
    width = 0.18
    offsets = [(i - (n - 1) / 2) * width for i in range(n)]
    vals_top1 = series_a
    vals_map  = series_b
    for i in range(n):
        bx = x + offsets[i]
        heights = [vals_top1[i], vals_map[i]]
        bars = ax.bar(bx, heights, width=width, color=COLORS[i],
                       label=METHODS[i], edgecolor=SURFACE, linewidth=0.6)
        for rect, h in zip(bars, heights):
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6,
                     f"{h:.1f}", ha="center", va="bottom", fontsize=7,
                     color=INK_SEC, rotation=90 if ylim[1] > 90 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(["top-1", "mAP"])
    ax.set_ylim(*ylim)
    ax.set_ylabel("%")
    ax.set_title(title, color=INK_PRI, fontsize=11)

grouped_bars(ax_sc, sc_top1, sc_map, "top-1", "mAP", (90, 104),
             "Same-clothes (SC)")
grouped_bars(ax_cc, cc_top1, cc_map, "top-1", "mAP", (0, 66),
             "Clothes-changing (CC)")

handles, labels = ax_sc.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8,
           frameon=False, bbox_to_anchor=(0.5, -0.14))
fig.suptitle("Backbone comparison on PRCC (Table 1)", color=INK_PRI,
             fontsize=12)
fig.tight_layout(rect=[0, 0.14, 1, 0.95])
fig.savefig(os.path.join(OUT_DIR, "fig0_backbone_comparison.png"),
            bbox_inches="tight")
plt.close(fig)

print("wrote:", os.path.join(OUT_DIR, "fig0_backbone_comparison.png"))
