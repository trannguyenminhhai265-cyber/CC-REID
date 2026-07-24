"""
Generate the two headline figures for main.tex STRICTLY from log_data.py
(itself a verbatim transcription of the user's training log). No synthetic
or interpolated numbers are introduced anywhere in this script.

Palette and mark conventions follow the project's dataviz skill: fixed
categorical hue order (blue, orange, aqua), color+linestyle+marker-shape
triple-encoding so the two figures stay legible in black-and-white print,
recessive hairline gridlines, and text kept in ink tokens rather than
series colors.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from log_data import PER_EPOCH, TEST_EVAL, BEST_EPOCH

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# --- chrome & ink (validated default palette, light surface) --------------
SURFACE   = "#fcfcfb"
INK_PRI   = "#0b0b0b"
INK_SEC   = "#52514e"
INK_MUTED = "#898781"
GRID      = "#e1e0d9"
AXIS      = "#c3c2b7"

# --- categorical slots, fixed order ----------------------------------------
BLUE   = "#2a78d6"   # slot 1
ORANGE = "#eb6834"   # slot 2
AQUA   = "#1baf7a"   # slot 3

plt.rcParams.update({
    "font.size": 11,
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

# ---------------------------------------------------------------- Figure 1
# Training loss dynamics: the two-phase regime created by the epoch-25
# adversarial-loss gate. Each series carries a distinct color AND a
# distinct linestyle, so the plot still reads correctly if printed in
# grayscale; the pairwise term (zero weight) is de-emphasized in muted ink.
epochs    = [r[0] for r in PER_EPOCH]
cla_loss  = [r[1] for r in PER_EPOCH]
pair_loss = [r[2] for r in PER_EPOCH]
clo_loss  = [r[3] for r in PER_EPOCH]
adv_loss  = [r[4] for r in PER_EPOCH]

fig, ax = plt.subplots(figsize=(4.3, 3.3), dpi=200)
ax.plot(epochs, cla_loss, label="identity CE+LS loss", color=BLUE,
        linestyle="-", linewidth=2.0)
ax.plot(epochs, clo_loss, label="clothes CE loss", color=ORANGE,
        linestyle="--", linewidth=2.0)
ax.plot(epochs, adv_loss, label="CAL adversarial loss", color=AQUA,
        linestyle="-.", linewidth=2.0)
ax.plot(epochs, pair_loss, label="pairwise (triplet) loss, weight = 0",
        color=INK_MUTED, linestyle=":", linewidth=1.5)
ax.axvline(26, color=INK_SEC, linewidth=1.0, linestyle="-", alpha=0.5)
ax.annotate(
    "epoch 26: clothes clf. +\nCAL loss switch on",
    xy=(26, 4.4), xytext=(28, 3.3),
    fontsize=8, color=INK_SEC, va="center", ha="left",
    arrowprops=dict(arrowstyle="-", color=INK_SEC, alpha=0.6, linewidth=0.8),
)
ax.set_xlabel("epoch")
ax.set_ylabel("training loss")
ax.set_title("Two-phase training dynamics on PRCC", color=INK_PRI, fontsize=12)
ax.set_xlim(0, 61)
leg = ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95,
                 facecolor=SURFACE, edgecolor=GRID)
for text in leg.get_texts():
    text.set_color(INK_SEC)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_loss_curves.png"))
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# Retrieval performance on the PRCC test protocol: same-clothes (SC) vs
# clothes-changing (CC) query sets against the same gallery. Color encodes
# the setting (entity); linestyle + marker shape encode the metric
# (top-1 vs mAP) as a secondary channel, so the two lines of one color
# stay distinguishable in grayscale print too.
te = TEST_EVAL
tep     = [r[0] for r in te]
sc_top1 = [r[1] for r in te]
sc_map  = [r[5] for r in te]
cc_top1 = [r[6] for r in te]
cc_map  = [r[10] for r in te]

MARKER_KW = dict(markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.1)

fig, ax = plt.subplots(figsize=(4.3, 3.3), dpi=200)
ax.plot(tep, sc_top1, label="same-clothes top-1", color=BLUE,
        linestyle="-", linewidth=2.0, marker="o", **MARKER_KW)
ax.plot(tep, sc_map, label="same-clothes mAP", color=BLUE,
        linestyle="--", linewidth=1.5, marker="o", **MARKER_KW)
ax.plot(tep, cc_top1, label="clothes-changing top-1", color=ORANGE,
        linestyle="-", linewidth=2.0, marker="s", **MARKER_KW)
ax.plot(tep, cc_map, label="clothes-changing mAP", color=ORANGE,
        linestyle="--", linewidth=1.5, marker="s", **MARKER_KW)
ax.axvline(BEST_EPOCH, color=INK_SEC, linewidth=1.0, linestyle="-", alpha=0.4)
ax.annotate(
    f"best checkpoint\n(epoch {BEST_EPOCH}, CC top-1 55.1%)",
    xy=(BEST_EPOCH, 68), xytext=(BEST_EPOCH + 3, 82),
    fontsize=7.5, color=INK_SEC, va="center", ha="left",
    arrowprops=dict(arrowstyle="-", color=INK_SEC, alpha=0.6, linewidth=0.8),
)
ax.set_xlabel("epoch")
ax.set_ylabel("% (CMC top-1 / mAP)")
ax.set_ylim(30, 102)
ax.set_title("PRCC retrieval: SC vs. CC", color=INK_PRI, fontsize=12)
leg = ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.60), fontsize=7.5,
                 framealpha=0.98, facecolor=SURFACE, edgecolor=GRID)
for text in leg.get_texts():
    text.set_color(INK_SEC)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_retrieval_curves.png"))
plt.close(fig)

print("wrote:")
print(" -", os.path.join(OUT_DIR, "fig1_loss_curves.png"))
print(" -", os.path.join(OUT_DIR, "fig2_retrieval_curves.png"))
