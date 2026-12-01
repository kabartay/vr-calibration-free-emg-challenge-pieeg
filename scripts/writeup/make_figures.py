"""Draw the Kaggle write-up figures into docs/figures/ (all 16:9, 1600 x 900).

Only CV and leaderboard scores (copied from README) are plotted; no competition data is read.
Usage: .venv/bin/python scripts/writeup/make_figures.py [output_dir]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b3b3b3"
plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "text.color": TEXT,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.edgecolor": GRID,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    }
)

# name: (cv, public, private, colour, label)
RUNS = {
    "public-csp-krr": (None, 0.805, 0.671, ORANGE, "Public per-file pipeline (pick 2)"),
    "balanced": (0.717, 0.716, 0.656, GRAY, "Rebalanced (not allowed)"),
    "bag-gain4-noamp": (0.651, 0.610, 0.661, BLUE, "bag-gain4-noamp (our pick)"),
    "bag-bands-gain4": (0.646, 0.588, 0.657, GRAY, "bag-bands-gain4"),
    "lgbm-cov": (0.617, 0.563, 0.612, GRAY, "lgbm-cov"),
    "ds2": (0.660, 0.544, 0.617, GRAY, "noamp-ds2"),
    "lgbm-bands-x3": (0.635, 0.542, 0.700, AQUA, "lgbm-bands-x3 (not picked)"),
}


def save(fig: plt.Figure, name: str) -> None:
    """Write one figure at 200 dpi (8 x 4.5 in -> 1600 x 900) and close it."""
    fig.savefig(OUT / name, dpi=200, facecolor=SURFACE)  # 8 x 4.5 in -> 1600 x 900
    plt.close(fig)
    print(OUT / name)


# 1. Slope chart: public -> private.
fig, ax = plt.subplots(figsize=(8, 4.5))
order = sorted(RUNS.items(), key=lambda kv: kv[1][3] != GRAY)  # grey first, highlights on top
for _key, (_cv, pub, priv, col, _label) in order:
    hi = col != GRAY
    ax.plot([0, 1], [pub, priv], color=col, lw=2.6 if hi else 1.6, zorder=3 if hi else 2, solid_capstyle="round")
    for x, y in ((0, pub), (1, priv)):
        ax.scatter(x, y, s=60 if hi else 36, color=col, edgecolor=SURFACE, linewidth=2, zorder=4)
label_y = {
    "lgbm-bands-x3": 0.703,
    "public-csp-krr": 0.684,
    "bag-gain4-noamp": 0.665,
    "bag-bands-gain4": 0.646,
    "balanced": 0.627,
    "ds2": 0.608,
    "lgbm-cov": 0.589,
}
for key, y in label_y.items():
    cv, pub, priv, col, label = RUNS[key]
    ax.text(
        1.04,
        y,
        f"{priv:.3f}  {label}",
        va="center",
        fontsize=10,
        color=TEXT if col != GRAY else TEXT2,
        fontweight="bold" if col != GRAY else "normal",
    )
for key in ("public-csp-krr", "bag-gain4-noamp", "lgbm-bands-x3"):
    pub = RUNS[key][1]
    ax.text(-0.04, pub, f"{pub:.3f}", ha="right", va="center", fontsize=10, color=TEXT)
ax.set_xlim(-0.2, 2.0)
ax.set_ylim(0.52, 0.83)
ax.set_xticks([0, 1], ["Public LB", "Private LB"], fontsize=11, color=TEXT)
ax.tick_params(axis="x", length=0)
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Public vs private macro F1, all seven submissions", loc="left", fontsize=13, fontweight="bold", pad=14)
fig.tight_layout()
save(fig, "public_vs_private.png")

# 2. CV vs leaderboard for our own arg-max models.
fig, ax = plt.subplots(figsize=(8, 4.5))
own = [k for k in ("lgbm-cov", "lgbm-bands-x3", "bag-bands-gain4", "bag-gain4-noamp", "ds2")]
ax.plot([0.5, 0.75], [0.5, 0.75], color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(0.6705, 0.676, "score = CV", ha="right", color=TEXT2, fontsize=9)
for k in own:
    cv, pub, priv = RUNS[k][:3]
    ax.plot([cv, cv], [pub, priv], color=GRID, lw=2, zorder=1)
    ax.scatter(cv, priv, s=70, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.scatter(cv, pub, s=70, facecolor=SURFACE, edgecolor=GRAY, linewidth=2, zorder=3)
ax.scatter([], [], s=70, color=BLUE, label="Private LB")
ax.scatter([], [], s=70, facecolor=SURFACE, edgecolor=GRAY, linewidth=2, label="Public LB")
ax.annotate(
    "lgbm-bands-x3\nworst public, best private",
    (0.635, 0.700),
    (0.6175, 0.725),
    fontsize=9,
    color=TEXT2,
    arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8),
)
ax.annotate(
    "bag-gain4-noamp (pick)\nCV 0.651, private 0.661",
    (0.651, 0.661),
    (0.652, 0.69),
    fontsize=9,
    color=TEXT2,
    arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8),
)
ax.set_xlim(0.605, 0.672)
ax.set_ylim(0.52, 0.745)
ax.set_xlabel("7-fold session-disjoint CV macro F1")
ax.set_ylabel("Leaderboard macro F1")
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower left")
ax.set_title(
    "Our five models: private lands near CV, public sits below it", loc="left", fontsize=13, fontweight="bold", pad=14
)
fig.tight_layout()
save(fig, "cv_vs_leaderboard.png")

# 3. Pipeline diagram.
fig, ax = plt.subplots(figsize=(8, 4.5))
fig.subplots_adjust(0.02, 0.02, 0.98, 0.98)
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.2)
ax.axis("off")
steps = [
    ("1.4 s\nwindow", "8 EMG + 6 IMU\nchannels,\ncentred"),
    ("Gain\naugmentation", "4 copies,\nper-channel\nEMG gain\nexp(N(0, 0.3))\n(training only)"),
    ("Features", "amplitude-free\nEMG, IMU\nmotion,\nlog-Euclidean\nsub-band\ncovariances"),
    ("LightGBM\n× 3 seeds", "class-weighted,\nprobabilities\naveraged"),  # noqa: RUF001
    ("Arg-max\ngesture", "one window\nat a time,\nno per-file\nstatistics"),
]
w, gap, y0, h = 1.86, 0.4, 0.35, 3.1
for i, (head, body) in enumerate(steps):
    x = 0.1 + i * (w + gap)
    hi = i in (1, 3)
    ax.add_patch(
        FancyBboxPatch(
            (x, y0),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor="#eef5fd" if hi else "#f6f6f6",
            edgecolor=BLUE if hi else GRID,
            linewidth=1.5,
        )
    )
    ax.text(x + w / 2, y0 + h - 0.45, head, ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.text(x + w / 2, y0 + h / 2 - 0.15, body, ha="center", va="center", fontsize=9, color=TEXT2, linespacing=1.4)
    if i < len(steps) - 1:
        ax.annotate(
            "",
            (x + w + gap - 0.04, y0 + h / 2),
            (x + w + 0.04, y0 + h / 2),
            arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.2),
        )
ax.text(0.1, 3.85, "Calibration-free pipeline: one window at a time", fontsize=13, fontweight="bold", va="center")
save(fig, "pipeline.png")

# 4. Card / thumbnail, 16:9 (1600 x 900).
fig = plt.figure(figsize=(8, 4.5))
fig.text(0.06, 0.80, "Trust your session-disjoint CV", fontsize=26, fontweight="bold")
fig.text(0.06, 0.68, "Aura calibration-free EMG · per-window LightGBM", fontsize=15, color=TEXT2)
cards = [
    ("CV", "0.651", "our pick", BLUE),
    ("Private", "0.661", "our pick", BLUE),
    ("Public → private", "0.805 → 0.671", "per-file pipeline", ORANGE),
]
xs = [0.06, 0.30, 0.54]
for (head, num, sub, col), x in zip(cards, xs, strict=True):
    fig.patches.append(
        FancyBboxPatch(
            (x, 0.12),
            0.40 if col == ORANGE else 0.21,
            0.42,
            boxstyle="round,pad=0,rounding_size=0.02",
            transform=fig.transFigure,
            facecolor="#f6f6f6",
            edgecolor=GRID,
        )
    )
    fig.patches.append(
        plt.Rectangle((x, 0.12), 0.008, 0.42, transform=fig.transFigure, facecolor=col, edgecolor="none")
    )
    fig.text(x + 0.025, 0.45, head, fontsize=13, color=TEXT2)
    fig.text(x + 0.025, 0.29, num, fontsize=23, fontweight="bold")
    fig.text(x + 0.025, 0.17, sub, fontsize=12, color=TEXT2)
save(fig, "writeup_card.png")
