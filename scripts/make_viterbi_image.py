"""Draw an illustrative Viterbi trellis for the CAPT-net presentation.

Rows are expected phonemes, columns are frames. Cell values are log posterior
probabilities log P(phone | frame). The highlighted path is the best valid path
for the toy example: it may stay in a phone or move to the next phone only.

Run with the project environment:
    .venv\\Scripts\\python.exe scripts\\make_viterbi_image.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "viterbi_trellis.png"

NAVY = "#0B1F3A"
INK = "#162235"
MUTED = "#5F7087"
TEAL = "#0F766E"
AMBER = "#D97706"
GRID = "#DCE4EE"

PHONES = ["B", "AE", "D"]
# Three rows (expected phonemes) x eight columns (frames); illustrative log P.
LOG_P = np.array([
    [-0.20, -0.30, -0.40, -2.50, -2.80, -2.90, -3.50, -3.60],
    [-2.60, -2.40, -2.00, -0.25, -0.15, -0.35, -2.60, -2.80],
    [-3.40, -3.20, -3.00, -2.80, -2.50, -2.20, -0.20, -0.18],
])
# (row, frame) path: B,B,B -> AE,AE,AE -> D,D
PATH = [(0, 0), (0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7)]


def draw() -> None:
    fig = plt.figure(figsize=(13.0, 4.15), dpi=260)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 4.15)
    ax.axis("off")

    x0, cw, cgap = 1.52, 1.29, 0.10
    top = 3.12
    rh, rgap = 0.78, 0.10
    row_top = [top - i * (rh + rgap) for i in range(len(PHONES))]
    cmap = LinearSegmentedColormap.from_list(
        "logp", ["#F4F7FA", "#D8EFEB", "#A7DDD2"]
    )
    norm = (LOG_P - LOG_P.min()) / (LOG_P.max() - LOG_P.min())

    # Column headers and axis labels.
    ax.text(x0 - 0.02, top + 0.44, "Кадры t", fontsize=13.5, color=MUTED,
            ha="left", va="bottom")
    for j in range(LOG_P.shape[1]):
        ax.text(x0 + j * (cw + cgap) + cw / 2, top + 0.22, str(j + 1),
                fontsize=15.5, color=NAVY, fontweight="bold",
                ha="center", va="center")
    ax.text(0.19, top - 1.20, "Ожидаемые фонемы", fontsize=13.0, color=MUTED,
            rotation=90, ha="center", va="center")

    # Grid cells.
    for i, phone in enumerate(PHONES):
        y = row_top[i] - rh
        ax.text(0.93, y + rh / 2, phone, fontsize=23, color=NAVY,
                fontweight="bold", ha="center", va="center")
        for j in range(LOG_P.shape[1]):
            x = x0 + j * (cw + cgap)
            face = cmap(float(norm[i, j]))
            ax.add_patch(FancyBboxPatch(
                (x + 0.018, y + 0.018), cw - 0.036, rh - 0.036,
                boxstyle="round,pad=0.006,rounding_size=0.075",
                facecolor=face, edgecolor=GRID, linewidth=1.0, zorder=2,
            ))
            val = f"{LOG_P[i, j]:.2f}".replace("-", "−")
            ax.text(x + cw / 2, y + rh * 0.57, val, fontsize=13.2, color=INK,
                    ha="center", va="center", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white",
                              edgecolor="none", alpha=0.86))

    # Highlight the selected path.
    for i, j in PATH:
        x = x0 + j * (cw + cgap)
        y = row_top[i] - rh
        ax.add_patch(FancyBboxPatch(
            (x + 0.018, y + 0.018), cw - 0.036, rh - 0.036,
            boxstyle="round,pad=0.006,rounding_size=0.075",
            facecolor="none", edgecolor=AMBER, linewidth=2.8, zorder=9,
        ))

    centers = [
        (x0 + j * (cw + cgap) + cw / 2, row_top[i] - rh / 2)
        for i, j in PATH
    ]
    for (xa, ya), (xb, yb) in zip(centers[:-1], centers[1:]):
        ax.add_patch(FancyArrowPatch(
            (xa, ya), (xb, yb), arrowstyle="-|>", mutation_scale=15,
            linewidth=2.5, color=AMBER, shrinkA=20, shrinkB=20, zorder=7,
        ))

    # Start / finish annotation.
    ax.text(x0 + 0.02, 0.20, "старт: B, кадр 1", fontsize=11.7,
            color=AMBER, fontweight="bold", ha="left")
    ax.text(x0 + 8 * (cw + cgap) - 0.04, 0.20, "финиш: D, кадр 8",
            fontsize=11.7, color=AMBER, fontweight="bold", ha="right")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=260, transparent=True, bbox_inches="tight",
                pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    draw()
    print("saved", OUT)
