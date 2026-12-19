"""Draw textbook-style CTC illustrations for the CAPT-net presentation.

Two PNGs are produced:
* docs/assets/ctc_loss_paths.png — several alignments of BAD and the CTC-loss sum;
* docs/assets/ctc_greedy_matrix.png — probabilities by class and frame with the
  greedy argmax path and collapse to BAD.

Run with the project environment:
    .venv\\Scripts\\python.exe scripts\\make_ctc_images.py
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
OUT_LOSS = ROOT / "docs" / "assets" / "ctc_loss_paths.png"
OUT_GREEDY = ROOT / "docs" / "assets" / "ctc_greedy_matrix.png"

NAVY = "#0B1F3A"
INK = "#162235"
MUTED = "#5F7087"
TEAL = "#0F766E"
BLUE = "#2563EB"
AMBER = "#D97706"
GRID = "#DCE4EE"
BLANK = "∅"

TOKEN_STYLE = {
    BLANK: ("#EEF2F6", "#CBD5E1", MUTED),
    "B": ("#DFF5F0", TEAL, NAVY),
    "A": ("#EAF2FF", BLUE, NAVY),
    "D": ("#FFF4DE", AMBER, NAVY),
}


def rounded(ax, x, y, w, h, *, face, edge, lw=1.2, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.055",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=z,
    ))


def make_loss_figure() -> None:
    fig = plt.figure(figsize=(12.8, 4.35), dpi=260)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    ax.text(0.25, 4.08, "T = 6 кадров; ожидаемый ответ — BAD",
            fontsize=13.5, color=MUTED, va="center")
    ax.text(12.55, 4.08, "collapse: убрать повторы и blank  →  BAD",
            fontsize=13.0, color=TEAL, fontweight="bold", ha="right", va="center")

    paths = [
        [BLANK, "B", "A", BLANK, "D", BLANK],
        ["B", "B", "A", BLANK, "D", "D"],
        [BLANK, "B", "A", "A", "D", BLANK],
        ["B", BLANK, "A", BLANK, "D", BLANK],
        ["B", "A", "A", "D", "D", BLANK],
    ]
    x0, bw, gap = 1.00, 0.60, 0.06
    ys = [3.34, 2.84, 2.34, 1.84, 1.34]
    for j in range(6):
        ax.text(x0 + j * (bw + gap) + bw / 2, 3.68, str(j + 1),
                fontsize=13.2, color=NAVY, fontweight="bold", ha="center", va="center")
    ax.text(0.25, 3.68, "Кадры", fontsize=12.2, color=MUTED, va="center")

    for i, (tokens, yc) in enumerate(zip(paths, ys)):
        ax.text(0.25, yc, f"Путь {i + 1}", fontsize=10.8, color=MUTED, va="center")
        for j, tok in enumerate(tokens):
            face, edge, tcol = TOKEN_STYLE[tok]
            x = x0 + j * (bw + gap)
            rounded(ax, x, yc - 0.22, bw, 0.44, face=face, edge=edge, lw=1.1)
            ax.text(x + bw / 2, yc + 0.005, tok, fontsize=16.3, color=tcol,
                    ha="center", va="center", fontweight="bold")
        ax.add_patch(FancyArrowPatch(
            (5.07, yc), (5.57, yc), arrowstyle="-|>", mutation_scale=12,
            linewidth=1.6, color="#94A3B8", zorder=2,
        ))
        ax.text(5.78, yc, "BAD", fontsize=17.2, color=NAVY, fontweight="bold",
                ha="left", va="center")
        ax.text(6.62, yc, "верно", fontsize=10.0, color=TEAL, ha="left", va="center")

    ax.text(0.25, 0.92,
            "B — операция CTC collapse; суммируются вероятности всех путей, а не только лучшего.",
            fontsize=12.2, color=INK, va="center")
    ax.text(6.4, 0.35,
            r"$\mathcal{L}_{\mathrm{CTC}}=-\log P(\mathrm{BAD}\mid X),\qquad "
            r"P(\mathrm{BAD}\mid X)=\sum_{\pi\in\mathcal{B}^{-1}(\mathrm{BAD})}"
            r"\prod_{t=1}^{T}P(\pi_t\mid x_t)$",
            fontsize=17.0, color=NAVY, ha="center", va="center")

    OUT_LOSS.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_LOSS, dpi=260, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_greedy_figure() -> None:
    # Rows: blank, B, A, D. Columns: eight frames. Values sum to 1 per column.
    probs = np.array([
        [0.60, 0.10, 0.12, 0.55, 0.08, 0.10, 0.08, 0.12],
        [0.15, 0.80, 0.70, 0.10, 0.05, 0.05, 0.05, 0.05],
        [0.15, 0.06, 0.10, 0.25, 0.75, 0.65, 0.07, 0.08],
        [0.10, 0.04, 0.08, 0.10, 0.12, 0.20, 0.80, 0.75],
    ])
    classes = [BLANK, "B", "A", "D"]

    fig = plt.figure(figsize=(12.8, 4.15), dpi=260)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 4.15)
    ax.axis("off")

    ax.text(0.25, 4.04, "P(класс | кадр)", fontsize=13.0, color=MUTED, va="center")
    ax.text(12.55, 4.04, "оранжевая рамка — argmax в столбце",
            fontsize=11.8, color=MUTED, ha="right", va="center")

    x0, cw, gap = 1.02, 1.22, 0.09
    top, rh, rgap = 3.56, 0.64, 0.07
    cmap = LinearSegmentedColormap.from_list("prob", ["#F7FAFC", "#CDECE5", "#8FD8CA"])
    norm = np.clip(probs, 0, 1) ** 0.80
    argmax_rows = probs.argmax(axis=0)

    for j in range(8):
        ax.text(x0 + j * (cw + gap) + cw / 2, top + 0.21, str(j + 1),
                fontsize=13.8, color=NAVY, fontweight="bold", ha="center", va="center")
    for i, cls in enumerate(classes):
        y = top - i * (rh + rgap) - rh
        ax.text(0.58, y + rh / 2, cls, fontsize=20.5 if cls == BLANK else 20.0,
                color=NAVY, fontweight="bold", ha="center", va="center")
        for j in range(8):
            x = x0 + j * (cw + gap)
            rounded(ax, x, y, cw, rh, face=cmap(float(norm[i, j])), edge=GRID, lw=0.9)
            is_max = (i == argmax_rows[j])
            ax.text(x + cw / 2, y + rh * 0.57, f"{probs[i, j]:.2f}",
                    fontsize=11.1, color=NAVY if is_max else INK,
                    fontweight="bold" if is_max else "normal",
                    ha="center", va="center", zorder=5)
            if is_max:
                rounded(ax, x, y, cw, rh, face="none", edge=AMBER, lw=2.7, z=6)

    argmax_tokens = [classes[i] for i in argmax_rows]
    seq = "  ".join(argmax_tokens)
    ax.text(6.4, 0.56,
            f"argmax по кадрам:   {seq}    →    после collapse:   B  A  D",
            fontsize=14.0, color=NAVY, fontweight="bold", ha="center", va="center")
    ax.text(6.4, 0.16,
            "повторяющиеся соседние фонемы и blank убираются; на выходе — распознанная цепочка BAD",
            fontsize=11.5, color=MUTED, ha="center", va="center")

    OUT_GREEDY.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_GREEDY, dpi=260, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    make_loss_figure()
    make_greedy_figure()
    print("saved", OUT_LOSS)
    print("saved", OUT_GREEDY)
