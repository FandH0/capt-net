"""Render the formula cards of docs/presentation_demo.pptx as textbook-style images.

Run with the project environment (matplotlib is needed):
    .venv\\Scripts\\python.exe scripts\\make_formula_images.py

Outputs transparent PNGs to docs/assets/formulas/. The slide generator then places
them into the cards with their aspect ratio preserved.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "formulas"
COLOR = "#0B1F3A"

plt.rcParams.update({
    "mathtext.fontset": "stix",
    "font.family": "STIXGeneral",
})

FORMULAS: list[tuple[str, list[str]]] = [
    ("01_frame", [
        r"$T = 1 + \left\lfloor \frac{N-400}{160} \right\rfloor$",
    ]),
    ("02_mel_logmel", [
        r"$\mathrm{mel}(f) = 2595\,\log_{10}\!\left(1 + \frac{f}{700}\right)$",
        r"$L_t[m] = \log\!\left(\sum_f H_m(f)\,|X_t(f)|^2\right)$",
    ]),
    ("03_mfcc", [
        r"$c_t[k] = a_k \sum_{m=0}^{79} L_t[m]\,\cos\!\left(\frac{\pi k(m+\frac{1}{2})}{80}\right)$",
        r"$k = 0,\ldots,12;\qquad a_0 = \sqrt{\frac{1}{80}},\quad a_{k>0} = \sqrt{\frac{2}{80}}$",
    ]),
    ("04_delta", [
        r"$\Delta x_t = \frac{\sum_{w=1}^{2} w\,(x_{t+w}-x_{t-w})}{2\sum_{w=1}^{2} w^2}$",
        r"$\Delta\Delta x_t = \Delta(\Delta x)_t$",
    ]),
    ("05_cmvn", [
        r"$\tilde{x}_t = \frac{x_t-\mu}{\sigma+\varepsilon}$",
        r"$\mu = \frac{1}{T}\sum_{t=1}^{T}x_t,\qquad \sigma^2 = \frac{1}{T}\sum_{t=1}^{T}(x_t-\mu)^2$",
    ]),
    ("06_context", [
        r"$X_t = [x_{t-c},\,\ldots,\,x_t,\,\ldots,\,x_{t+c}]$",
        r"$\dim X_t = D\,(2c+1)$",
    ]),
    ("07_viterbi_dp", [
        r"$D[t,i] = \log P(i\mid x_t) + \max\{D[t-1,i],\,D[t-1,i-1]\}$",
    ]),
]


def render(name: str, lines: list[str]) -> None:
    n = len(lines)
    # generous vertical spacing: fractions and sums need more than a text line
    fig = plt.figure(figsize=(13, 0.80 * n + 0.20), dpi=300)
    fig.patch.set_alpha(0.0)
    for i, line in enumerate(lines):
        y = 1.0 - (i + 0.5) / n
        fig.text(0.01, y, line, fontsize=25, color=COLOR,
                 ha="left", va="center")
    fig.savefig(OUT / f"{name}.png", dpi=300, transparent=True,
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in FORMULAS:
        render(name, lines)
        print("saved", OUT / f"{name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
