"""Графики обучения для презентации по results/learning_curves/learning_curves.csv."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUN_LABELS = {
    "ctc10_l2": "CTC 10 ч, 2 слоя",
    "ctc20_l2": "CTC 20 ч, 2 слоя",
    "ctc50_l2": "CTC 50 ч, 2 слоя",
    "ctc100_l2": "CTC 100 ч, 2 слоя",
    "ctc100_l3": "CTC 100 ч, 3 слоя",
    "ctc20_l3": "CTC 20 ч, 3 слоя",
    "gop20_r0": "GOP, realign=0",
    "gop20_r1": "GOP, realign=1",
    "gop20_r2": "GOP, realign=2",
    "gop20_bilstm_r2": "GOP BiLSTM (Э6)",
}


def rows_by_run(rows: list[dict], method: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["method"] == method:
            groups[r["run"]].append(r)
    return dict(sorted(groups.items()))


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=180)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    print("saved", out.with_suffix(".png"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/learning_curves/learning_curves.csv")
    ap.add_argument("--out-dir", default="results/learning_curves/plots")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8", newline="")))
    out_dir = Path(args.out_dir)

    ctc = rows_by_run(rows, "ctc")
    if ctc:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for run, rr in ctc.items():
            pts = [(int(x["epoch"]), 100.0 * float(x["val_per"])) for x in rr if x["val_per"]]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", linewidth=2, label=RUN_LABELS.get(run, run))
            ax.annotate(f"{ys[-1]:.1f}%", (xs[-1], ys[-1]), textcoords="offset points",
                        xytext=(6, 4), fontsize=9)
        ax.set_title("CTC: phone error rate на dev-clean")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("val_PER, % (меньше — лучше)")
        ax.set_xticks(sorted({int(x["epoch"]) for rr in ctc.values() for x in rr}))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        save(fig, out_dir / "ctc_val_per")

        fig, ax = plt.subplots(figsize=(8, 4.8))
        for run, rr in ctc.items():
            pts = [(int(x["epoch"]), float(x["loss"])) for x in rr if x["loss"]]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", linewidth=2, label=RUN_LABELS.get(run, run))
        ax.set_title("CTC: функция потерь на обучении")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        save(fig, out_dir / "ctc_loss")

    gop = rows_by_run(rows, "gop")
    if gop:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for run, rr in gop.items():
            # Порядок строк = порядок обучения; x — номер эпохи с учётом итерации.
            pts = []
            for i, x in enumerate(rr, 1):
                if x["val_acc"]:
                    pts.append((i, 100.0 * float(x["val_acc"])))
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", linewidth=2, label=RUN_LABELS.get(run, run))
            ax.annotate(f"{ys[-1]:.1f}%", (xs[-1], ys[-1]), textcoords="offset points",
                        xytext=(6, 4), fontsize=9)
        # Границы итераций (по 3 эпохи): после iter0, iter1.
        for boundary in (3, 6):
            ax.axvline(boundary + 0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title("GOP: точность кадров на dev-clean")
        ax.set_xlabel("Эпоха (по 3 на итерацию; пунктир — граница итерации)")
        ax.set_ylabel("val_acc, % (больше — лучше)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        save(fig, out_dir / "gop_val_acc")

        fig, ax = plt.subplots(figsize=(8, 4.8))
        for run, rr in gop.items():
            pts = [(i, float(x["loss"])) for i, x in enumerate(rr, 1) if x["loss"]]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", linewidth=2, label=RUN_LABELS.get(run, run))
        for boundary in (3, 6):
            ax.axvline(boundary + 0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title("GOP: функция потерь на обучении")
        ax.set_xlabel("Эпоха (по 3 на итерацию; пунктир — граница итерации)")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        save(fig, out_dir / "gop_loss")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
