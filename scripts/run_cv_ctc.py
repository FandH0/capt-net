"""Кросс-валидация по L1 для способа 2 (CTC).

Пример::

    uv run python scripts/run_cv_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --out results/ctc_cv.json

Для каждого фолда декодирует тестовую часть и считает метрики; выводит
среднее и разброс F1 по фолдам.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.datasets import read_truth_manifest  # noqa: E402
from capt_net.evaluate import evaluate_many  # noqa: E402
from capt_net.inference_ctc import answer_from_logmel, load_checkpoint  # noqa: E402


def load_cache_map(cache_dir: str, name: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["utt_id"]] = r["npy"]
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--folds", required=True, help="каталог с fold{i}_test.csv")
    p.add_argument("--device", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(args.checkpoint, device)
    cache_map = load_cache_map(args.cache, args.name)

    test_files = sorted(glob.glob(os.path.join(args.folds, "fold*_test.csv")))
    if not test_files:
        print(f"не найдены fold*_test.csv в {args.folds}")
        return 1

    fold_results = []
    for test_csv in test_files:
        fold_name = os.path.basename(test_csv).replace("_test.csv", "")
        truths = read_truth_manifest(test_csv)
        pairs = []
        for t in truths:
            if t.utt_id not in cache_map:
                continue
            logmel = np.load(os.path.join(args.cache, cache_map[t.utt_id]))
            ans = answer_from_logmel(model, logmel, t.phonemes, cfg, device)
            pairs.append((ans, t))
        overall = evaluate_many(pairs)["overall"]
        fold_results.append({"fold": fold_name, **overall})
        print(f"{fold_name}: F1={overall['f1']:.4f}")

    def _mean(key: str) -> float:
        return float(np.mean([r[key] for r in fold_results])) if fold_results else 0.0

    f1s = [r["f1"] for r in fold_results]
    result = {
        "folds": fold_results,
        "f1_mean": float(np.mean(f1s)) if f1s else 0.0,
        "f1_std": float(np.std(f1s)) if f1s else 0.0,
        "precision_mean": _mean("precision"),
        "recall_mean": _mean("recall"),
        "diagnosis_accuracy_mean": _mean("diagnosis_accuracy"),
        "insertion_f1_mean": _mean("insertion_f1"),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"F1 (mean±std) = {result['f1_mean']:.4f} ± {result['f1_std']:.4f}")
    print(f"результаты сохранены в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
