"""Разбивает разметку ошибок на фолды по L1 и пишет CSV.

Пример::

    uv run python scripts/prepare_folds.py \
        --truth experiments/truth/l2arctic.csv \
        --out experiments/truth/folds

Создаёт ``fold{i}_train.csv`` и ``fold{i}_test.csv`` для шести фолдов
(leave-one-L1-group-out: тест — все дикторы одной группы родных языков).
"""
from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.datasets import read_truth_manifest, split_truth_folds, write_truth_manifest  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--truth", required=True, help="полный truth-манифест")
    p.add_argument("--out", required=True, help="каталог для CSV фолдов")
    args = p.parse_args()

    truths = read_truth_manifest(args.truth)
    if not truths:
        print("манифест пуст")
        return 1
    folds = split_truth_folds(truths)
    os.makedirs(args.out, exist_ok=True)
    for i, f in enumerate(folds):
        write_truth_manifest(os.path.join(args.out, f"fold{i}_train.csv"), f["train"])
        write_truth_manifest(os.path.join(args.out, f"fold{i}_test.csv"), f["test"])
        print(f"fold{i}: test_l1={f['test_l1']} train={len(f['train'])} test={len(f['test'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
