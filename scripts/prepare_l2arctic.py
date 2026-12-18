"""Готовит манифест и разметку ошибок из сырого L2-ARCTIC.

Пример::

    uv run python scripts/prepare_l2arctic.py --root data/raw/L2-ARCTIC --manifest-out experiments/manifests/l2arctic.csv --truth-out experiments/truth/l2arctic.csv

Манифест содержит все высказывания (wav + transcript + L1 диктора), разметка —
только ручные аннотации из ``annotation/*.TextGrid``.
"""
from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.datasets import (  # noqa: E402
    iter_l2arctic,
    read_l2arctic_truth,
    write_manifest,
    write_truth_manifest,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="корень L2-ARCTIC (каталоги дикторов)")
    p.add_argument("--manifest-out", required=True)
    p.add_argument("--truth-out", required=True)
    p.add_argument("--annotated-only", action="store_true",
                   help="в манифест только высказывания с ручной аннотацией")
    args = p.parse_args()

    utts = iter_l2arctic(args.root, annotated_only=args.annotated_only)
    write_manifest(args.manifest_out, utts)
    truths = read_l2arctic_truth(args.root)
    write_truth_manifest(args.truth_out, truths)
    print(f"манифест: {len(utts)} высказываний -> {args.manifest_out}")
    print(f"разметка: {len(truths)} высказываний -> {args.truth_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
