"""Готовит манифест из LibriSpeech.

Пример::

    uv run python scripts/prepare_librispeech.py --root data/raw --subset train-clean-100 --manifest-out experiments/manifests/train100.csv
"""
from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.datasets import iter_librispeech, write_manifest  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="каталог, содержащий LibriSpeech/")
    p.add_argument("--subset", required=True, help="напр. train-clean-100, dev-clean")
    p.add_argument("--manifest-out", required=True)
    args = p.parse_args()

    utts = iter_librispeech(args.root, args.subset)
    write_manifest(args.manifest_out, utts)
    print(f"манифест: {len(utts)} высказываний -> {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
