"""Готовит манифест из сырого CMU ARCTIC.

Пример::

    uv run python scripts/prepare_cmu_arctic.py --root data/raw/CMU_ARCTIC --manifest-out experiments/manifests/cmu_arctic.csv

Ожидается раскладка ``cmu_us_<spk>_arctic/wav/*.wav`` и ``txt.done.data``.
"""
from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.datasets import iter_cmu_arctic, write_manifest  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="каталог с cmu_us_*_arctic")
    p.add_argument("--manifest-out", required=True)
    args = p.parse_args()

    utts = iter_cmu_arctic(args.root)
    write_manifest(args.manifest_out, utts)
    print(f"манифест: {len(utts)} высказываний -> {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
