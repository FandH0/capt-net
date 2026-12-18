"""Кеширование log-mel признаков из манифеста.

Пример::

    uv run python scripts/build_cache.py \
        --manifest experiments/manifests/train20h.csv \
        --out data/cache/logmel80_v1 --name train20h

В ``--out`` создаётся ``config.json`` (точные параметры признаков),
``<name>/`` с одним ``.npy`` на высказывание и ``<name>.csv`` со списком
высказываний (utt_id, путь, число кадров, текст, диктор, L1).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.datasets import read_manifest  # noqa: E402
from capt_net.features import load_wave, log_mel_from_wave, save_logmel  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="CSV-манифест (utt_id,wav_path,text,...)")
    p.add_argument("--out", required=True, help="корень кеша, напр. data/cache/logmel80_v1")
    p.add_argument("--name", required=True, help="подпапка набора, напр. train20h")
    p.add_argument("--limit", type=int, default=0, help="обработать только первые N высказываний (0 — все)")
    p.add_argument("--config", default="", help="JSON с переопределением параметров признаков")
    args = p.parse_args()

    cfg = FeatureConfig()
    if args.config:
        cfg = FeatureConfig.load(args.config)

    utts = read_manifest(args.manifest)
    if args.limit:
        utts = utts[: args.limit]
    if not utts:
        print("манифест пуст")
        return 1

    os.makedirs(args.out, exist_ok=True)
    cfg.save(os.path.join(args.out, "config.json"))
    subdir = os.path.join(args.out, args.name)
    os.makedirs(subdir, exist_ok=True)

    rows = []
    for i, u in enumerate(utts, 1):
        wave = load_wave(u.wav_path, cfg.sample_rate)
        logmel = log_mel_from_wave(wave, cfg)
        path = save_logmel(subdir, u.utt_id, logmel)
        rows.append([u.utt_id, os.path.relpath(path, args.out), int(logmel.shape[0]), u.text, u.speaker, u.l1])
        if i % 50 == 0 or i == len(utts):
            print(f"  {i}/{len(utts)}", flush=True)

    list_path = os.path.join(args.out, f"{args.name}.csv")
    with open(list_path, "w", encoding="utf-8", newline="") as f:
        f.write("utt_id,npy,n_frames,text,speaker,l1\n")
        for r in rows:
            f.write(",".join(str(x).replace(",", " ") if isinstance(x, str) else str(x) for x in r) + "\n")

    print(f"готово: {len(rows)} высказываний -> {list_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
