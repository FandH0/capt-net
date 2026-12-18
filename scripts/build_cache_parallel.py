"""Параллельная сборка кеша log-mel (multiprocessing) и подвыборки.

Пример::

    python scripts/build_cache_parallel.py --manifest experiments/manifests/train100.csv --out data/cache/logmel80_v1 --name train100 --workers 24 --subsets "train10h=3600000,train20h=7200000,train50h=18000000"
"""
from __future__ import annotations

import os

# numpy/OpenBLAS не должны плодить потоки внутри воркеров
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import sys
from collections import defaultdict, deque
from multiprocessing import Pool

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.datasets import Utterance, read_manifest  # noqa: E402
from capt_net.features import load_wave, log_mel_from_wave, save_logmel  # noqa: E402

COLUMNS = ["utt_id", "npy", "n_frames", "text", "speaker", "l1"]

_CFG: FeatureConfig | None = None
_OUT: str = ""
_SUBDIR: str = ""


def _init(cfg_dict: dict, out: str, subdir: str) -> None:
    global _CFG, _OUT, _SUBDIR
    _CFG = FeatureConfig.from_dict(cfg_dict)
    _OUT = out
    _SUBDIR = subdir


def _process(u: Utterance) -> list:
    assert _CFG is not None
    wave = load_wave(u.wav_path, _CFG.sample_rate)
    logmel = log_mel_from_wave(wave, _CFG)
    path = save_logmel(os.path.join(_OUT, _SUBDIR), u.utt_id, logmel)
    rel = os.path.relpath(path, _OUT)
    return [u.utt_id, rel, int(logmel.shape[0]), u.text, u.speaker, u.l1]


def write_list(path: str, rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)


def make_subsets(out: str, base_name: str, specs: dict[str, int]) -> None:
    with open(os.path.join(out, f"{base_name}.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_speaker[r["speaker"] or r["utt_id"]].append(r)
    for name, target in specs.items():
        queues = {spk: deque(v) for spk, v in by_speaker.items()}
        picked: list[dict] = []
        frames = 0
        while frames < target and any(queues.values()):
            for spk in sorted(queues):
                if not queues[spk]:
                    continue
                row = queues[spk].popleft()
                picked.append(row)
                frames += int(row["n_frames"])
                if frames >= target:
                    break
        subset_path = os.path.join(out, f"{name}.csv")
        with open(subset_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for r in picked:
                w.writerow({k: r[k] for k in COLUMNS})
        print(f"subset {name}: {len(picked)} utts, {frames / 100 / 3600:.2f} h", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--subsets", default="", help='напр. "train10h=3600000,train20h=7200000"')
    args = p.parse_args()

    os.makedirs(os.path.join(args.out, args.name), exist_ok=True)
    cfg = FeatureConfig()
    cfg.save(os.path.join(args.out, "config.json"))
    utts = read_manifest(args.manifest)
    if args.limit:
        utts = utts[: args.limit]
    print(f"cache {args.name}: {len(utts)} utterances, workers={args.workers}", flush=True)

    rows: list[list] = []
    with Pool(processes=args.workers, initializer=_init,
              initargs=(cfg.to_dict(), args.out, args.name)) as pool:
        for i, row in enumerate(pool.imap_unordered(_process, utts, chunksize=16), 1):
            rows.append(row)
            if i % 500 == 0 or i == len(utts):
                print(f"  {i}/{len(utts)}", flush=True)

    write_list(os.path.join(args.out, f"{args.name}.csv"), rows)
    total_frames = sum(int(r[2]) for r in rows)
    print(f"done {args.name}: {len(rows)} utts, {total_frames / 100 / 3600:.2f} h", flush=True)

    specs: dict[str, int] = {}
    for item in args.subsets.split(","):
        if item.strip():
            name, frames = item.split("=")
            specs[name.strip()] = int(frames)
    if specs:
        make_subsets(args.out, args.name, specs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
