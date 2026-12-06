"""Инференс и оценка способа 2 (CTC) на разметке ошибок.

Пример::

    uv run python scripts/eval_ctc.py \
        --checkpoint checkpoints/ctc/epoch3.pt \
        --cache data/cache/logmel80_v1 --name l2arctic \
        --truth experiments/truth/l2arctic_fold0.csv \
        --out results/ctc_fold0.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_web import recognize  # noqa: E402
from capt_web.config import FeatureConfig  # noqa: E402
from capt_web.datasets import read_truth_manifest  # noqa: E402
from capt_web.evaluate import evaluate, evaluate_many, pool_per_phoneme  # noqa: E402
from capt_web.features import frame_features  # noqa: E402
from capt_web.models import PhonemeCTC  # noqa: E402


def load_cache_map(cache_dir: str, name: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["utt_id"]] = r["npy"]
    return rows


@torch.no_grad()
def decode_logmel(model, logmel, cfg, device) -> list[str]:
    feats = frame_features(logmel, cfg)
    x = torch.from_numpy(feats).unsqueeze(0).to(device)
    logp = torch.log_softmax(model(x)[0], dim=1).cpu().numpy()
    return recognize.greedy_decode(logp)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--device", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = PhonemeCTC(ckpt["input_dim"], ckpt["hidden"], ckpt["num_classes"], ckpt["num_layers"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    cfg = FeatureConfig.from_dict(ckpt["feature_config"])

    cache_map = load_cache_map(args.cache, args.name)
    truths = read_truth_manifest(args.truth)

    pairs = []
    per_utterance = []
    for t in truths:
        if t.utt_id not in cache_map:
            continue
        logmel = np.load(os.path.join(args.cache, cache_map[t.utt_id]))
        recognized = decode_logmel(model, logmel, cfg, device)
        ans = recognize.build_answer_from_chains(t.phonemes, recognized)
        pairs.append((ans, t))
        per_utterance.append(evaluate(ans, t))

    if not pairs:
        print("не нашлось высказываний с признаками")
        return 1

    result = {
        "n_utterances": len(pairs),
        **evaluate_many(pairs),
        "per_phoneme": pool_per_phoneme(per_utterance),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"overall": result["overall"], "per_l1": result["per_l1"]}, indent=2, ensure_ascii=False))
    print(f"результаты сохранены в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
