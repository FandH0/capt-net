"""Матрицы ошибок для Э3: «ожидали → прозвучало» и диагноз.

Запускается по одному разу для GOP и CTC на полной L2-ARCTIC разметке.
Считает:
- expected_actual: распределение эталонных ошибок (ожидаемая → реальная);
- expected_predicted: что модель считает прозвучавшим вместо ожидаемого
  (только там, где она нашла ошибку и эталон тоже считает её ошибкой);
- diagnosis_confusion: для известных эталонных замен — (реальное → предсказанное).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import lexicon  # noqa: E402
from capt_net.datasets import read_truth_manifest  # noqa: E402
from capt_net.inference import answer_from_logmel, load_checkpoint  # noqa: E402
from capt_net.inference_ctc import (  # noqa: E402
    answer_from_logmel as ctc_answer_from_logmel,
    load_checkpoint as ctc_load_checkpoint,
)


def load_cache_map(cache_dir: str, name: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["utt_id"]] = r["npy"]
    return rows


def nested(counter: Counter) -> dict:
    out: dict[str, dict[str, int]] = {}
    for (a, b), n in counter.items():
        out.setdefault(a, {})[b] = n
    return dict(sorted(out.items()))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["gop", "ctc"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--variant", default="lpr")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--priors", default="")
    p.add_argument("--device", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_map = load_cache_map(args.cache, args.name)
    truths = read_truth_manifest(args.truth)

    if args.method == "gop":
        model, cfg, phones, idx_to_phone = load_checkpoint(args.checkpoint, device)
        if args.threshold is None:
            p.error("для GOP нужен --threshold")
        priors = None
        if args.priors:
            pri = json.load(open(args.priors, encoding="utf-8"))
            priors = pri.get("priors", pri)
        from capt_net.gop import GopConfig
        gop_cfg = GopConfig(
            variant=args.variant, threshold=args.threshold,
            priors=priors if args.variant == "lpr_freq" else None,
        )
    else:
        model, cfg = ctc_load_checkpoint(args.checkpoint, device)
        gop_cfg = None

    expected_actual: Counter = Counter()
    expected_predicted: Counter = Counter()
    diagnosis_confusion: Counter = Counter()
    n_utt = 0
    truth_errors = 0
    detected_true_errors = 0
    for t in truths:
        if t.utt_id not in cache_map:
            continue
        logmel = np.load(os.path.join(args.cache, cache_map[t.utt_id]))
        if args.method == "gop":
            ans = answer_from_logmel(model, logmel, t.phonemes, cfg, gop_cfg, device)
        else:
            ans = ctc_answer_from_logmel(model, logmel, t.phonemes, cfg, device)
        n_utt += 1
        for pv, expected, is_err, actual in zip(ans.verdicts, t.phonemes, t.is_error, t.actual):
            if not is_err:
                continue
            truth_errors += 1
            a = actual if actual is not None else "∅"
            expected_actual[(expected, a)] += 1
            if pv.is_error:
                detected_true_errors += 1
                pred = pv.predicted_phone if pv.predicted_phone is not None else "∅"
                expected_predicted[(expected, pred)] += 1
                if actual is not None and pv.predicted_phone is not None:
                    diagnosis_confusion[(actual, pv.predicted_phone)] += 1

    result = {
        "method": args.method,
        "checkpoint": args.checkpoint,
        "threshold": args.threshold,
        "n_utterances": n_utt,
        "truth_errors": truth_errors,
        "detected_true_errors": detected_true_errors,
        "expected_actual": nested(expected_actual),
        "expected_predicted": nested(expected_predicted),
        "diagnosis_confusion": nested(diagnosis_confusion),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"{args.method}: utts={n_utt}, truth errors={truth_errors}, "
          f"detected TP={detected_true_errors} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
