"""Инференс и оценка способа 1 (GOP) на разметке ошибок.

Первая веха плана — «GOP, общий порог, первый F1 способа 1». Пример::

    uv run python scripts/eval_gop.py \
        --checkpoint checkpoints/gop/best.pt \
        --cache data/cache/logmel80_v1 --name l2arctic \
        --truth experiments/truth/l2arctic_fold0.csv \
        --variant lpr --select-threshold \
        --threshold-truth experiments/truth/l2arctic_train.csv \
        --out results/gop_fold0.json

Порог берётся из ``--threshold`` либо подбирается по ``--threshold-truth``
(если ``--select-threshold``) на максимум F1.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import align, gop, lexicon  # noqa: E402
from capt_net.datasets import read_truth_manifest  # noqa: E402
from capt_net.evaluate import evaluate, evaluate_many, pool_per_phoneme  # noqa: E402
from capt_net.features import frame_features  # noqa: E402
from capt_net.inference import answer_from_logmel, load_checkpoint, log_posteriors  # noqa: E402
from capt_net.types import GroundTruth  # noqa: E402


def load_cache_map(cache_dir: str, name: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["utt_id"]] = r["npy"]
    return rows


def load_logmel_for(cache_dir: str, npy_rel: str) -> np.ndarray:
    return np.load(os.path.join(cache_dir, npy_rel))


def collect_scores(
    model, cache_dir, cache_map, truths, cfg, variant, device,
    priors: dict[str, float] | None = None,
) -> tuple[list[float], list[bool]]:
    """Собирает пары (оценка GOP, есть ли ошибка) для подбора порога."""
    scores: list[float] = []
    labels: list[bool] = []
    for t in truths:
        if t.utt_id not in cache_map:
            continue
        logmel = load_logmel_for(cache_dir, cache_map[t.utt_id])
        feats = frame_features(logmel, cfg)
        ids = [lexicon.PHONE_TO_IDX[p] for p in t.phonemes]
        if not ids:
            continue
        logp = log_posteriors(model, feats, device)
        ali = align.viterbi_alignment(logp, ids)
        prior_list = None
        if variant == "lpr_freq" and priors:
            prior_list = [priors.get(ph, 0.0) for ph in t.phonemes]
        scores.extend(gop.compute_gop(logp, ali, ids, variant, prior_list))
        labels.extend(t.is_error)
    return scores, labels


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--name", required=True, help="набор в кеше (напр. l2arctic)")
    p.add_argument("--truth", required=True, help="CSV с разметкой ошибок")
    p.add_argument("--variant", default="lpr", choices=["posterior", "lpr", "lpr_freq"])
    p.add_argument("--priors", default="", help="JSON с частотами фонем (для lpr_freq)")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--select-threshold", action="store_true")
    p.add_argument("--threshold-truth", default="", help="отдельная разметка для подбора порога")
    p.add_argument("--device", default="")
    p.add_argument("--out", required=True, help="куда писать JSON с метриками")
    args = p.parse_args()

    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    model, cfg, phones, idx_to_phone = load_checkpoint(args.checkpoint, device)
    cache_map = load_cache_map(args.cache, args.name)
    truths = read_truth_manifest(args.truth)
    priors = None
    if args.priors:
        pri = json.load(open(args.priors, encoding="utf-8"))
        priors = pri.get("priors", pri)
    if args.variant == "lpr_freq" and not priors:
        p.error("для --variant lpr_freq нужен --priors")

    threshold = args.threshold
    if threshold is None and args.select_threshold:
        th_truths = read_truth_manifest(args.threshold_truth) if args.threshold_truth else truths
        scores, labels = collect_scores(
            model, args.cache, cache_map, th_truths, cfg, args.variant, device, priors
        )
        if not scores:
            print("нет данных для подбора порога")
            return 1
        threshold, _ = gop.select_threshold(scores, labels)
        print(f"подобран порог: {threshold:.4f}")
    if threshold is None:
        print("задайте --threshold или --select-threshold")
        return 1

    gop_cfg = gop.GopConfig(
        variant=args.variant, threshold=threshold,
        priors=priors if args.variant == "lpr_freq" else None,
    )
    pairs: list[tuple] = []
    per_utterance: list[dict] = []
    for t in truths:
        if t.utt_id not in cache_map:
            continue
        logmel = load_logmel_for(args.cache, cache_map[t.utt_id])
        ans = answer_from_logmel(model, logmel, t.phonemes, cfg, gop_cfg, device)
        pairs.append((ans, t))
        per_utterance.append(evaluate(ans, t))

    if not pairs:
        print("не нашлось высказываний с признаками")
        return 1

    result = {
        "threshold": threshold,
        "variant": args.variant,
        "priors": args.priors,
        "n_utterances": len(pairs),
        **evaluate_many(pairs),
        "per_phoneme": pool_per_phoneme(per_utterance),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"threshold": result["threshold"], "overall": result["overall"], "per_l1": result["per_l1"]},
                     indent=2, ensure_ascii=False))
    print(f"результаты сохранены в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
