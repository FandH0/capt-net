"""Кросс-валидация по L1 для способа 1 (GOP).

Пример::

    uv run python scripts/run_cv.py \
        --checkpoint checkpoints/gop/best.pt \
        --cache data/cache/logmel80_v1 --name l2arctic \
        --folds experiments/truth/folds \
        --variant lpr --out results/gop_cv.json

Для каждого фолда порог подбирается на обучающей части, F1 считается на
тестовой. Выводит среднее и разброс по фолдам (план: «в отчёт идут среднее и
разброс по шести фолдам»).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import align, gop, lexicon  # noqa: E402
from capt_net.datasets import read_truth_manifest  # noqa: E402
from capt_net.evaluate import evaluate_many  # noqa: E402
from capt_net.features import frame_features  # noqa: E402
from capt_net.inference import answer_from_logmel, load_checkpoint, log_posteriors  # noqa: E402
from capt_net.types import GroundTruth  # noqa: E402


def load_cache_map(cache_dir: str, name: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["utt_id"]] = r["npy"]
    return rows


def collect_scores(
    model, cache_dir, cache_map, truths, cfg, variant, device,
    priors: dict[str, float] | None = None,
) -> tuple[list[float], list[bool]]:
    scores: list[float] = []
    labels: list[bool] = []
    for t in truths:
        if t.utt_id not in cache_map:
            continue
        logmel = np.load(os.path.join(cache_dir, cache_map[t.utt_id]))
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
    p.add_argument("--name", required=True)
    p.add_argument("--folds", required=True, help="каталог с fold{i}_train/test.csv")
    p.add_argument("--variant", default="lpr", choices=["posterior", "lpr", "lpr_freq"])
    p.add_argument("--priors", default="", help="JSON с частотами фонем (для lpr_freq)")
    p.add_argument("--device", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    model, cfg, phones, idx = load_checkpoint(args.checkpoint, device)
    cache_map = load_cache_map(args.cache, args.name)
    priors = None
    if args.priors:
        pri = json.load(open(args.priors, encoding="utf-8"))
        priors = pri.get("priors", pri)
    if args.variant == "lpr_freq" and not priors:
        p.error("для --variant lpr_freq нужен --priors")

    train_files = sorted(glob.glob(os.path.join(args.folds, "fold*_train.csv")))
    if not train_files:
        print(f"не найдены fold{i}_train.csv в {args.folds}")
        return 1

    fold_results = []
    for train_csv in train_files:
        test_csv = train_csv.replace("_train.csv", "_test.csv")
        fold_name = os.path.basename(train_csv).replace("_train.csv", "")
        if not os.path.exists(test_csv):
            print(f"нет {test_csv}, пропускаю")
            continue

        train_t = read_truth_manifest(train_csv)
        test_t = read_truth_manifest(test_csv)
        scores, labels = collect_scores(
            model, args.cache, cache_map, train_t, cfg, args.variant, device, priors
        )
        if not scores:
            print(f"{fold_name}: нет данных для порога, пропускаю")
            continue
        threshold, _ = gop.select_threshold(scores, labels)

        gop_cfg = gop.GopConfig(
            variant=args.variant, threshold=threshold,
            priors=priors if args.variant == "lpr_freq" else None,
        )
        pairs: list[tuple] = []
        for t in test_t:
            if t.utt_id not in cache_map:
                continue
            logmel = np.load(os.path.join(args.cache, cache_map[t.utt_id]))
            ans = answer_from_logmel(model, logmel, t.phonemes, cfg, gop_cfg, device)
            pairs.append((ans, t))
        overall = evaluate_many(pairs)["overall"]
        fold_results.append({"fold": fold_name, "threshold": threshold, **overall})
        print(f"{fold_name}: threshold={threshold:.4f} F1={overall['f1']:.4f}")

    f1s = [r["f1"] for r in fold_results]
    result = {
        "variant": args.variant,
        "priors": args.priors,
        "folds": fold_results,
        "f1_mean": float(np.mean(f1s)) if f1s else 0.0,
        "f1_std": float(np.std(f1s)) if f1s else 0.0,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"F1 (mean±std) = {result['f1_mean']:.4f} ± {result['f1_std']:.4f}")
    print(f"результаты сохранены в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
