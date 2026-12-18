"""Э5: сравнение общего и пер-фонемного порога GOP (CV по L1).

Для каждого фолда на train-части подбирается общий порог (максимум F1) и
пороги по фонемам; на test-части сравниваются два варианта. Ответы строятся
одним и тем же gop.build_answer, модель и признаки не меняются.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import align, gop, lexicon  # noqa: E402
from capt_net.datasets import read_truth_manifest  # noqa: E402
from capt_net.evaluate import evaluate, evaluate_many, pool_per_phoneme  # noqa: E402
from capt_net.features import frame_features  # noqa: E402
from capt_net.inference import load_checkpoint, log_posteriors  # noqa: E402


def load_cache_map(cache_dir: str, name: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["utt_id"]] = r["npy"]
    return rows


def collect_scores_phones(model, cache_dir, cache_map, truths, cfg, variant, device, priors=None):
    scores: list[float] = []
    labels: list[bool] = []
    phones: list[str] = []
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
        ss = gop.compute_gop(logp, ali, ids, variant, prior_list)
        scores.extend(ss)
        labels.extend(t.is_error)
        phones.extend(t.phonemes)
    return scores, labels, phones


def select_per_phone(scores, labels, phones, min_total=20, min_err=3, min_ok=5):
    by = defaultdict(lambda: ([], []))
    for s, y, ph in zip(scores, labels, phones):
        by[ph][0].append(s)
        by[ph][1].append(y)
    per = {}
    for ph, (s, y) in by.items():
        if len(s) >= min_total and sum(y) >= min_err and (len(y) - sum(y)) >= min_ok:
            thr, _ = gop.select_threshold(s, y)
            per[ph] = thr
    return per


def fp_by_phoneme(pairs) -> dict[str, int]:
    out: Counter[str] = Counter()
    for ans, t in pairs:
        ev = evaluate(ans, t)
        for ph, d in ev["per_phoneme"].items():
            out[ph] += d["fp"]
    return dict(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--variant", default="lpr", choices=["posterior", "lpr", "lpr_freq"])
    p.add_argument("--priors", default="")
    p.add_argument("--device", default="")
    p.add_argument("--min-total", type=int, default=20)
    p.add_argument("--min-err", type=int, default=3)
    p.add_argument("--min-ok", type=int, default=5)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, phones, idx_to_phone = load_checkpoint(args.checkpoint, device)
    cache_map = load_cache_map(args.cache, args.name)
    priors = None
    if args.priors:
        pri = json.load(open(args.priors, encoding="utf-8"))
        priors = pri.get("priors", pri)
    if args.variant == "lpr_freq" and not priors:
        p.error("для --variant lpr_freq нужен --priors")

    train_files = sorted(glob.glob(os.path.join(args.folds, "fold*_train.csv")))
    fold_results = []
    for train_csv in train_files:
        test_csv = train_csv.replace("_train.csv", "_test.csv")
        fold_name = os.path.basename(train_csv).replace("_train.csv", "")
        train_t = read_truth_manifest(train_csv)
        test_t = read_truth_manifest(test_csv)
        scores, labels, phone_list = collect_scores_phones(
            model, args.cache, cache_map, train_t, cfg, args.variant, device, priors
        )
        t_global, _ = gop.select_threshold(scores, labels)
        per = select_per_phone(
            scores, labels, phone_list, args.min_total, args.min_err, args.min_ok
        )

        pairs_g, pairs_p = [], []
        for t in test_t:
            if t.utt_id not in cache_map:
                continue
            logmel = np.load(os.path.join(args.cache, cache_map[t.utt_id]))
            feats = frame_features(logmel, cfg)
            ids = [lexicon.PHONE_TO_IDX[p] for p in t.phonemes]
            logp = log_posteriors(model, feats, device)
            ali = align.viterbi_alignment(logp, ids)
            for cfg_name, pairs in (("global", pairs_g), ("per_phone", pairs_p)):
                if cfg_name == "global":
                    gcfg = gop.GopConfig(variant=args.variant, threshold=t_global,
                                         priors=priors if args.variant == "lpr_freq" else None)
                else:
                    gcfg = gop.GopConfig(variant=args.variant, threshold=t_global,
                                         per_phoneme=per,
                                         priors=priors if args.variant == "lpr_freq" else None)
                ans = gop.build_answer(logp, ali, ids, idx_to_phone, gcfg)
                pairs.append((ans, t))
        og = evaluate_many(pairs_g)["overall"]
        op = evaluate_many(pairs_p)["overall"]
        fold_results.append({
            "fold": fold_name, "threshold": t_global, "n_per_phone": len(per),
            **op, "global": og,
            "fp_by_phoneme": fp_by_phoneme(pairs_p),
            "global_fp_by_phoneme": fp_by_phoneme(pairs_g),
        })
        print(f"{fold_name}: global F1={og['f1']:.4f}, per-phone F1={op['f1']:.4f}, "
              f"phones={len(per)}/39", flush=True)

    def mean_std(key: str):
        vals = [r[key] for r in fold_results]
        return float(np.mean(vals)), float(np.std(vals))

    f1p, f1p_std = mean_std("f1")
    global_f1s = [r["global"]["f1"] for r in fold_results]
    f1g = float(np.mean(global_f1s))
    f1g_std = float(np.std(global_f1s))
    result = {
        "variant": args.variant,
        "priors": args.priors,
        "min_total": args.min_total, "min_err": args.min_err, "min_ok": args.min_ok,
        "folds": fold_results,
        "f1_mean": f1p, "f1_std": f1p_std,
        "precision_mean": float(np.mean([r["precision"] for r in fold_results])),
        "recall_mean": float(np.mean([r["recall"] for r in fold_results])),
        "diagnosis_accuracy_mean": float(np.mean([r["diagnosis_accuracy"] for r in fold_results])),
        "insertion_f1_mean": float(np.mean([r["insertion_f1"] for r in fold_results])),
        "global_f1_mean": f1g, "global_f1_std": f1g_std,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"per-phone F1 = {f1p:.4f} ± {f1p_std:.4f}; "
          f"global F1 = {f1g:.4f} ± {f1g_std:.4f} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
