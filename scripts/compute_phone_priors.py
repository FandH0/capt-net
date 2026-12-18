"""Частоты фонем для варианта lpr_freq (эксперимент Э4).

Считает распределение ожидаемых фонем по текстам обучающего набора через
CMUdict. Для сглаживания используется add-one по 39 фонемам.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net.lexicon import PHONEMES, parse_cmudict, sentence_to_phones  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default="data/cache/logmel80_v1")
    p.add_argument("--name", default="train20h", help="имя набора в кеше (для текстов)")
    p.add_argument("--cmudict", default="data/raw/cmudict.dict")
    p.add_argument("--out", default="results/gop_priors_train20h.json")
    args = p.parse_args()

    cmudict = parse_cmudict(args.cmudict)
    counts: Counter[str] = Counter()
    with open(os.path.join(args.cache, f"{args.name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            text = r.get("text", "")
            if text:
                counts.update(sentence_to_phones(cmudict, text, drop_oov=True))

    total = sum(counts.values())
    smooth_total = total + len(PHONEMES)
    priors = {ph: (counts[ph] + 1) / smooth_total for ph in PHONEMES}
    out = {
        "name": args.name,
        "total_phones": total,
        "counts": {ph: int(counts[ph]) for ph in PHONEMES},
        "priors": priors,
        "smoothing": "add-one over 39 phonemes",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    top = sorted(priors.items(), key=lambda kv: -kv[1])[:6]
    print(f"total phones: {total}, priors saved to {args.out}")
    print("top:", ", ".join(f"{k}={v:.4f}" for k, v in top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
