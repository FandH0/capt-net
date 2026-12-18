"""Создаёт демо-чекпоинт способа 1 со случайными весами (для проверки UI).

Нужен, чтобы запустить веб-тренажёр до обучения на реальных данных. Предсказания
такого чекпоинта бессмысленны — он только проверяет, что сервер поднимается.

Пример::

    uv run python scripts/make_demo_checkpoint.py --out checkpoints/gop/demo.pt
"""
from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import torch  # noqa: E402

from capt_net import lexicon  # noqa: E402
from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.models import FrameClassifier  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="checkpoints/gop/demo.pt")
    p.add_argument("--hidden", default="64,64")
    p.add_argument("--context", type=int, default=1)
    args = p.parse_args()

    cfg = FeatureConfig()
    input_dim = cfg.n_mfcc * (1 + int(cfg.use_delta) + int(cfg.use_delta2))
    hidden = [int(x) for x in args.hidden.split(",") if x]
    model = FrameClassifier(input_dim, hidden, len(lexicon.ALL_PHONES), args.context)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "input_dim": input_dim,
        "hidden": hidden,
        "num_classes": len(lexicon.ALL_PHONES),
        "context": args.context,
        "phones": lexicon.ALL_PHONES,
        "feature_config": cfg.to_dict(),
        "model_state": model.state_dict(),
    }, args.out)
    print(f"демо-чекпоинт сохранён: {args.out} (случайные веса, предсказания бессмысленны)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
