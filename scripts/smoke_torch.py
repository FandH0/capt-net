"""Smoke-тест torch-части на CPU: формы моделей, CTCLoss, инференс GOP, CTC-декод.

Запуск::

    uv run python scripts/smoke_torch.py

Не требует GPU и данных. Если torch не установлен — завершается без ошибки.
"""
from __future__ import annotations

import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

try:
    import torch
except ImportError:
    print("torch не установлен — smoke-тест пропущен (выполните `uv sync`)")
    raise SystemExit(0)

from capt_net import lexicon, recognize  # noqa: E402
from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.features import frame_features  # noqa: E402
from capt_net.gop import GopConfig  # noqa: E402
from capt_net.inference import answer_from_logmel, log_posteriors  # noqa: E402
from capt_net.models import FrameClassifier, PhonemeCTC, count_parameters  # noqa: E402


def main() -> int:
    torch.manual_seed(0)
    device = "cpu"
    n_classes = len(lexicon.ALL_PHONES)

    m = FrameClassifier(39, [64, 64], n_classes, context=1)
    assert m(torch.randn(8, 39)).shape == (8, n_classes)          # 2D
    assert m(torch.randn(2, 20, 39)).shape == (2, 20, n_classes)  # 3D
    print("FrameClassifier OK, params:", count_parameters(m))

    ctc = PhonemeCTC(39, 32, recognize.NUM_CTC_CLASSES, num_layers=1)
    logits = ctc(torch.randn(2, 30, 39))
    assert logits.shape == (2, 30, recognize.NUM_CTC_CLASSES)
    print("PhonemeCTC OK, params:", count_parameters(ctc))

    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        torch.log_softmax(logits.detach(), dim=2).permute(1, 0, 2),
        torch.tensor([[1, 2], [3, 0]]),
        torch.tensor([30, 30]),
        torch.tensor([2, 1]),
    )
    assert torch.isfinite(loss), loss
    print("CTCLoss OK:", float(loss.detach()))

    cfg = FeatureConfig()
    logmel = np.random.randn(60, cfg.n_mels).astype(np.float16)
    logp = log_posteriors(m, frame_features(logmel, cfg), device)
    assert logp.ndim == 2 and logp.shape[0] == 60, logp.shape
    ans = answer_from_logmel(m, logmel, ["IY", "T"], cfg,
                             GopConfig(variant="lpr", threshold=0.0), device)
    assert len(ans.verdicts) == 2
    print("GOP inference OK")

    phones = recognize.greedy_decode(np.random.randn(20, recognize.NUM_CTC_CLASSES))
    assert isinstance(phones, list)
    print("CTC decode OK")

    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
