"""Загрузка чекпойнта и инференс способа 2 (CTC).

Общий код для скриптов оценки и кросс-валидации способа 2.
"""
from __future__ import annotations

import numpy as np
import torch

from . import recognize
from .config import FeatureConfig
from .features import frame_features
from .models import PhonemeCTC
from .types import Answer


def load_checkpoint(path: str, device: str = "cpu") -> tuple[PhonemeCTC, FeatureConfig]:
    """Возвращает ``(model, feature_config)`` для чекпойнта CTC."""
    ckpt = torch.load(path, map_location=device)
    model = PhonemeCTC(ckpt["input_dim"], ckpt["hidden"], ckpt["num_classes"], ckpt["num_layers"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    cfg = FeatureConfig.from_dict(ckpt["feature_config"])
    return model, cfg


@torch.no_grad()
def decode_logmel(
    model: PhonemeCTC,
    logmel: np.ndarray,
    feature_config: FeatureConfig,
    device: str = "cpu",
) -> list[str]:
    """Жадное декодирование CTC по log-mel одной фразы."""
    feats = frame_features(logmel, feature_config)
    x = torch.from_numpy(feats).unsqueeze(0).to(device)
    logp = torch.log_softmax(model(x)[0], dim=1).cpu().numpy()
    return recognize.greedy_decode(logp)


def answer_from_logmel(
    model: PhonemeCTC,
    logmel: np.ndarray,
    phonemes: list[str],
    feature_config: FeatureConfig,
    device: str = "cpu",
) -> Answer:
    """Полный инференс способа 2 по log-mel одной фразы."""
    recognized = decode_logmel(model, logmel, feature_config, device)
    return recognize.build_answer_from_chains(phonemes, recognized)
