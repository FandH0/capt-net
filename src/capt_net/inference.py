"""Загрузка чекпойнта и инференс способа 1 (GOP).

Общий код для скрипта оценки и веб-тренажёра: берёт log-mel, строит признаки,
считает апостериорные вероятности кадров, выравнивает Витерби и собирает
:class:`~capt_net.types.Answer`.
"""
from __future__ import annotations

import numpy as np
import torch

from . import align, gop, lexicon
from .config import FeatureConfig
from .features import frame_features
from .models import FrameBiLSTM, FrameClassifier
from .types import Answer


def load_checkpoint(path: str, device: str = "cpu") -> tuple[FrameClassifier | FrameBiLSTM, FeatureConfig, list[str], dict[int, str]]:
    """Возвращает ``(model, feature_config, phones, idx_to_phone)``.

    По умолчанию чекпойнт считается MLP (старый формат без ``arch``);
    ``arch="bilstm"`` загружает :class:`FrameBiLSTM` (Э6).
    """
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("arch", "mlp") == "bilstm":
        model = FrameBiLSTM(
            ckpt["input_dim"],
            ckpt.get("hidden_dim", ckpt.get("hidden", 256)),
            ckpt.get("num_layers", 2),
            ckpt["num_classes"],
            ckpt.get("dropout", 0.0),
        )
    else:
        model = FrameClassifier(ckpt["input_dim"], ckpt["hidden"], ckpt["num_classes"], ckpt["context"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    cfg = FeatureConfig.from_dict(ckpt["feature_config"])
    phones = ckpt["phones"]
    idx_to_phone = {i: p for i, p in enumerate(phones)}
    return model, cfg, phones, idx_to_phone


@torch.no_grad()
def log_posteriors(model: FrameClassifier | FrameBiLSTM, feats: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    """Лог-апостериорные вероятности кадров ``(T, C)``."""
    model.eval()
    if getattr(model, "is_sequence_model", False):
        x = torch.from_numpy(feats).to(device)
        return torch.log_softmax(model(x), dim=1).cpu().numpy()
    x = torch.from_numpy(feats).to(device)
    outs = []
    for i in range(0, x.shape[0], batch):
        outs.append(torch.log_softmax(model(x[i:i + batch]), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def answer_from_logmel(
    model: FrameClassifier,
    logmel: np.ndarray,
    phonemes: list[str],
    feature_config: FeatureConfig,
    gop_config: gop.GopConfig,
    device: str,
    batch: int = 4096,
) -> Answer:
    """Полный инференс способа 1 по log-mel одной фразы."""
    feats = frame_features(logmel, feature_config)
    ids = [lexicon.PHONE_TO_IDX[p] for p in phonemes]
    logp = log_posteriors(model, feats, device, batch)
    ali = align.viterbi_alignment(logp, ids)
    return gop.build_answer(logp, ali, ids, lexicon.IDX_TO_PHONE, gop_config)
