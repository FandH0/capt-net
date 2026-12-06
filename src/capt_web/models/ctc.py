"""Распознаватель фонем на CTC (способ 2).

BiLSTM + линейный слой дают логиты по ``T`` кадрам на ``C`` классов
(blank + 39 фонем). Обучение идёт функцией потерь ``CTCLoss``; на инференсе
применяется жадное декодирование из :mod:`capt_web.recognize`.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .bilstm import BiLSTM


class PhonemeCTC(nn.Module):
    """BiLSTM + проекция в логиты классов CTC.

    Args:
        input_dim: размерность признаков кадра.
        hidden_dim: размерность скрытого состояния BiLSTM (в направлении).
        num_classes: число классов (1 blank + 39 фонем = 40).
        num_layers: число слоёв BiLSTM.
        dropout: dropout.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, num_layers: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.encoder = BiLSTM(input_dim, hidden_dim, num_layers, dropout)
        self.fc = nn.Linear(self.encoder.out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` — ``(B, T, D)``; возвращает логиты ``(B, T, num_classes)``."""
        return self.fc(self.encoder(x))
