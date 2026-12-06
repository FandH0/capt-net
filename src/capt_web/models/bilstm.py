"""BiLSTM-энкодер для способа 2 (CTC)."""
from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    """Многослойный двунаправленный LSTM.

    Args:
        input_dim: размерность признаков кадра.
        hidden_dim: размерность скрытого состояния (в каждом направлении).
        num_layers: число слоёв.
        dropout: dropout между слоями (не применяется при одном слое).
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dim = 2 * hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` — ``(B, T, D)``; возвращает ``(B, T, 2*hidden)``."""
        out, _ = self.lstm(x)
        return out
