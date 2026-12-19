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


class FrameBiLSTM(nn.Module):
    """Кадровый классификатор на BiLSTM (альтернатива MLP, Э6).

    Принимает последовательность кадров ``(B, T, D)`` и возвращает логиты
    ``(B, T, C)``; для одиночного высказывания допускается ``(T, D) ->
    (T, C)``. В отличие от MLP, двунаправленный контекст здесь встроен в
    рекуррентный энкодер, поэтому ``splice_context`` не нужен.
    """

    is_sequence_model = True

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 40,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.encoder = BiLSTM(input_dim, hidden_dim, num_layers, dropout)
        self.head = nn.Linear(self.encoder.out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(0)
        out = self.encoder(x)
        logits = self.head(out)
        if was_2d:
            logits = logits.squeeze(0)
        return logits
