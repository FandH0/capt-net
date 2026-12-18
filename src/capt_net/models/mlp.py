"""Классификатор кадров (способ 1) — MLP на PyTorch.

По признакам одного кадра предсказывает класс фонемы. Контекст (соседние
кадры) подключается опционально склейкой ``2*context+1`` кадров.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def splice_context(x: torch.Tensor, context: int) -> torch.Tensor:
    """Склеивает ``2*context+1`` соседних кадров по признакам.

    ``x`` — ``(B, T, D)``; края дополняются репликацией. Возвращает
    ``(B, T, D*(2*context+1))``.
    """
    if context <= 0:
        return x
    b, t, d = x.shape
    padded = F.pad(x, (0, 0, context, context), mode="replicate")
    chunks = [padded[:, i:i + t, :] for i in range(2 * context + 1)]
    return torch.cat(chunks, dim=2)


class FrameClassifier(nn.Module):
    """MLP-классификатор кадров.

    Args:
        input_dim: размерность признаков одного кадра (без контекста).
        hidden_dims: размеры скрытых слоёв, например ``[256, 256]``.
        num_classes: число классов (SIL + 39 фонем = 40).
        context: число кадров контекста слева и справа.
        dropout: dropout между скрытыми слоями.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        num_classes: int,
        context: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.context = context
        self.window = 2 * context + 1

        layers: list[nn.Module] = []
        prev = input_dim * self.window
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = hidden
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` — ``(B, T, D)`` → ``(B, T, C)``; ``(B, D)`` → ``(B, C)``."""
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(1)
        x = splice_context(x, self.context)
        out = self.net(x)
        if was_2d:
            out = out.squeeze(1)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
