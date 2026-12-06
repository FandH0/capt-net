"""Модели кадрового классификатора (способ 1)."""
from .mlp import FrameClassifier, count_parameters, splice_context

__all__ = ["FrameClassifier", "count_parameters", "splice_context"]
