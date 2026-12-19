"""Модели.

* :class:`FrameClassifier` — классификатор кадров (способ 1, GOP);
* :class:`FrameBiLSTM` — альтернативный кадровый классификатор (Э6);
* :class:`PhonemeCTC` — распознаватель фонем на CTC (способ 2).
"""
from .bilstm import BiLSTM, FrameBiLSTM
from .ctc import PhonemeCTC
from .mlp import FrameClassifier, count_parameters, splice_context

__all__ = ["FrameClassifier", "FrameBiLSTM", "PhonemeCTC", "BiLSTM", "count_parameters", "splice_context"]
