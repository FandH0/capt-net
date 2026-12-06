"""Модели.

* :class:`FrameClassifier` — классификатор кадров (способ 1, GOP);
* :class:`PhonemeCTC` — распознаватель фонем на CTC (способ 2).
"""
from .bilstm import BiLSTM
from .ctc import PhonemeCTC
from .mlp import FrameClassifier, count_parameters, splice_context

__all__ = ["FrameClassifier", "PhonemeCTC", "BiLSTM", "count_parameters", "splice_context"]
