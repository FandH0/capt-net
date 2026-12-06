"""Выравнивание кадров по ожидаемой фонемной цепочке.

* :func:`uniform_alignment` — равномерное (flat) выравнивание для итерации 0
  flat start;
* :func:`viterbi_alignment` — принудительное выравнивание Витерби по
  апостериорным вероятностям кадров (лево-правый HMM с самопереходом,
  каждая фонема длится не менее ``min_frames`` кадра).
"""
from __future__ import annotations

import numpy as np


def uniform_alignment(n_frames: int, n_phones: int) -> np.ndarray:
    """Равномерно распределяет ``n_frames`` кадров между ``n_phones`` фонемами.

    Возвращает ``(n_frames,)`` индексов позиций ``0..n_phones-1``.
    """
    if n_phones <= 0:
        raise ValueError("n_phones должен быть положительным")
    edges = (np.arange(n_phones + 1) * n_frames) // n_phones
    labels = np.empty(n_frames, dtype=np.int64)
    for i in range(n_phones):
        labels[edges[i]:edges[i + 1]] = i
    return labels


def viterbi_alignment(
    log_posteriors: np.ndarray,
    phoneme_ids: list[int],
    min_frames: int = 1,
) -> np.ndarray:
    """Принудительное выравнивание Витерби.

    ``log_posteriors`` — ``(T, K)`` логарифмы апостериорных вероятностей
    кадров; ``phoneme_ids`` — индексы ожидаемых фонем (длина ``N``).

    Возвращает ``(T,)`` индексов позиций ``0..N-1``.
    """
    log_posteriors = np.asarray(log_posteriors, dtype=np.float32)
    if log_posteriors.ndim != 2:
        raise ValueError("log_posteriors должен быть матрицей (T, K)")
    t_max, _ = log_posteriors.shape
    n_phones = len(phoneme_ids)
    if n_phones == 0:
        raise ValueError("пустая последовательность фонем")
    if t_max < n_phones * min_frames:
        raise ValueError(
            f"кадров {t_max} меньше, чем нужно для {n_phones} фонем "
            f"(мин. {n_phones * min_frames})"
        )

    neg_inf = -np.inf
    dp = np.full((t_max, n_phones), neg_inf, dtype=np.float64)
    back = np.zeros((t_max, n_phones), dtype=np.int64)
    dp[0, 0] = float(log_posteriors[0, phoneme_ids[0]])

    for t in range(1, t_max):
        for i in range(n_phones):
            pid = phoneme_ids[i]
            stay = dp[t - 1, i] + float(log_posteriors[t, pid])
            move = neg_inf
            if i > 0 and t >= i * min_frames:
                move = dp[t - 1, i - 1] + float(log_posteriors[t, pid])
            if stay >= move:
                dp[t, i] = stay
                back[t, i] = i
            else:
                dp[t, i] = move
                back[t, i] = i - 1

    if not np.isfinite(dp[-1, -1]):
        raise ValueError("не удалось выровнять: цепочка недостижима")

    alignment = np.empty(t_max, dtype=np.int64)
    i = n_phones - 1
    for t in range(t_max - 1, -1, -1):
        alignment[t] = i
        i = int(back[t, i])
    return alignment


def alignment_to_frame_labels(alignment: np.ndarray, phoneme_ids: list[int]) -> np.ndarray:
    """Превращает позиции выравнивания в метки классов для каждого кадра."""
    phoneme_ids = np.asarray(phoneme_ids, dtype=np.int64)
    return phoneme_ids[alignment]
