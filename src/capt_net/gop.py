"""GOP-оценка, диагноз и пороги (способ 1).

GOP (Goodness of Pronunciation) считает, насколько хорошо кадры, отданные
фонеме выравниванием, согласуются с апостериорной вероятностью этой фонемы.
Реализованы три варианта (эксперимент Э4):

* ``"posterior"`` — средняя апостериорная вероятность фонемы;
* ``"lpr"`` — log posterior ratio: ``log P(p) - log max_{q≠p} P(q)``;
* ``"lpr_freq"`` — LPR с поправкой на априорную частоту фонемы.

Во всех вариантах чем меньше оценка, тем вероятнее ошибка.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Answer, PhonemeVerdict

_EPS = 1e-10


@dataclass
class GopConfig:
    """Настройки способа 1 на этапе инференса."""

    variant: str = "lpr"
    """``"posterior"`` | ``"lpr"`` | ``"lpr_freq"``."""

    threshold: float | None = None
    """Общий порог. Ошибка, если ``score < threshold``."""

    per_phoneme: dict[str, float] | None = None
    """Свои пороги по фонемам (приоритетнее общего)."""

    priors: dict[str, float] | None = None
    """Априорные частоты фонем (по строковым именам) для ``"lpr_freq"``."""


def compute_gop(
    log_posteriors: np.ndarray,
    alignment: np.ndarray,
    phoneme_ids: list[int],
    variant: str = "lpr",
    priors: list[float] | None = None,
) -> list[float]:
    """Считает GOP для каждой позиции ожидаемой цепочки.

    ``priors`` (если задан) — список априорных частот, выровненный по
    ``phoneme_ids``. Возвращает оценки той же длины, что и ``phoneme_ids``.
    """
    log_posteriors = np.asarray(log_posteriors, dtype=np.float32)
    posterior = np.exp(log_posteriors)
    scores: list[float] = []

    for i, pid in enumerate(phoneme_ids):
        mask = alignment == i
        if not mask.any():
            scores.append(float("-inf"))
            continue
        seg_post = posterior[mask, pid]  # P(expected | frame)

        if variant == "posterior":
            scores.append(float(seg_post.mean()))
        elif variant in ("lpr", "lpr_freq"):
            others = posterior[mask].copy()
            others[:, pid] = 0.0
            max_other = others.max(axis=1)
            lpr = np.log(np.maximum(seg_post, _EPS)) - np.log(np.maximum(max_other, _EPS))
            score = float(lpr.mean())
            if variant == "lpr_freq" and priors is not None and priors[i] > 0:
                score += float(np.log(priors[i]))
            scores.append(score)
        else:
            raise ValueError(f"неизвестный вариант GOP: {variant!r}")
    return scores


def segment_actual(
    log_posteriors: np.ndarray,
    alignment: np.ndarray,
    phoneme_ids: list[int],
    idx_to_phone: dict[int, str],
    position: int,
) -> str:
    """Какой звук, скорее всего, прозвучал вместо ожидаемого на позиции."""
    mask = alignment == position
    if not mask.any():
        return ""
    mean_post = np.exp(log_posteriors[mask]).mean(axis=0)
    mean_post[phoneme_ids[position]] = -np.inf
    return idx_to_phone[int(mean_post.argmax())]


def build_answer(
    log_posteriors: np.ndarray,
    alignment: np.ndarray,
    phoneme_ids: list[int],
    idx_to_phone: dict[int, str],
    config: GopConfig,
) -> Answer:
    """Собирает :class:`~capt_net.types.Answer` способа 1 по выравниванию."""
    priors: list[float] | None = None
    if config.variant == "lpr_freq" and config.priors:
        priors = [config.priors.get(idx_to_phone[p], 0.0) for p in phoneme_ids]

    scores = compute_gop(log_posteriors, alignment, phoneme_ids, config.variant, priors)

    verdicts: list[PhonemeVerdict] = []
    for i, (pid, score) in enumerate(zip(phoneme_ids, scores)):
        ph = idx_to_phone[pid]
        thr = config.threshold
        if config.per_phoneme and ph in config.per_phoneme:
            thr = config.per_phoneme[ph]
        if thr is None:
            raise ValueError("нужен порог: задайте threshold или per_phoneme")

        is_error = bool(score < thr)
        predicted_phone: str | None = None
        diagnosis = ""
        if is_error:
            predicted_phone = segment_actual(log_posteriors, alignment, phoneme_ids, idx_to_phone, i)
            diagnosis = f"вместо /{ph}/ прозвучало /{predicted_phone}/"
        verdicts.append(PhonemeVerdict(ph, is_error, float(score), diagnosis, predicted_phone))

    return Answer(verdicts)


def select_threshold(scores: list[float], is_error: list[bool], n_steps: int = 200) -> tuple[float, float]:
    """Подбирает общий порог по максимуму F1. Возвращает ``(порог, F1)``."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_error, dtype=bool)
    best_thr, best_f1 = float("-inf"), -1.0
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < _EPS:
        return lo, 0.0
    for thr in np.linspace(lo - 1e-6, hi + 1e-6, n_steps):
        pred = scores < thr
        tp = int((pred & y).sum())
        fp = int((pred & ~y).sum())
        fn = int((~pred & y).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return float(best_thr), best_f1
