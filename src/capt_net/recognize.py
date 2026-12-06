"""Способ 2: распознавание фонем по CTC и сравнение цепочек.

Распознанную цепочку сравниваем с ожидаемой по расстоянию Левенштейна. По
плану этот способ «видит замены, пропуски и вставки», поэтому его ответ
дополнительно содержит список вставок, а для каждой ожидаемой фонемы —
вердикт (норма / замена / пропуск).
"""
from __future__ import annotations

import numpy as np

from .lexicon import PHONEMES
from .types import Answer, PhonemeVerdict

BLANK_IDX = 0
"""Индекс CTC-blank (всегда первая метка)."""

CTC_PHONES: list[str] = ["<blank>"] + PHONEMES
"""Классы CTC: blank + 39 фонем (всего 40)."""

NUM_CTC_CLASSES = len(CTC_PHONES)

CTC_IDX: dict[str, int] = {p: i for i, p in enumerate(CTC_PHONES)}
"""Отображение фонемы в индекс CTC (blank = 0)."""


def greedy_decode(log_probs: np.ndarray, blank: int = BLANK_IDX) -> list[str]:
    """Жадное декодирование CTC: убрать blank и сжать повторы."""
    idxs = np.argmax(log_probs, axis=1)
    out: list[str] = []
    prev = blank
    for idx in idxs:
        idx = int(idx)
        if idx != blank and idx != prev:
            out.append(CTC_PHONES[idx])
        prev = idx
    return out


def levenshtein_align(a: list[str], b: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Выравнивание Левенштейна.

    Возвращает операции ``(тип, ожидаемая, распознанная)``, где тип —
    ``"match" | "sub" | "del" | "ins"``.
    """
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)

    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            ops.append(("match" if a[i - 1] == b[j - 1] else "sub", a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", a[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, b[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def build_answer_from_chains(expected: list[str], recognized: list[str]) -> Answer:
    """Сравнивает ожидаемую и распознанную цепочки и собирает :class:`Answer`.

    Оценка: ``1.0`` — норма, ``0.0`` — ошибка (замена или пропуск). Вставки
    перечисляются в ``Answer.insertions``.
    """
    verdicts: list[PhonemeVerdict] = []
    insertions: list[str] = []
    for op, e, r in levenshtein_align(expected, recognized):
        if op in ("match", "sub"):
            is_error = op == "sub"
            predicted = r if is_error else None
            diagnosis = f"вместо /{e}/ прозвучало /{r}/" if is_error else ""
            verdicts.append(PhonemeVerdict(e, is_error, 0.0 if is_error else 1.0, diagnosis, predicted))
        elif op == "del":
            verdicts.append(PhonemeVerdict(e, True, 0.0, f"звук /{e}/ пропущен", None))
        elif op == "ins" and r is not None:
            insertions.append(r)
    return Answer(verdicts, insertions)
