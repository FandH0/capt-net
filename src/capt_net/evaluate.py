"""Общий модуль оценки (evaluate.py).

Принимает ответы в общем формате (:class:`~capt_net.types.Answer`) и эталонную
разметку (:class:`~capt_net.types.GroundTruth`), считает precision, recall, F1
и точность диагноза: в целом, по фонемам и по родному языку (L1).

Один и тот же модуль используется для обоих способов — это условие честной
оценки из плана. Вставки (``Answer.insertions`` / ``GroundTruth.insertions``)
входят в общие precision/recall/F1 и отдельно считаются в
``insertion_precision``/``insertion_recall``/``insertion_f1``. Вставки
сопоставляются по составу (мультимножеству), без учёта позиции.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .types import Answer, GroundTruth


def _insertion_counts(predicted: list[str], truth: list[str | None]) -> tuple[int, int, int]:
    """Сопоставляет предсказанные вставки с эталонными (мультимножество).

    Эталонная вставка с неизвестной фонемой (``None``) может соответствовать
    любой оставшейся предсказанной вставке. Возвращает ``(tp, fp, fn)``.
    """
    true_known = Counter(x for x in truth if x is not None)
    pred_counts = Counter(predicted)
    tp_known = sum(min(n, pred_counts.get(phone, 0)) for phone, n in true_known.items())
    unknown_true = sum(1 for x in truth if x is None)
    tp_unknown = min(unknown_true, max(0, len(predicted) - tp_known))
    tp = tp_known + tp_unknown
    return tp, len(predicted) - tp, len(truth) - tp


def evaluate(predicted: Answer, truth: GroundTruth) -> dict:
    """Считает метрики для одной фразы.

    Диагноз засчитывается, если ошибка найдена (и она действительно ошибка),
    а предсказанный звук совпал с эталонным ``actual``.
    """
    if len(predicted.verdicts) != len(truth.phonemes):
        raise ValueError("длина ответа не совпадает с эталоном")

    tp = fp = fn = 0
    diag_correct = diag_total = 0
    per_phone: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "diag_correct": 0, "diag_total": 0})

    for pv, expected, is_err, actual in zip(
        predicted.verdicts, truth.phonemes, truth.is_error, truth.actual
    ):
        found = pv.is_error
        if found and is_err:
            tp += 1
            per_phone[expected]["tp"] += 1
            if pv.predicted_phone is not None and actual is not None:
                diag_total += 1
                per_phone[expected]["diag_total"] += 1
                if pv.predicted_phone == actual:
                    diag_correct += 1
                    per_phone[expected]["diag_correct"] += 1
        elif found and not is_err:
            fp += 1
            per_phone[expected]["fp"] += 1
        elif not found and is_err:
            fn += 1
            per_phone[expected]["fn"] += 1

    # Вставки (ошибки добавления) — в общие метрики и отдельно.
    ins_tp, ins_fp, ins_fn = _insertion_counts(predicted.insertions, truth.insertions)
    tp += ins_tp
    fp += ins_fp
    fn += ins_fn

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    diag_acc = diag_correct / diag_total if diag_total else 0.0

    ins_precision = ins_tp / (ins_tp + ins_fp) if ins_tp + ins_fp else 0.0
    ins_recall = ins_tp / (ins_tp + ins_fn) if ins_tp + ins_fn else 0.0
    ins_f1 = 2 * ins_precision * ins_recall / (ins_precision + ins_recall) if ins_precision + ins_recall else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "diagnosis_accuracy": diag_acc,
        "diag_correct": int(diag_correct),
        "diag_total": int(diag_total),
        "ins_tp": int(ins_tp),
        "ins_fp": int(ins_fp),
        "ins_fn": int(ins_fn),
        "insertion_precision": ins_precision,
        "insertion_recall": ins_recall,
        "insertion_f1": ins_f1,
        "per_phoneme": dict(per_phone),
    }


def pool(results: list[dict]) -> dict:
    """Объединяет метрики нескольких фраз (микро-усреднение)."""
    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)
    diag_correct = sum(r.get("diag_correct", 0) for r in results)
    diag_total = sum(r.get("diag_total", 0) for r in results)
    ins_tp = sum(r.get("ins_tp", 0) for r in results)
    ins_fp = sum(r.get("ins_fp", 0) for r in results)
    ins_fn = sum(r.get("ins_fn", 0) for r in results)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    diag_acc = diag_correct / diag_total if diag_total else 0.0
    ins_precision = ins_tp / (ins_tp + ins_fp) if ins_tp + ins_fp else 0.0
    ins_recall = ins_tp / (ins_tp + ins_fn) if ins_tp + ins_fn else 0.0
    ins_f1 = 2 * ins_precision * ins_recall / (ins_precision + ins_recall) if ins_precision + ins_recall else 0.0
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": precision, "recall": recall, "f1": f1,
        "diagnosis_accuracy": diag_acc,
        "ins_tp": int(ins_tp), "ins_fp": int(ins_fp), "ins_fn": int(ins_fn),
        "insertion_precision": ins_precision,
        "insertion_recall": ins_recall,
        "insertion_f1": ins_f1,
    }


def evaluate_many(pairs: list[tuple[Answer, GroundTruth]]) -> dict:
    """Оценка набора фраз: общие метрики + разбивка по L1."""
    by_l1: dict[str, list[dict]] = defaultdict(list)
    for predicted, truth in pairs:
        by_l1[truth.l1].append(evaluate(predicted, truth))
    return {
        "overall": pool([r for v in by_l1.values() for r in v]),
        "per_l1": {l1: pool(rs) for l1, rs in by_l1.items()},
    }


def pool_per_phoneme(results: list[dict]) -> dict:
    """Агрегирует ``per_phoneme`` из нескольких :func:`evaluate` по фонемам."""
    acc: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "diag_correct": 0, "diag_total": 0})
    for r in results:
        for ph, v in r["per_phoneme"].items():
            for k in v:
                acc[ph][k] += v[k]
    out: dict[str, dict] = {}
    for ph, v in acc.items():
        prec = v["tp"] / (v["tp"] + v["fp"]) if v["tp"] + v["fp"] else 0.0
        rec = v["tp"] / (v["tp"] + v["fn"]) if v["tp"] + v["fn"] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        diag = v["diag_correct"] / v["diag_total"] if v["diag_total"] else 0.0
        out[ph] = {
            "tp": v["tp"], "fp": v["fp"], "fn": v["fn"],
            "precision": prec, "recall": rec, "f1": f1, "diagnosis_accuracy": diag,
        }
    return out
