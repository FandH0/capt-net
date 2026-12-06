"""Общий модуль оценки (evaluate.py).

Принимает ответы в общем формате (:class:`~capt_web.types.Answer`) и эталонную
разметку (:class:`~capt_web.types.GroundTruth`), считает precision, recall, F1
и точность диагноза: в целом, по фонемам и по родному языку (L1).

Один и тот же модуль используется для обоих способов — это условие честной
оценки из плана.
"""
from __future__ import annotations

from collections import defaultdict

from .types import Answer, GroundTruth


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

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    diag_acc = diag_correct / diag_total if diag_total else 0.0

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
        "per_phoneme": dict(per_phone),
    }


def pool(results: list[dict]) -> dict:
    """Объединяет метрики нескольких фраз (микро-усреднение)."""
    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)
    diag_correct = sum(r.get("diag_correct", 0) for r in results)
    diag_total = sum(r.get("diag_total", 0) for r in results)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    diag_acc = diag_correct / diag_total if diag_total else 0.0
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": precision, "recall": recall, "f1": f1,
        "diagnosis_accuracy": diag_acc,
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
