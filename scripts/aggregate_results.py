"""Сводная таблица результатов экспериментов (Markdown).

Читает JSON-результаты из каталога (выходы ``eval_gop.py``/``eval_ctc.py`` и
``run_cv.py``/``run_cv_ctc.py``) и печатает (или пишет) Markdown-таблицы.

Пример::

    uv run python scripts/aggregate_results.py --results-dir results --out results/summary.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", default="", help="куда записать Markdown (пусто — только stdout)")
    args = p.parse_args()

    root = Path(args.results_dir)
    files = sorted(root.rglob("*.json")) if root.is_dir() else []
    cv_rows: list[str] = []
    eval_rows: list[str] = []

    for path in files:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        rel = path.relative_to(root).as_posix()

        if "folds" in data and "f1_mean" in data:
            folds = data.get("folds", [])
            prec = _mean([r.get("precision", 0.0) for r in folds])
            rec = _mean([r.get("recall", 0.0) for r in folds])
            diag = _mean([r.get("diagnosis_accuracy", 0.0) for r in folds])
            ins = _mean([r.get("insertion_f1", 0.0) for r in folds])
            cv_rows.append(
                f"| {rel} | {_fmt(data['f1_mean'])} ± {_fmt(data['f1_std'])} | "
                f"{_fmt(prec)} | {_fmt(rec)} | {_fmt(diag)} | {_fmt(ins)} | {len(folds)} |"
            )
        elif "overall" in data:
            o = data["overall"]
            eval_rows.append(
                f"| {rel} | {data.get('n_utterances', '-')} | {_fmt(o.get('f1', 0.0))} | "
                f"{_fmt(o.get('precision', 0.0))} | {_fmt(o.get('recall', 0.0))} | "
                f"{_fmt(o.get('diagnosis_accuracy', 0.0))} | {_fmt(o.get('insertion_f1', 0.0))} |"
            )

    lines: list[str] = ["# Результаты экспериментов", ""]
    if cv_rows:
        lines += [
            "## Кросс-валидация по L1",
            "",
            "| Результат | F1 (mean±std) | Precision | Recall | Диагноз | Insertion F1 | Фолдов |",
            "|---|---|---|---|---|---|---|",
            *cv_rows,
            "",
        ]
    if eval_rows:
        lines += [
            "## Оценка на одной разметке",
            "",
            "| Результат | N | F1 | Precision | Recall | Диагноз | Insertion F1 |",
            "|---|---|---|---|---|---|---|",
            *eval_rows,
            "",
        ]
    if not cv_rows and not eval_rows:
        lines += ["Результаты не найдены."]

    text = "\n".join(lines) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"сводка записана в {out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
