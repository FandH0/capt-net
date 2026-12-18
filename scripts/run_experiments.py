"""Запуск экспериментов по JSON-конфигу (оценка способов 1 и 2).

Пример::

    uv run python scripts/run_experiments.py --config experiments/configs/experiments.example.json

Каждый job описывает одну оценку: ``method`` (``gop``/``ctc``), чекпоинт,
кеш, набор, и либо ``truth`` (одна разметка), либо ``folds`` (кросс-валидация
по L1). Поддерживаются ``--dry-run`` и ``--only name1,name2``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"


def _add_opt(cmd: list[str], flag: str, value) -> None:
    if value is not None and value != "":
        cmd += [flag, str(value)]


def build_command(job: dict) -> list[str]:
    """Строит команду скрипта оценки по описанию job."""
    method = str(job["method"]).lower()
    if method not in {"gop", "ctc"}:
        raise ValueError(f"{job.get('name')}: неизвестный method={method!r}")
    if "truth" not in job and "folds" not in job:
        raise ValueError(f"{job.get('name')}: нужен truth или folds")

    if method == "gop":
        if "folds" in job:
            cmd = [sys.executable, str(SCRIPTS / "run_cv.py")]
            _add_opt(cmd, "--folds", job["folds"])
            _add_opt(cmd, "--variant", job.get("variant", "lpr"))
        else:
            cmd = [sys.executable, str(SCRIPTS / "eval_gop.py")]
            _add_opt(cmd, "--truth", job["truth"])
            _add_opt(cmd, "--variant", job.get("variant", "lpr"))
            if job.get("threshold") is not None:
                _add_opt(cmd, "--threshold", job["threshold"])
            if job.get("select_threshold"):
                cmd.append("--select-threshold")
            _add_opt(cmd, "--threshold-truth", job.get("threshold_truth"))
    else:
        if "folds" in job:
            cmd = [sys.executable, str(SCRIPTS / "run_cv_ctc.py")]
            _add_opt(cmd, "--folds", job["folds"])
        else:
            cmd = [sys.executable, str(SCRIPTS / "eval_ctc.py")]
            _add_opt(cmd, "--truth", job["truth"])

    _add_opt(cmd, "--checkpoint", job["checkpoint"])
    _add_opt(cmd, "--cache", job["cache"])
    _add_opt(cmd, "--name", job["dataset"])
    _add_opt(cmd, "--device", job.get("device"))
    _add_opt(cmd, "--out", job["out"])
    return cmd


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--only", default="", help="имена job'ов через запятую")
    p.add_argument("--dry-run", action="store_true", help="только показать команды")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    jobs = config.get("jobs", [])
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    failures = 0
    for job in jobs:
        name = job.get("name", "<без имени>")
        if only and name not in only:
            continue
        try:
            cmd = build_command(job)
        except (KeyError, ValueError) as exc:
            print(f"[{name}] ошибка конфига: {exc}")
            failures += 1
            continue
        print(f"\n[{name}] {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(cmd, cwd=str(REPO))
        if result.returncode != 0:
            print(f"[{name}] FAILED, exit={result.returncode}")
            failures += 1

    if failures:
        print(f"\nзавершено с ошибками: {failures}")
        return 1
    print("\nвсе задачи выполнены")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
