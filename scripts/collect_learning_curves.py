"""Сбор метрик обучения из логов в CSV/JSON для графиков и презентации.

Запуск:
    python scripts/collect_learning_curves.py --logs results/learning_curves/raw_logs --out results/learning_curves
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

GOP_RE = re.compile(
    r"^\s*iter(\d+)\s+epoch(\d+):\s+loss=([0-9.]+)\s+acc=([0-9.]+)\s+"
    r"val_loss=([0-9.]+)\s+val_acc=([0-9.]+)"
)
CTC_RE = re.compile(r"^\s*epoch(\d+):\s+loss=([0-9.]+)\s+val_PER=([0-9.]+)")
ELAPSED_RE = re.compile(r"^ELAPSED\s+([0-9.]+)", re.M)
START_RE = re.compile(r"^START\s+(.+?)\s*$", re.M)
DONE_RE = re.compile(r"^DONE\s+(.+?)\s*$", re.M)
PARAMS_RE = re.compile(r"params=(\d+)")

COLUMNS = [
    "run", "method", "data_hours", "layers", "realign", "params",
    "iteration", "epoch", "loss", "train_acc", "val_loss", "val_acc",
    "val_per", "run_elapsed_s", "start_utc", "done_utc", "log_file",
]


def run_meta(stem: str) -> dict | None:
    """Метаданные по имени лог-файла train_*.log."""
    if not stem.startswith("train_"):
        return None
    name = stem[len("train_"):]
    # нормализуем имя после перезапуска batch=8
    if name == "ctc20_l2_b8":
        name = "ctc20_l2"
    # resume-логи вида ctc100_l2_e8 объединяем с базовым прогоном
    name = re.sub(r"_e\d+$", "", name)
    if name.startswith("gop"):
        m = re.match(r"gop(\d+)h?_(?:(bilstm|mlp)_)?r(\d+)$", name)
        if not m:
            return None
        return {
            "run": name, "method": "gop", "data_hours": int(m.group(1)),
            "layers": "", "realign": int(m.group(3)), "batch_size": 1024,
        }
    m = re.match(r"ctc(\d+)h?_l(\d+)$", name)
    if m:
        return {
            "run": name, "method": "ctc", "data_hours": int(m.group(1)),
            "layers": int(m.group(2)), "realign": "", "batch_size": 8,
        }
    return None


def parse_log(path: Path) -> list[dict]:
    meta = run_meta(path.stem)
    if meta is None:
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    rows: list[dict] = []
    params = ""
    m_params = PARAMS_RE.search(text)
    if m_params:
        params = m_params.group(1)
    elapsed = ""
    start_utc = ""
    done_utc = ""
    m = START_RE.search(text)
    if m:
        start_utc = m.group(1).strip()
    m = DONE_RE.search(text)
    if m:
        done_utc = m.group(1).strip()
    for line in text.splitlines():
        m = GOP_RE.match(line)
        if m:
            it, ep, loss, acc, vloss, vacc = m.groups()
            rows.append({
                **meta, "params": params, "iteration": int(it), "epoch": int(ep),
                "loss": float(loss), "train_acc": float(acc),
                "val_loss": float(vloss), "val_acc": float(vacc),
                "val_per": "", "run_elapsed_s": "", "start_utc": start_utc,
                "done_utc": done_utc, "log_file": path.name,
            })
            continue
        m = CTC_RE.match(line)
        if m:
            ep, loss, per = m.groups()
            rows.append({
                **meta, "params": params, "iteration": "", "epoch": int(ep),
                "loss": float(loss), "train_acc": "", "val_loss": "",
                "val_acc": "", "val_per": float(per),
                "run_elapsed_s": "", "start_utc": start_utc,
                "done_utc": done_utc, "log_file": path.name,
            })
    # elapsed ищем в любой строке (time пишет в конец, но на всякий случай)
    m = ELAPSED_RE.search(text)
    if m:
        elapsed = float(m.group(1))
    for r in rows:
        r["run_elapsed_s"] = elapsed
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="results/learning_curves/raw_logs")
    ap.add_argument("--out", default="results/learning_curves")
    args = ap.parse_args()

    log_dir = Path(args.logs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for path in sorted(log_dir.glob("train_*.log")):
        all_rows.extend(parse_log(path))

    csv_path = out_dir / "learning_curves.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})

    json_path = out_dir / "learning_curves.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    # сводка лучших точек по каждому прогону
    runs: dict[str, list[dict]] = {}
    for r in all_rows:
        runs.setdefault(r["run"], []).append(r)
    summary = []
    for run, rows in sorted(runs.items()):
        last = rows[-1]
        if last["method"] == "gop":
            best = max(rows, key=lambda x: float(x["val_acc"]))
            summary.append({
                "run": run, "method": "gop", "params": last["params"],
                "epochs_logged": len(rows), "best_val_acc": best["val_acc"],
                "best_iteration": best["iteration"], "best_epoch": best["epoch"],
                "last_loss": last["loss"], "last_val_acc": last["val_acc"],
                "run_elapsed_s": last["run_elapsed_s"],
            })
        else:
            best = min(rows, key=lambda x: float(x["val_per"]))
            summary.append({
                "run": run, "method": "ctc", "params": last["params"],
                "epochs_logged": len(rows), "best_val_per": best["val_per"],
                "best_epoch": best["epoch"], "last_loss": last["loss"],
                "run_elapsed_s": last["run_elapsed_s"],
            })
    (out_dir / "learning_curves_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"rows: {len(all_rows)}, runs: {len(runs)} -> {csv_path}")
    for s in summary:
        print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
