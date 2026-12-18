# results

Сюда складываются JSON-результаты экспериментов (выходы `eval_gop.py`,
`eval_ctc.py`, `run_cv.py`, `run_cv_ctc.py`). По плану метрики в JSON/CSV
хранятся в git (в отличие от `data/` и `checkpoints/`).

Сводная таблица:

```bash
uv run python scripts/aggregate_results.py --results-dir results --out results/summary.md
```
