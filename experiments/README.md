# Эксперименты

Здесь лежат манифесты, разметка, фолды, конфиги и журнал. Метрики (JSON)
складываем в `results/` в корне репозитория (они попадают в git).

```
experiments/
  manifests/          # CSV-манифесты высказываний
  truth/              # разметка ошибок (CSV)
    folds/            # fold{i}_train.csv, fold{i}_test.csv
  splits/             # списки utt_id подвыборок train10h/20h/50h
  configs/            # JSON-конфиги для run_experiments.py
  journal.md          # журнал экспериментов
```

## Подготовка данных

```bash
uv run python scripts/prepare_librispeech.py --root data/raw --subset train-clean-100 --manifest-out experiments/manifests/train100.csv
uv run python scripts/prepare_librispeech.py --root data/raw --subset dev-clean --manifest-out experiments/manifests/dev_clean.csv
uv run python scripts/prepare_cmu_arctic.py --root data/raw/CMU_ARCTIC --manifest-out experiments/manifests/cmu_arctic.csv
uv run python scripts/prepare_l2arctic.py --root data/raw/L2-ARCTIC --manifest-out experiments/manifests/l2arctic.csv --truth-out experiments/truth/l2arctic.csv
uv run python scripts/prepare_folds.py --truth experiments/truth/l2arctic.csv --out experiments/truth/folds
```

Кеш признаков:

```bash
uv run python scripts/build_cache.py --manifest experiments/manifests/train100.csv --out data/cache/logmel80_v1 --name train20h
uv run python scripts/build_cache.py --manifest experiments/manifests/dev_clean.csv --out data/cache/logmel80_v1 --name dev_clean
uv run python scripts/build_cache.py --manifest experiments/manifests/l2arctic.csv --out data/cache/logmel80_v1 --name l2arctic
```

Для 100 ч и подвыборок использовалась параллельная версия:

```bash
uv run python scripts/build_cache_parallel.py --manifest experiments/manifests/train100.csv --out data/cache/logmel80_v1 --name train100 --workers 24 --subsets "train10h=3600000,train20h=7200000,train50h=18000000"
```

`train10h.csv`, `train20h.csv`, `train50h.csv` — сбалансированные по дикторам
подвыборки этого кеша; их `utt_id` сохранены в `experiments/splits/`.

Обучение (пример):

```bash
uv run python scripts/train_gop.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256,256 --context 2 --realign 2 --epochs 3 --out checkpoints/gop
uv run python scripts/train_ctc.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256 --layers 2 --epochs 3 --out checkpoints/ctc
```

## Запуск экспериментов

Оценка по одному конфигу (список job'ов):

```bash
uv run python scripts/run_experiments.py --config experiments/configs/experiments.example.json
uv run python scripts/run_experiments.py --config experiments/configs/experiments.example.json --only gop_cv_lpr
```

Без запуска, только показать команды: `--dry-run`.

Сводная таблица по `results/*.json`:

```bash
uv run python scripts/aggregate_results.py --results-dir results --out results/summary.md
```

## Что меняется в экспериментах

| № | Суть | Инструмент |
|---|---|---|
| Э1 | Способ 1 vs способ 2 (precision/recall/F1, диагноз) | `run_cv.py` + `run_cv_ctc.py` (job'ы в конфиге) |
| Э2 | Разброс по 6 фолдам L1 | поля `folds`, `f1_mean`, `f1_std` в JSON CV |
| Э3 | Слабые фонемы и L1 | `per_phoneme` и `per_l1` в JSON оценки |
| Э4 | Варианты GOP | `run_cv.py --variant posterior|lpr|lpr_freq`; для `lpr_freq` — `--priors results/gop_priors_train20h.json` |
| Э5 | Общий порог vs порог по фонемам | `run_cv_gop_perphoneme.py` (подбор порогов на train-части фолда) |
| Э6–Э9 | Архитектура, признаки, flat start, объём данных для CTC | параметры `train_gop.py` / `train_ctc.py`, затем оценка |
| Э10 | Речь неносителей в обучении (отложен) | — |

Подробно про метрики и протокол — в `docs/experiments.md` и `docs/evaluation.md`.

Кривые обучения (CSV/JSON/графики) — в `results/learning_curves/`; скрипты
`collect_learning_curves.py` и `plot_learning_curves.py`.
