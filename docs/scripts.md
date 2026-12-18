# Скрипты (CLI)

Все скрипты запускаются из корня репозитория через `uv run python scripts/<имя>.py`.
Общий для них механизм: `sys.path` подключает `src/`, поэтому `import capt_net`
работает без установки пакета.

## Обзор

| Скрипт | Назначение |
|---|---|
| `check_env.py` | проверка torch/CUDA/numpy/librosa |
| `selfcheck.py` | самопроверка чистой логики (57 проверок, без GPU) |
| `smoke_torch.py` | smoke-тест torch-части на CPU (формы моделей, CTCLoss, инференс) |
| `make_demo_checkpoint.py` | демо-чекпоинт способа 1 (случайные веса) для проверки UI |
| `build_cache.py` | кеширование log-mel из манифеста |
| `prepare_folds.py` | разбиение truth-манифеста на фолды по L1 |
| `prepare_librispeech.py` | манифест из LibriSpeech |
| `prepare_cmu_arctic.py` | манифест из CMU ARCTIC |
| `prepare_l2arctic.py` | манифест и разметка из L2-ARCTIC |
| `train_gop.py` | обучение способа 1 (flat start + MLP) |
| `eval_gop.py` | оценка способа 1 на разметке ошибок |
| `run_cv.py` | кросс-валидация способа 1 по L1 |
| `train_ctc.py` | обучение способа 2 (BiLSTM + CTC) |
| `eval_ctc.py` | оценка способа 2 на разметке ошибок |
| `run_cv_ctc.py` | кросс-валидация способа 2 по L1 |
| `run_experiments.py` | запуск набора оценок по JSON-конфигу |
| `aggregate_results.py` | сводная Markdown-таблица по results/*.json |

## check_env.py

```bash
uv run python scripts/check_env.py
```

Выводит версию torch, доступность CUDA, версии numpy/librosa.

## selfcheck.py

```bash
uv run python scripts/selfcheck.py
```

Без аргументов. `Итог: 57 ok, 0 fail` — всё хорошо.

## smoke_torch.py

```bash
uv run python scripts/smoke_torch.py
```

Smoke-тест torch-части на CPU без GPU и данных: формы `FrameClassifier`
(2D/3D) и `PhonemeCTC`, конечность `CTCLoss`, полный инференс способа 1
(`answer_from_logmel`), жадное декодирование CTC. Ожидается `SMOKE OK`.
Если torch не установлен, скрипт завершается с кодом 0 и подсказкой.

## make_demo_checkpoint.py

```bash
uv run python scripts/make_demo_checkpoint.py --out checkpoints/gop/demo.pt
```

Создаёт чекпоинт способа 1 со случайными весами — чтобы запустить веб-тренажёр
до обучения на реальных данных. Предсказания такого чекпоинта бессмысленны.
Аргументы: `--out`, `--hidden`, `--context`.

## build_cache.py

```bash
uv run python scripts/build_cache.py --manifest experiments/manifests/train20h.csv --out data/cache/logmel80_v1 --name train20h
```

| Аргумент | Описание |
|---|---|
| `--manifest` | CSV-манифест (`utt_id,wav_path,text,...`) |
| `--out` | корень кеша |
| `--name` | подпапка набора (`train20h`, `dev_clean`, `l2arctic`) |
| `--limit` | обработать только первые N высказываний (0 — все) |
| `--config` | JSON с переопределением параметров признаков |

## prepare_folds.py

```bash
uv run python scripts/prepare_folds.py --truth l2arctic.csv --out folds/
```

`--truth` — полный truth-манифест; `--out` — каталог для `fold{i}_train/test.csv`.

## train_gop.py

```bash
uv run python scripts/train_gop.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256,256 --context 2 --realign 2 --epochs 3 --out checkpoints/gop
```

| Аргумент | Описание |
|---|---|
| `--cache` / `--train` / `--val` | кеш и имена наборов |
| `--cmudict` | путь к `cmudict.dict` |
| `--hidden` | размеры скрытых слоёв через запятую |
| `--context` | кадры контекста слева/справа |
| `--dropout` | dropout |
| `--realign` | сколько раз реальнировать Витерби (после iter0) |
| `--epochs` / `--batch-size` / `--lr` / `--seed` | обучение |
| `--device` | `cuda`/`cpu` (пусто — авто) |
| `--out` | каталог чекпойнтов (`iter{i}.pt`, `best.pt`) |

`val_loss`/`val_acc` считаются по Витерби-разметке, построенной текущей моделью
до обучения итерации (метрика согласованности); `best.pt` — лучший по `val_acc`
(или по train accuracy, если `--val` не задан).

## eval_gop.py

```bash
uv run python scripts/eval_gop.py --checkpoint checkpoints/gop/best.pt --cache data/cache/logmel80_v1 --name l2arctic --truth fold0_test.csv --variant lpr --select-threshold --threshold-truth fold0_train.csv --out results.json
```

| Аргумент | Описание |
|---|---|
| `--checkpoint` / `--cache` / `--name` | модель и набор кеша |
| `--truth` | truth-манифест для оценки |
| `--variant` | `posterior` / `lpr` / `lpr_freq` |
| `--threshold` | фиксированный порог |
| `--select-threshold` | подобрать порог по F1 |
| `--threshold-truth` | отдельная разметка для подбора порога |
| `--device` / `--out` | устройство и JSON-результат |

## run_cv.py

```bash
uv run python scripts/run_cv.py --checkpoint checkpoints/gop/best.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --variant lpr --out results/gop_cv.json
```

Аргументы как у `eval_gop.py`, но `--folds` — каталог с `fold{i}_train/test.csv`.
Выводит `F1 (mean±std)` по фолдам.

## train_ctc.py

```bash
uv run python scripts/train_ctc.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256 --layers 2 --epochs 3 --out checkpoints/ctc
```

| Аргумент | Описание |
|---|---|
| `--hidden` | размерность BiLSTM (в одном направлении) |
| `--layers` | число слоёв BiLSTM |
| `--dropout` | dropout |
| `--epochs` / `--batch-size` / `--lr` / `--seed` | обучение |
| `--device` / `--out` | устройство и чекпойнты `epoch{i}.pt` |

## eval_ctc.py

```bash
uv run python scripts/eval_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --truth fold0_test.csv --out results.json
```

Аргументы: `--checkpoint`, `--cache`, `--name`, `--truth`, `--device`, `--out`.

## run_cv_ctc.py

```bash
uv run python scripts/run_cv_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --out results/ctc_cv.json
```

Кросс-валидация способа 2: декодирует test-фолды и считает F1 (mean±std) по
фолдам; порог не нужен.

## prepare_librispeech.py / prepare_cmu_arctic.py / prepare_l2arctic.py

```bash
uv run python scripts/prepare_librispeech.py --root data/raw --subset train-clean-100 --manifest-out experiments/manifests/train100.csv
uv run python scripts/prepare_cmu_arctic.py --root data/raw/CMU_ARCTIC --manifest-out experiments/manifests/cmu_arctic.csv
uv run python scripts/prepare_l2arctic.py --root data/raw/L2-ARCTIC --manifest-out experiments/manifests/l2arctic.csv --truth-out experiments/truth/l2arctic.csv
```

Собирают CSV-манифесты (и truth для L2-ARCTIC) из стандартных раскладок
корпусов. У `prepare_l2arctic.py` есть `--annotated-only`.

## run_experiments.py

```bash
uv run python scripts/run_experiments.py --config experiments/configs/experiments.example.json
```

Запускает список job'ов из JSON-конфига (`gop`/`ctc`, `truth` или `folds`).
Флаги: `--only name1,name2`, `--dry-run` (только показать команды).

## aggregate_results.py

```bash
uv run python scripts/aggregate_results.py --results-dir results --out results/summary.md
```

Собирает JSON-результаты в Markdown-таблицы: CV (F1 mean±std) и одиночные
оценки (precision/recall/диагноз/insertion F1).
