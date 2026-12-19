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
| `build_cache_parallel.py` | параллельная сборка кеша и сбалансированные подвыборки по числу кадров |
| `prepare_folds.py` | разбиение truth-манифеста на фолды по L1 |
| `prepare_librispeech.py` | манифест из LibriSpeech |
| `prepare_cmu_arctic.py` | манифест из CMU ARCTIC |
| `prepare_l2arctic.py` | манифест и разметка из L2-ARCTIC |
| `train_gop.py` | обучение способа 1 (flat start + MLP) |
| `train_gop_bilstm.py` | Э6: кадровый классификатор на BiLSTM (flat start + Витерби) |
| `eval_gop.py` | оценка способа 1 на разметке ошибок |
| `run_cv.py` | кросс-валидация способа 1 по L1 |
| `run_cv_gop_perphoneme.py` | Э5: общий и пер-фонемный пороги GOP на CV |
| `compute_phone_priors.py` | частоты фонем для варианта `lpr_freq` |
| `train_ctc.py` | обучение способа 2 (BiLSTM + CTC) |
| `eval_ctc.py` | оценка способа 2 на разметке ошибок |
| `run_cv_ctc.py` | кросс-валидация способа 2 по L1 |
| `analyze_errors.py` | Э3: матрицы «ожидали → прозвучало» и диагнозов |
| `run_experiments.py` | запуск набора оценок по JSON-конфигу |
| `aggregate_results.py` | сводная Markdown-таблица по results/*.json |
| `collect_learning_curves.py` | метрики обучения из логов → CSV/JSON |
| `plot_learning_curves.py` | графики обучения PNG/SVG для презентации |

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

Для больших наборов удобнее параллельный вариант (`multiprocessing.Pool`):

```bash
uv run python scripts/build_cache_parallel.py --manifest experiments/manifests/train100.csv --out data/cache/logmel80_v1 --name train100 --workers 24 --subsets "train10h=3600000,train20h=7200000,train50h=18000000"
```

Он собирает полный кеш train100 и сбалансированные по дикторам подвыборки
`train10h.csv` / `train20h.csv` / `train50h.csv` (цель — сумма `n_frames`;
100 кадров/с, т.е. 10 ч = 3 600 000 кадров). Подвыборки ссылаются на те же `.npy`
в папке `train100/`.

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
| `--feature-config` | JSON с переопределением `FeatureConfig` (Э7: `input_kind`, `use_delta`, …) |
| `--dropout` | dropout |
| `--realign` | сколько раз реальнировать Витерби (после iter0) |
| `--epochs` / `--batch-size` / `--lr` / `--seed` | обучение |
| `--device` | `cuda`/`cpu` (пусто — авто) |
| `--out` | каталог чекпойнтов (`iter{i}.pt`, `best.pt`) |

`val_loss`/`val_acc` считаются по Витерби-разметке, построенной текущей моделью
до обучения итерации (метрика согласованности); `best.pt` — лучший по `val_acc`
(или по train accuracy, если `--val` не задан).

## train_gop_bilstm.py

```bash
uv run python scripts/train_gop_bilstm.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden-dim 256 --layers 2 --realign 2 --epochs 3 --batch-size 8 --out checkpoints/gop20_bilstm_r2
```

Э6: тот же протокол flat start → Витерби → обучение, но модель —
`FrameBiLSTM` (BiLSTM + линейный кадровый выход). Фразы подаются
последовательности с padding; loss только по реальным кадрам. Чекпойнт
помечен `arch="bilstm"` и загружается существующими `load_checkpoint` /
`run_cv.py` без изменений. `--feature-config` работает так же, как у MLP.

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
| `--priors` | JSON с частотами фонем; обязателен для `lpr_freq` |

## run_cv.py

```bash
uv run python scripts/run_cv.py --checkpoint checkpoints/gop/best.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --variant lpr --out results/gop_cv.json
```

Аргументы как у `eval_gop.py`, но `--folds` — каталог с `fold{i}_train/test.csv`.
Выводит `F1 (mean±std)` по фолдам.
Для `--variant lpr_freq` нужно передать `--priors results/gop_priors_train20h.json`.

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
| `--init-from` | чекпойнт для продолжения обучения (resume) |
| `--start-epoch` | следующая эпоха (если не задано, берётся из имени файла `epochN.pt`) |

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

## compute_phone_priors.py

```bash
uv run python scripts/compute_phone_priors.py --cache data/cache/logmel80_v1 --name train20h --cmudict data/raw/cmudict.dict --out results/gop_priors_train20h.json
```

Считает частоты фонем по текстам набора через CMUdict (add-one сглаживание по
39 фонемам). Результат используется вариантом `lpr_freq` (Э4).

## run_cv_gop_perphoneme.py

```bash
uv run python scripts/run_cv_gop_perphoneme.py --checkpoint checkpoints/gop20_r2/best.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --variant lpr --out results/gop20_r2_cv_perphoneme.json
```

Э5: на train-части каждого фолда подбирается общий порог и отдельные пороги
для фонем (если в train достаточно примеров: `--min-total 20`, `--min-err 3`,
`--min-ok 5`); на test-части сравниваются оба варианта. В JSON сохраняются
`f1_mean`/`f1_std` для пер-фонемных порогов, `global_f1_mean`/`global_f1_std`,
пороги и счётчики ложных тревог по фонемам.

## analyze_errors.py

```bash
uv run python scripts/analyze_errors.py --method ctc --checkpoint checkpoints/ctc100_l2/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --truth experiments/truth/l2arctic.csv --device cuda --out results/ctc100_l2_error_analysis.json
```

Э3: сохраняет три вложенных словаря матриц — `expected_actual` (эталонные
ошибки), `expected_predicted` (что модель считает прозвучавшим) и
`diagnosis_confusion` (известное реальное → предсказанное). Для GOP нужен
`--variant` и `--threshold`.

## collect_learning_curves.py / plot_learning_curves.py

```bash
uv run python scripts/collect_learning_curves.py --logs results/learning_curves/raw_logs --out results/learning_curves
uv run python scripts/plot_learning_curves.py
```

Первый читает сырые логи `train_*.log`, пишет `learning_curves.csv/json` и
`learning_curves_summary.json`. Второй строит PNG/SVG-графики `val_PER` и loss
для CTC, `val_acc` и loss для GOP в `results/learning_curves/plots/`.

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

## make_presentation_demo.py

```bash
python scripts/make_presentation_demo.py
```

Собирает `docs/presentation_demo.pptx` (27 слайдов с заметками докладчика)
по текущим числам и `docs/presentation.md`, подставляя PNG-формулы из
`docs/assets/formulas/`. Требуются `python-pptx` и `Pillow`; сами материалы
защиты (`docs/presentation.md`, `docs/presentation_demo.pptx`) остаются
локальными и в git не входят.

## make_formula_images.py

```bash
.venv\Scripts\python.exe scripts/make_formula_images.py
```

Рендерит формулы для слайда «Что означают термины» в `docs/assets/formulas/`
через matplotlib mathtext со шрифтом STIX. Запускать после изменения формул;
PNG-файлы коммитятся вместе с генератором презентации.

## make_viterbi_image.py

```bash
.venv\Scripts\python.exe scripts\make_viterbi_image.py
```

Рисует решётку Витерби для слайда GOP: строки — ожидаемые фонемы B, AE, D,
столбцы — кадры, в клетках — log P, оранжевый путь — лучший. Результат:
`docs/assets/viterbi_trellis.png`.

## make_ctc_images.py

```bash
.venv\Scripts\python.exe scripts\make_ctc_images.py
```

Рисует две иллюстрации CTC: несколько путей к одному ответу BAD с формулой
CTC-loss (`docs/assets/ctc_loss_paths.png`) и таблицу вероятностей «класс ×
кадр» с argmax и collapse (`docs/assets/ctc_greedy_matrix.png`).
