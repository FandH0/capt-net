# Тренажёр английского произношения (capt-net)

Учебный проект: находит ошибки в произношении английских звуков и подсказывает,
что прозвучало вместо ожидаемого звука.

Реализованы **два способа** решения, оба обучаются с нуля и выдают ответ в
**общем формате**, поэтому сравниваются одним модулем оценки:

1. **Классификатор кадров + GOP** — кадры → вероятности фонем → выравнивание
   Витерби → GOP-оценка → порог.
2. **Распознаватель фонем на CTC** — BiLSTM с CTCLoss распознаёт цепочку
   фонем, её сравниваем с ожидаемой по расстоянию Левенштейна.

Общий формат ответа: для каждой ожидаемой фонемы — фонема, вердикт
(ошибка/норма), числовая оценка и диагноз; способ 2 дополнительно возвращает
список вставок (см. `src/capt_net/types.py`).

## Требования

- Git
- Python 3.13 (uv скачает его сам)
- Видеокарта NVIDIA — только для обучения; без неё всё работает на CPU, но медленнее.

## Установка через uv

```bash
git clone https://github.com/FandH0/capt-net.git
cd capt-net
uv sync
```

`uv sync` скачает Python 3.13, создаст `.venv` и поставит точные версии из
`uv.lock`.

Проверка окружения и **самопроверка ядра** (без GPU и данных):

```bash
uv run python scripts/check_env.py      # torch / CUDA / numpy / librosa
uv run python scripts/selfcheck.py      # 57 проверок чистой логики на numpy
```

## Структура репозитория

```
capt-net/
  pyproject.toml, uv.lock      # зависимости и точные версии
  src/capt_net/
    types.py         # общий формат ответа + разметка ошибок
    config.py        # FeatureConfig (параметры признаков)
    lexicon.py       # ARPABET (39 фонем + SIL) и CMUdict
    features.py      # log-mel/MFCC/Δ/CMVN (чистый numpy) + кеш float16
    datasets.py      # манифесты, загрузчики корпусов, фолды по L1, разметка
    align.py         # uniform (flat start) + Витерби
    gop.py           # GOP (3 варианта), диагноз, пороги
    recognize.py     # CTC: декодирование + Левенштейн -> ответ
    evaluate.py      # общий модуль оценки (F1/точность диагноза/вставки)
    inference.py     # загрузка чекпойнта + инференс способа 1
    inference_ctc.py # загрузка чекпойнта + инференс способа 2
    models/          # mlp.py, bilstm.py, ctc.py
  scripts/           # selfcheck, smoke_torch, build_cache, prepare_*, train_*, eval_*, run_cv*, run_experiments, aggregate_results
  app/app.py         # веб-тренажёр на Gradio
  experiments/       # манифесты, разметка, фолды, конфиги, журнал
  results/           # JSON-метрики экспериментов (в git)
  docs/              # документация
```

## Подготовка данных

Все пути настраиваются; ниже — примерная схема.

1. Скачайте корпуса на локальный SSD (вне git): LibriSpeech `train-clean-100` и
   `dev-clean`, CMU ARCTIC (`bdl`, `slt`, `clb`, `rms`), L2-ARCTIC, `cmudict.dict`.

2. Соберите манифесты (и разметку для L2-ARCTIC):

   ```bash
   uv run python scripts/prepare_librispeech.py --root data/raw --subset train-clean-100 --manifest-out experiments/manifests/train100.csv
   uv run python scripts/prepare_cmu_arctic.py --root data/raw/CMU_ARCTIC --manifest-out experiments/manifests/cmu_arctic.csv
   uv run python scripts/prepare_l2arctic.py --root data/raw/L2-ARCTIC --manifest-out experiments/manifests/l2arctic.csv --truth-out experiments/truth/l2arctic.csv
   ```

   Полный CMUdict лежит в `data/raw/cmudict.dict` (https://github.com/cmusphinx/cmudict).

3. Кешируйте log-mel (в `data/cache/logmel80_v1/`):

   ```bash
   uv run python scripts/build_cache.py --manifest experiments/manifests/train20h.csv --out data/cache/logmel80_v1 --name train20h
   ```

## Способ 1: GOP

```bash
# обучение: flat start (iter0 равномерно, iter1–2 реальнировка Витерби)
uv run python scripts/train_gop.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256,256 --context 2 --epochs 3 --out checkpoints/gop

# оценка на разметке ошибок (первый F1)
uv run python scripts/eval_gop.py --checkpoint checkpoints/gop/best.pt --cache data/cache/logmel80_v1 --name l2arctic --truth experiments/truth/l2arctic_fold0.csv --variant lpr --select-threshold --threshold-truth experiments/truth/folds/fold0_train.csv --out results/gop_fold0.json

# кросс-валидация по L1 (mean ± std по 6 фолдам)
uv run python scripts/run_cv.py --checkpoint checkpoints/gop/best.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --variant lpr --out results/gop_cv.json
```

## Способ 2: CTC

```bash
uv run python scripts/train_ctc.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256 --layers 2 --epochs 3 --out checkpoints/ctc

uv run python scripts/eval_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --truth experiments/truth/l2arctic_fold0.csv --out results/ctc_fold0.json

uv run python scripts/run_cv_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --out results/ctc_cv.json
```

## Разметка ошибок и фолды

Разметка ошибок — CSV `utt_id,phones,is_error,actual,insertions,l1,speaker`:
`phones` — ожидаемые фонемы через пробел, `is_error` — `0/1` через пробел,
`actual` — что прозвучало (`.` — неизвестно), `insertions` — лишние звуки
через пробел (`.` — неизвестно). Разбиение на фолды по L1:

```bash
uv run python scripts/prepare_folds.py --truth experiments/truth/l2arctic.csv --out experiments/truth/folds
```

Адаптер из аннотаций L2-ARCTIC — `capt_net.datasets.parse_l2arctic_annotation`
(TextGrid, тир `phones`: `CPL,PPL,s`, `CPL,sil,d`, `sil,PPL,a`; см. `docs/data.md`).

## Результаты обучения (18–19.12.2026)

Обучение и оценка выполнены на RTX 3090 (24 ГБ) на полном LibriSpeech
`train-clean-100` и размеченной L2-ARCTIC (CV по 6 группам L1):

- **GOP 20 ч** (`realign=2`): F1 **0.2560 ± 0.0664**, precision 0.1527,
  recall 0.8514, точность диагноза 0.0612.
- **CTC 20 ч** (BiLSTM 256×2): F1 **0.3426 ± 0.0918**; **CTC 100 ч**:
  F1 **0.3631 ± 0.0938**, precision 0.2531, recall 0.6782, диагноз 0.4385,
  dev PER 0.2246.
- **Э9 (CTC, 8 эпох; resume с epoch3)**: 2-слойные F1 на 10/20/50/100 ч —
  **0.3373 / 0.3449 / 0.3525 / 0.3586**, dev PER — **0.3291 / 0.2819 /
  0.2301 (e7) / 0.1964**. 3-слойные: 20 ч — F1 0.3500 (PER 0.2555),
  100 ч — F1 0.3558 (PER 0.1824). Доп. эпохи снизили dev PER везде, но F1
  вырос только на 10/20 ч и 3-слойной 20 ч; на 50/100 ч — плато/снижение.
  Лучший F1 остаётся у 2-слойной CTC100 на 3 эпохах — 0.3631 ± 0.0938.
- **Э6**: MLP (dev acc 0.8962, F1 0.2560) против кадрового BiLSTM
  (dev acc 0.7417, F1 **0.2880 ± 0.0693**); CNN исключён по решению команды.
- **Э7**: context 0/1, MFCC без Δ/ΔΔ, log-mel — F1 0.2552–0.2569 против
  0.2560 у базовой; значимых отличий нет.
- **Э5**: пер-фонемные пороги GOP — F1 0.2791 ± 0.0747 против 0.2560 ± 0.0664
  у общего.

Полные таблицы — [`results/summary.md`](results/summary.md) и
[`experiments/journal.md`](experiments/journal.md); кривые обучения и графики —
в [`results/learning_curves/`](results/learning_curves/). Чекпоинты лежат
в `checkpoints/` (вне git): `gop20_r2/best.pt`, `ctc100_l2/epoch3.pt` и др.

## Эксперименты

Манифесты, разметка, фолды, конфиги и журнал — в `experiments/`
(см. `experiments/README.md` и `docs/experiments.md`). Запуск набора оценок и
сводная таблица:

```bash
uv run python scripts/run_experiments.py --config experiments/configs/experiments.example.json
uv run python scripts/aggregate_results.py --results-dir results --out results/summary.md
```

## Веб-тренажёр

Для демо используется CTC100 (3 слоя, 8 эпох); тип модели определяется
автоматически:

```bash
uv run python app/app.py --checkpoint checkpoints/ctc100_l3_e8/epoch8.pt --cmudict data/raw/cmudict.dict
```

Лучший по F1 вариант CTC100 (2 слоя, 3 эпохи):

```bash
uv run python app/app.py --checkpoint checkpoints/ctc100_l2/epoch3.pt --cmudict data/raw/cmudict.dict
```

GOP-вариант (FrameBiLSTM):

```bash
uv run python app/app.py --checkpoint checkpoints/gop20_bilstm_r2/best.pt --cmudict data/raw/cmudict.dict --variant lpr --threshold -3.4297
```

Если модели ещё нет, сервер можно проверить на демо-чекпоинте (случайные веса):

```bash
uv run python scripts/make_demo_checkpoint.py --out checkpoints/gop/demo.pt
uv run python app/app.py --checkpoint checkpoints/gop/demo.pt --cmudict data/raw/cmudict.dict
```

Ученик выбирает фразу (или вводит свою), видит эталонную цепочку фонем,
записывает её с микрофона или загружает аудиофайл. Результат: зелёные
фонемы — верно, красные — ошибка с подсказкой «вместо /X/ прозвучало /Y/»;
ниже — подробная таблица по фонемам с оценками и диагнозом, история попыток в сессии,
сравнение с предыдущей попыткой той же фразы и кнопка очистки истории.

## Частые проблемы

| Проблема | Решение |
|---|---|
| `uv` не найден | перезапустите терминал; иначе `uv tool update-shell` |
| CUDA есть, но `check_env.py` пишет `False` | `nvidia-smi`: версия CUDA драйвера должна покрывать CUDA из `pyproject.toml` |
| PyCharm не видит пакеты | выберите интерпретатор `.venv` в корне проекта |
| расхождения результатов у участников | один `uv.lock`, один скрипт кеша, фиксированное случайное зерно |
| PowerShell ругается на `--variant`/`--checkpoint` | команды вставляйте одной строкой: перенос `\` (bash) в PowerShell не работает |

## Документация

Полная документация — в [`docs/`](docs/README.md): архитектура и общий формат
ответа, данные и признаки, оба способа, оценка и кросс-валидация, эксперименты
Э1–Э9, веб-тренажёр, CLI-справочник скриптов, API пакета `capt_net` и
дорожная карта ([что осталось сделать](docs/roadmap.md)).
