# Данные

## L1 и L2: что означают эти обозначения

В документации и экспериментах **L1** (first language) — родной язык
говорящего, **L2** (second language) — второй/изучаемый язык. Это
лингвистические термины, а не уровни модели и не L1/L2-регуляризация.

L2-ARCTIC — корпус английской речи носителей других языков. В размеченной
части проекта — 24 диктора из шести L1-групп: arabic, hindi, korean,
mandarin, spanish, vietnamese. Поле `l1` в манифестах и truth-разметке хранит
родной язык диктора. В `leave-one-L1-group-out` в test попадают все дикторы
одной L1-группы (4 диктора), остальные 20 дикторов — train-часть для подбора
порога GOP. Для CTC L2-ARCTIC используется только для оценки: обучение идёт
на LibriSpeech.

## Корпуса и их роли

| Корпус | Что берём | Роль |
|---|---|---|
| LibriSpeech `train-clean-100` | 10–20 ч для старта, до 50–100 ч для итоговой CTC | обучение классификатора кадров и CTC |
| LibriSpeech `dev-clean` | целиком (~5 ч) | валидация: выбор эпох, PER для CTC |
| CMU ARCTIC (bdl, slt, clb, rms) | 3–4 диктора | дополнительное обучение |
| L2-ARCTIC, размеченная часть | 24 диктора × 150 фраз | подбор порогов и итоговая оценка |
| CMUdict | целиком | ожидаемые фонемы |
| Buckeye (опционально) | — | проверка точности границ выравнивания |

**Доступ к L2-ARCTIC** нужно запросить у авторов корпуса (по плану — заявка в
первый же день). Сырые данные и кеш лежат на локальном SSD, **вне git** (папка
`data/` в `.gitignore`). Между компьютерами передаётся только код и итоговые
веса.

## Манифест высказываний

Основной интерфейс — CSV со столбцами:

```
utt_id,wav_path,text,speaker,l1,phones
```

- `utt_id` — уникальный идентификатор (он же имя файла кеша).
- `wav_path` — путь к аудио.
- `text` — орфографический текст.
- `speaker`, `l1` — диктор и его родной язык (для фолдов).
- `phones` — фонемная цепочка (необязательно; может заполняться автоматически).

Чтение/запись: `capt_net.datasets.read_manifest` / `write_manifest`.
Заполнение `phones` по CMUdict: `capt_net.datasets.annotate_phones`.

Генератор для LibriSpeech (стандартная раскладка `LibriSpeech/<subset>/<spk>/<ch>/<utt>.flac`
и `<spk>-<ch>.trans.txt`):

```python
from capt_net.datasets import iter_librispeech, write_manifest
write_manifest("experiments/manifests/train100.csv",
               iter_librispeech("data/raw", "train-clean-100"))
```

## Кеш признаков

Создаётся скриптом `scripts/build_cache.py`:

```bash
uv run python scripts/build_cache.py --manifest experiments/manifests/train20h.csv --out data/cache/logmel80_v1 --name train20h
```

Структура кеша:

```
data/cache/logmel80_v1/
  config.json          # точные параметры признаков (FeatureConfig)
  train20h/            # по одному .npy (float16) на высказывание
  train20h.csv         # utt_id, npy, n_frames, text, speaker, l1
  dev_clean/ ...
  l2arctic/ ...
```

Кешируется **только log-mel 80 во float16** (20 ч ≈ 1,2 ГБ). MFCC, Δ, ΔΔ и CMVN
считаются на лету. Каждая настройка признаков живёт в своей папке с
`config.json`, чтобы эксперименты не затирали друг друга.

## Разметка ошибок (truth-манифест)

CSV со столбцами:

```
utt_id,phones,is_error,actual,insertions,l1,speaker
```

- `phones` — ожидаемые фонемы через пробел.
- `is_error` — `0/1` через пробел (была ли ошибка на позиции).
- `actual` — что прозвучало через пробел (`.` — неизвестно/ошибки нет).
- `insertions` — лишние звуки через пробел (`.` — неизвестно; столбец
  необязателен при чтении старых файлов).

Чтение/запись: `read_truth_manifest` / `write_truth_manifest`.
Адаптер из аннотаций L2-ARCTIC: `parse_l2arctic_annotation(path)` читает
TextGrid (тир `phones`) из `annotation/` корпуса. Метки: обычная фонема —
верно; `CPL,PPL,s` — замена (`CPL` ожидалась, `PPL` прозвучала; `err` —
звук не опознан, `*` — отклонение); `CPL,sil,d` — пропуск; `sil,PPL,a` —
вставка. Возвращает `L2ArcticAnnotation(phonemes, is_error, actual,
insertions)`. Ядро без TextGrid — `parse_l2arctic_labels(labels)`.

## Загрузчики корпусов

| Корпус | Функции | Скрипт подготовки |
|---|---|---|
| LibriSpeech | `iter_librispeech(root, subset)` | `scripts/prepare_librispeech.py` |
| CMU ARCTIC | `iter_cmu_arctic(root)` | `scripts/prepare_cmu_arctic.py` |
| L2-ARCTIC | `iter_l2arctic(root, annotated_only=...)`, `read_l2arctic_truth(root)` | `scripts/prepare_l2arctic.py` |

`L2ARCTIC_L1` — карта 24 кодов дикторов на 6 групп родных языков (arabic,
mandarin, hindi, korean, spanish, vietnamese). `utt_id` в L2-ARCTIC —
`<speaker>_<utt>`, в CMU ARCTIC — `<speaker>-<utt>` (по умолчанию), чтобы не
было коллизий между дикторами.

## Фолды по L1

L2-ARCTIC содержит 6 групп родных языков по 4 диктора. Кросс-валидация —
leave-one-L1-group-out: в каждом фолде 5 групп (20 дикторов) идут на подбор
порогов/обучение, шестая (4 диктора) — на тест.

Разбиение полного truth-манифеста на фолды:

```bash
uv run python scripts/prepare_folds.py --truth experiments/truth/l2arctic.csv --out experiments/truth/folds
```

Создаст `fold{i}_train.csv` и `fold{i}_test.csv`. Функции: `l1_folds`,
`split_truth_folds` в `capt_net.datasets`.
