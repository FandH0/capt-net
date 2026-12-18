# Архитектура

## Общий формат ответа

Центральная идея проекта: **оба способа возвращают ответ в одном формате**,
поэтому их можно честно сравнить одним модулем оценки. Формат описан в
`src/capt_net/types.py`.

```python
@dataclass
class PhonemeVerdict:
    phoneme: str            # ожидаемая фонема ARPABET, напр. "IY"
    is_error: bool          # True — произнесено с ошибкой
    score: float            # числовая оценка (чем меньше, тем хуже)
    diagnosis: str          # пояснение, напр. "вместо /IY/ прозвучало /IH/"
    predicted_phone: str    # что прозвучало вместо (None, если нет)

@dataclass
class Answer:
    verdicts: list[PhonemeVerdict]   # по одному на ожидаемую фонему
    insertions: list[str]            # лишние звуки (только способ 2)

@dataclass
class GroundTruth:                    # эталонная разметка ошибок
    phonemes: list[str]
    is_error: list[bool]
    actual: list[str | None]          # что прозвучало (None — неизвестно)
    l1: str                           # родной язык диктора
    speaker: str
    utt_id: str
```

Ключевые свойства:

- `score` сравнивается с порогом **только в способе 1**; способ 2 выставляет
  вердикт напрямую из сравнения цепочек (норма/замена/пропуск).
- Модуль оценки `evaluate.py` использует только `is_error` и `predicted_phone`,
  поэтому работает с обоими способами одинаково.
- `insertions` заполняет только способ 2 (CTC), потому что GOP плохо видит
  вставки.

## Два способа

| | Способ 1: GOP | Способ 2: CTC |
|---|---|---|
| Модель | MLP-классификатор кадров | BiLSTM + линейный слой |
| Обучение | кросс-энтропия по меткам кадров | CTCLoss по цепочке фонем |
| Выравнивание | Витерби (принудительное) | неявное, через CTC |
| Вердикт | GOP-оценка + порог | Левенштейн между цепочками |
| Вставки | не видит | видит |
| Строгость | настраивается порогом | настраивается хуже |

Третий способ (классификатор ошибок на GOP-признаках) отложен — см.
[roadmap](roadmap.md).

## Поток данных

```
сырое аудио (.flac/.wav)
   │  16 кГц, моно (load_wave / resample_mono)
   ▼
log-mel 80 (float16) ──► кеш data/cache/logmel80_v1/<набор>/*.npy
   │  frame_features(): MFCC(13) [+Δ] [+ΔΔ] [+CMVN]  (на лету, float32)
   ▼
признаки (T, D)
   │
   ├── способ 1: MLP ─► лог-апостериорные (T, 40) ─► Витерби ─► GOP ─► порог
   │
   └── способ 2: BiLSTM ─► CTC-логиты (T, 40) ─► жадный декод ─► Левенштейн
                              │
                              ▼
                    Answer (общий формат)
                              │
                              ▼
              evaluate.py ─► precision / recall / F1 / точность диагноза
```

Ожидаемые фонемы берутся из **CMUdict** (по тексту фразы); в оценке на
L2-ARCTIC — из разметки корпуса (чтобы расхождения словаря не считались
ошибками системы).

## Структура репозитория

```
capt-net/
  pyproject.toml, uv.lock     # зависимости и точные версии
  src/capt_net/               # пакет (import capt_net)
    types.py     # общий формат ответа + разметка
    config.py    # FeatureConfig
    lexicon.py   # ARPABET + CMUdict
    features.py  # признаки (numpy) + кеш
    datasets.py  # манифесты, загрузчики корпусов, фолды, разметка
    align.py     # uniform + Витерби
    gop.py       # GOP, диагноз, пороги (способ 1)
    recognize.py # CTC-декод + Левенштейн (способ 2)
    evaluate.py  # метрики (включая вставки)
    inference.py # загрузка чекпойнта + инференс способа 1
    inference_ctc.py # загрузка чекпойнта + инференс способа 2
    models/      # mlp.py, bilstm.py, ctc.py
  scripts/        # check_env, selfcheck, smoke_torch, build_cache, prepare_*, train_*, eval_*, run_cv*, run_experiments, aggregate_results
  app/app.py      # веб-тренажёр на Gradio
  experiments/    # манифесты, разметка, фолды, конфиги, журнал
  results/        # JSON-метрики экспериментов (в git)
  docs/           # эта документация
```
