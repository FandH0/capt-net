# Способ 2: распознаватель фонем на CTC

Реализация: `src/capt_net/models/bilstm.py`, `models/ctc.py`, `recognize.py`,
скрипты `train_ctc.py`, `eval_ctc.py`.

## Идея

1. BiLSTM по признакам кадров предсказывает по кадру распределение над
   классами CTC (blank + 39 фонем = 40).
2. Обучение функцией потерь **CTCLoss** — без явных границ фонем, только по
   целевой цепочке.
3. На инференсе жадное декодирование даёт распознанную цепочку фонем.
4. Цепочку сравниваем с ожидаемой по **расстоянию Левенштейна** — получаем
   замены, пропуски и вставки → вердикты.

Преимущество перед GOP: не нужны границы фонем, видны замены, пропуски и
вставки. Слабость: ошибка распознавания становится ложной тревогой, строгость
настраивается хуже.

## Модель — `PhonemeCTC`

```python
PhonemeCTC(input_dim, hidden_dim, num_classes, num_layers=2, dropout=0.0)
```

- `BiLSTM` (`bilstm.py`): многослойный двунаправленный LSTM, `batch_first`.
- `fc`: проекция `2·hidden → num_classes`.
- На выходе логиты `(B, T, num_classes)`; для `CTCLoss` они приводятся к
  `(T, B, C)` через `log_softmax(...).permute(1, 0, 2)`.

## Декодирование — `recognize.py`

| Функция | Назначение |
|---|---|
| `greedy_decode(log_probs)` | убрать blank, сжать повторы → цепочка фонем |
| `levenshtein_align(expected, recognized)` | операции `match/sub/del/ins` |
| `build_answer_from_chains(expected, recognized)` | → `Answer` |

Вердикты:

- `match` — норма (`score=1.0`);
- `sub` — ошибка, `predicted_phone` = распознанная фонема, диагноз
  «вместо /X/ прозвучало /Y/»;
- `del` — ошибка, диагноз «звук /X/ пропущен»;
- `ins` — вставка, попадает в `Answer.insertions`.

## Обучение (скрипт `train_ctc.py`)

- Батчи из фраз **близкой длины** (паддинг внутри батча), как в плане.
- Отбрасываются фразы, у которых целевая цепочка длиннее числа кадров
  (требование CTC: `target_len ≤ input_len`).
- После каждой эпохи печатается **PER** (phone error rate = правки / длина
  цепочки) на dev.
- Чекпойнты: `checkpoints/ctc/epoch{i}.pt`.

```bash
uv run python scripts/train_ctc.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256 --layers 2 --epochs 3 --out checkpoints/ctc
```

## Оценка (скрипт `eval_ctc.py`)

```bash
uv run python scripts/eval_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --truth experiments/truth/folds/fold0_test.csv --out results/ctc_fold0.json
```

## Кросс-валидация по L1

```bash
uv run python scripts/run_cv_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --out results/ctc_cv.json
```

Инференс вынесен в модуль `capt_net.inference_ctc` (`load_checkpoint`,
`decode_logmel`, `answer_from_logmel`).
