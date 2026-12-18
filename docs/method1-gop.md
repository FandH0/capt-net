# Способ 1: классификатор кадров + GOP

Реализация: `src/capt_net/models/mlp.py`, `align.py`, `gop.py`, `inference.py`,
скрипты `train_gop.py`, `eval_gop.py`, `run_cv.py`.

## Идея

1. MLP по признакам кадра предсказывает апостериорную вероятность фонемы
   (40 классов: SIL + 39 фонем).
2. Ожидаемую цепочку фонем принудительно выравниваем по кадрам (Витерби).
3. Для каждой ожидаемой фонемы считаем **GOP** — насколько хорошо её кадры
   согласуются с её же апостериорной вероятностью.
4. Если GOP ниже порога — ошибка; диагноз «вместо /X/ прозвучало /Y/» берётся
   из наиболее вероятной «чужой» фонемы на этих кадрах.

## Модель — `FrameClassifier` (MLP)

```python
FrameClassifier(input_dim, hidden_dims, num_classes, context=0, dropout=0.0)
```

- `input_dim` — размерность признаков кадра (39 при дефолтах).
- `context` — число соседних кадров слева/справа для склейки
  (`splice_context`, вход `D × (2·context+1)`).
- На выходе — логиты `(B, T, num_classes)`, обучение `CrossEntropyLoss`.

## Flat start (обучение)

Итерации выравнивания кадров (скрипт `train_gop.py`, флаг `--realign`):

1. **iter0** — равномерное выравнивание `uniform_alignment` (метки кадров
   «вслепую»), обучение первого MLP.
2. **iter1..N** — реальнировка Витерби по апостериорным вероятностям текущего
   MLP, повторное обучение.

Каждый итерация сохраняется в `checkpoints/gop/iter{i}.pt`, лучшая — `best.pt`.

## Выравнивание — `align.py`

| Функция | Назначение |
|---|---|
| `uniform_alignment(n_frames, n_phones)` | равномерное разбиение (iter0) |
| `viterbi_alignment(log_posteriors, phoneme_ids)` | лево-правый HMM с самопереходом, каждая фонема ≥ `min_frames` кадра |
| `alignment_to_frame_labels(alignment, phoneme_ids)` | метки классов для обучения |

Вход Витерби — **лог**-апостериорные кадров `(T, K)`; выход — позиция фонемы
для каждого кадра `(T,)`.

## GOP — `gop.py`

Три варианта (эксперимент Э4), во всех **чем меньше, тем вероятнее ошибка**:

| Вариант | Формула | Смысл |
|---|---|---|
| `posterior` | `mean P(p | frame)` | чистая апостериорная вероятность |
| `lpr` | `mean [ log P(p) − log max_{q≠p} P(q) ]` | log posterior ratio |
| `lpr_freq` | LPR `+ log prior(p)` | поправка на априорную частоту фонемы |

Порог (`GopConfig.threshold` или `per_phoneme`) отделяет ошибку от нормы.
Подбор порога по максимуму F1 — `select_threshold`.

## Диагноз

`segment_actual` берёт фонему с наибольшей средней апостериорной вероятностью
на кадрах ошибки (исключая ожидаемую) — это и есть «что прозвучало вместо».
`build_answer` собирает `Answer` целиком.

## Запуск

```bash
# обучение
uv run python scripts/train_gop.py --cache data/cache/logmel80_v1 --train train20h --val dev_clean --cmudict data/raw/cmudict.dict --hidden 256,256 --context 2 --realign 2 --epochs 3 --out checkpoints/gop

# оценка на разметке ошибок (первый F1)
uv run python scripts/eval_gop.py --checkpoint checkpoints/gop/best.pt --cache data/cache/logmel80_v1 --name l2arctic --truth experiments/truth/folds/fold0_test.csv --variant lpr --select-threshold --threshold-truth experiments/truth/folds/fold0_train.csv --out results/gop_fold0.json
```

Во время обучения печатаются `loss`/`acc`, а при `--val` — `val_loss`/`val_acc`
по Витерби-разметке, построенной текущей моделью до обучения итерации
(метрика согласованности). `best.pt` — лучший чекпойнт по `val_acc` (или по
train accuracy, если `--val` не задан).

Полный список аргументов — в [scripts.md](scripts.md).
