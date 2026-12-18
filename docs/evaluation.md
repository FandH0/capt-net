# Оценка

Реализация — `src/capt_net/evaluate.py`. Один модуль работает для обоих
способов (условие честной оценки).

## Метрики

По каждой фразе (`evaluate(predicted: Answer, truth: GroundTruth)`):

- **precision** = TP / (TP + FP);
- **recall** = TP / (TP + FN);
- **F1** = 2·P·R / (P + R);
- **точность диагноза** — среди найденных и действительно ошибочных фонем доля
  тех, у кого предсказанный звук совпал с эталонным `actual`;
- **вставки** (`Answer.insertions` / `GroundTruth.insertions`) входят в общие
  precision/recall/F1 и считаются отдельно (`insertion_precision`,
  `insertion_recall`, `insertion_f1`); сопоставляются по составу
  (мультимножеству), без учёта позиции. Эталонные вставки с неизвестной фонемой
  (`None`) соответствуют любой оставшейся предсказанной вставке.

Сводные функции:

| Функция | Назначение |
|---|---|
| `evaluate(predicted, truth)` | метрики одной фразы + разбивка по фонемам |
| `pool(results)` | микро-усреднение по нескольким фразам |
| `evaluate_many(pairs)` | общие метрики + разбивка по L1 |
| `pool_per_phoneme(results)` | F1 и точность диагноза по каждой фонеме |

## Кросс-валидация по L1

Правила из плана:

1. **6 фолдов** (leave-one-L1-group-out): в каждом фолде 5 групп (20 дикторов)
   — на подбор порогов, шестая (4 диктора) — на тест.
2. **Тестовая часть никогда не используется для настройки** — ни для порогов,
   ни для выбора эпох.
3. Ожидаемые фонемы в оценке берутся **из разметки L2-ARCTIC**, чтобы
   расхождения словаря не засчитывались как ошибки.
4. В отчёт идут **среднее и разброс** F1 по шести фолдам.

Запуск кросс-валидации способа 1 (порог подбирается на train-фолде, F1 — на
test-фолде):

```bash
uv run python scripts/prepare_folds.py --truth experiments/truth/l2arctic.csv --out experiments/truth/folds

uv run python scripts/run_cv.py --checkpoint checkpoints/gop/best.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --variant lpr --out results/gop_cv.json
```

Результат — `f1_mean` и `f1_std` по фолдам.

Запуск кросс-валидации способа 2 (порог не нужен):

```bash
uv run python scripts/run_cv_ctc.py --checkpoint checkpoints/ctc/epoch3.pt --cache data/cache/logmel80_v1 --name l2arctic --folds experiments/truth/folds --out results/ctc_cv.json
```

В JSON сохраняются результаты по фолдам и средние precision/recall/точность
диагноза/insertion F1.

## Порог для тренажёра

Пороги для веб-тренажёра в самом конце подбираются **на всех 24 дикторах**
L2-ARCTIC (не только на обучающих фолдах).
