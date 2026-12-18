# Кривые обучения

Данные для графиков прогресса обучения моделей capt-net.

## Файлы

- `raw_logs/` — сырые логи обучения с сервера (stdout):
  - GOP: строки `iterN epochM: loss=... acc=... val_loss=... val_acc=...`;
  - CTC: строки `epochN: loss=... val_PER=...`.
- `learning_curves.csv` — tidy-таблица для построения графиков.
- `learning_curves.json` — те же данные списком словарей.
- `learning_curves_summary.json` — лучшая точка по каждому прогону.

## Колонки CSV

`run, method, data_hours, layers, realign, params, iteration, epoch, loss,
train_acc, val_loss, val_acc, val_per, run_elapsed_s, start_utc, done_utc,
log_file`.

- `run` — имя прогона: `ctc20_l2`, `ctc100_l2`, `ctc50_l2`, `ctc10_l2`,
  `ctc20_l3`, `gop20_r0`, `gop20_r1`, `gop20_r2`.
- `data_hours` — объём обучающих данных (LibriSpeech train-clean-100,
  подвыборки 10/20/50/100 ч).
- `realign` — число итераций переразметки Витерби для GOP.
- `layers` — число слоёв BiLSTM для CTC.
- `val_PER` — phone error rate на dev-clean; меньше — лучше.
- `val_acc` — точность кадров на dev-clean; больше — лучше.

## Обновление

```powershell
# скопировать свежие логи с сервера в results/learning_curves/raw_logs,
# затем:
uv run python scripts/collect_learning_curves.py --logs results/learning_curves/raw_logs --out results/learning_curves
```

## Что строить для презентации

1. **CTC**: `val_PER` по эпохам для 20 ч и 100 ч (и 10/50 ч, если готовы);
   дополнительно `loss` по эпохам.
2. **GOP**: `val_acc` по итерациям/эпохам для `realign=0/1/2`.
3. **Время обучения**: `run_elapsed_s` по прогонам (для GOP realign=2
   заметно больше из-за CPU-Витерби).

Первый неудачный запуск CTC с batch=32 (OOM) в таблицу не входит; в
`raw_logs/train_ctc20_l2.log` он сохранён как история.
