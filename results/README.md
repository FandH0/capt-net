# results

JSON/CSV-результаты экспериментов (в git; данные и чекпоинты — нет).
Метрики считаются общим `capt_net.evaluate`.

## Основные файлы

- `summary.md` — сводные таблицы по всем результатам.
- `gop20_r2_cv_lpr.json` — CV GOP 20 ч, `realign=2`, `lpr`.
- `ctc20_l2_cv.json`, `ctc50_l2_cv.json`, `ctc100_l2_cv.json`,
  `ctc10_l2_cv.json` (+ `ctc20_l3_cv.json`) — CV CTC по объёму/слоям.
- `ctc10_l2_e8_cv.json`, `ctc20_l2_e8_cv.json`, `ctc50_l2_e8_cv.json`,
  `ctc100_l2_e8_cv.json`, `ctc20_l3_e8_cv.json`, `ctc100_l3_e8_cv.json` —
  CTC, дообученные до 8 эпох (resume с epoch3).
- `gop20_bilstm_r2_cv_lpr.json` — Э6 (кадровый FrameBiLSTM против MLP).
- `gop20_r2_ctx0_cv_lpr.json`, `gop20_r2_ctx1_cv_lpr.json`,
  `gop20_r2_nodelta_cv_lpr.json`, `gop20_r2_logmel_cv_lpr.json` — Э7
  (контекст, MFCC без Δ/ΔΔ, log-mel).
- `ctc100_l2_e10_pilot_fold5.json` — пилот Э10: обучение на LibriSpeech + 19 ч
  неразмеченной L2-речи (без Vietnamese), тест только fold5 (Vietnamese).
- `gop20_r0_cv_lpr.json`, `gop20_r1_cv_lpr.json` — Э8 (realign 0/1).
- `gop20_r2_cv_posterior.json`, `gop20_r2_cv_lpr_freq.json` — Э4.
- `gop20_r2_cv_perphoneme.json` — Э5 (общий vs пер-фонемный порог).
- `gop20_r2_all_lpr.json`, `ctc100_l2_all.json` — полная оценка Э3
  (`per_phoneme`, `per_l1`); для GOP порог подобран на всех дикторах.
- `gop20_r2_error_analysis.json`, `ctc100_l2_error_analysis.json` — матрицы
  «ожидали → прозвучало» и диагнозов.
- `gop_priors_train20h.json` — частоты фонем для `lpr_freq`.
- `learning_curves/` — сырые логи, CSV/JSON метрик по эпохам и графики.

## Сводка

```bash
uv run python scripts/aggregate_results.py --results-dir results --out results/summary.md
```
