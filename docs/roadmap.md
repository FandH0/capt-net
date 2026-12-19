# Дорожная карта: что сделано и что осталось

Состояние на 19.12.2026.

## Сделано

- [x] Окружение: `pyproject.toml`, `uv.lock`, `.python-version`, `check_env.py`.
- [x] Пакет `capt_net` со всеми модулями из плана
  (`types`, `config`, `lexicon`, `features`, `datasets`, `align`, `gop`,
  `recognize`, `evaluate`, `inference`, `inference_ctc`, `models`).
- [x] Общий формат ответа (`PhonemeVerdict`/`Answer`) и `GroundTruth`
  (включая вставки).
- [x] Признаки: log-mel/MFCC/Δ/CMVN на numpy + кеш float16; переключатель
  `input_kind` (`mfcc` / `logmel`) и `--feature-config`.
- [x] Способ 1 (GOP): MLP, flat start, Витерби, 3 варианта GOP, диагноз,
  пороги, скрипты `train_gop.py`/`eval_gop.py`/`run_cv.py`; альтернативный
  кадровый FrameBiLSTM — `train_gop_bilstm.py`.
- [x] Способ 2 (CTC): BiLSTM+CTC, жадный декод, Левенштейн, скрипты
  `train_ctc.py`/`eval_ctc.py`/`run_cv_ctc.py`; resume через `--init-from`.
- [x] Общий модуль оценки: precision/recall/F1/точность диагноза, по фонемам и
  L1, плюс учёт вставок.
- [x] Кросс-валидация по L1 для обоих способов (leave-one-L1-group-out, 6 фолдов).
- [x] Загрузчики LibriSpeech, CMU ARCTIC, L2-ARCTIC и скрипты `prepare_*`;
  реальные данные скачаны, манифесты, truth и фолды построены, кеши собраны.
  Списки подвыборок 10/20/50/100 ч лежат в `experiments/splits/`.
- [x] Настоящий CMUdict скачан (126 038 слов) и проверен парсером
  (локально, `data/raw`, в git не входит).
- [x] Инфраструктура экспериментов: `experiments/` (README, журнал, конфиги),
  `run_experiments.py`, `aggregate_results.py`; learning curves и графики.
- [x] `train_gop.py`: `val_loss`/`val_acc`, `best.pt`, `--feature-config`.
- [x] Веб-тренажёр (Gradio) и демо-чекпоинт; запуск сервера проверен (HTTP 200).
- [x] Самопроверка чистой логики — 57 проверок на numpy, без GPU.
- [x] Эксперименты Э1–Э9 выполнены (Э6: MLP vs FrameBiLSTM; Э7: признаки/контекст;
  Э9: 10/20/50/100 ч и 2/3 слоя; дополнительные прогоны до 8 эпох).
- [x] Итоговый порог GOP-демо на всех 24 дикторах:
  `-2.1974876290149794` (`results/gop20_r2_all_lpr.json`).
- [x] Документация (`docs/`), журнал, `results/summary.md`.
- [x] Чекпойнты и результаты перенесены с GPU-сервера.

## Осталось / отложено

- [ ] CNN для Э6 — исключён по решению команды.
- [ ] Финальный тренажёр на FastAPI + HTML/JS — отложен (сейчас Gradio-прототип).
- [ ] Перенос CTC в UI, калибровка порогов, эталонные записи, другие языки.
- [ ] Сравнение попыток в рамках сессии.
- [ ] `git push` — коммиты пушатся после ревью (из песочницы push недоступен).
- [x] Способ 3 — решили отказаться (не делаем).

## Не код (к защите)

- [x] Демоверсия презентации (`docs/presentation_demo.pptx`) и текст
  выступления (`docs/presentation.md`, локально, в git не входят).
- [ ] Живая демонстрация с микрофоном на ноутбуке.
- [ ] Репетиции доклада с таймером.
- [ ] Запасное видео — не планируется.
