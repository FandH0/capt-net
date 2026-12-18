# Быстрый старт

## Требования

- Git.
- Python 3.13 — `uv` скачает его автоматически.
- Видеокарта NVIDIA — только для обучения; без неё всё работает на CPU, но медленнее.

## Установка

```powershell
git clone https://github.com/FandH0/capt-net.git
cd capt-net
uv sync
```

`uv sync` создаст окружение `.venv` и поставит точные версии пакетов из
`uv.lock` (torch, librosa, gradio и др.).

## Проверка окружения

```bash
uv run python scripts/check_env.py
```

На машине с NVIDIA должно быть `видеокарта доступна: True`; без видеокарты —
`False` (это нормально для CPU-режима).

## Самопроверка ядра (без GPU и данных)

```bash
uv run python scripts/selfcheck.py
```

57 проверок чистой логики на numpy: признаки, Витерби, GOP, диагноз, оценка,
Левенштейн, фолды по L1, разбор разметки. Должно быть `Итог: 57 ok, 0 fail`.

Проверка torch-части на CPU (формы моделей, CTCLoss, инференс — без данных):

```bash
uv run python scripts/smoke_torch.py
```

Ожидается `SMOKE OK`.

## Минимальный пример в коде

```python
import numpy as np
from capt_net import lexicon, gop, align
from capt_net.config import FeatureConfig

cfg = FeatureConfig()

# ожидаемые фонемы и лог-апостериорные кадров (синтетика)
phones = ["IY", "T"]
ids = [lexicon.PHONE_TO_IDX[p] for p in phones]

t, k = 20, len(lexicon.ALL_PHONES)
iy, ih, tt = (lexicon.PHONE_TO_IDX[p] for p in ("IY", "IH", "T"))
frame_classes = [iy, iy] + [ih] * 8 + [tt] * 10          # «IY» произнесли как «IH»
P = np.full((t, k), 0.0013, dtype=np.float32)
for i, c in enumerate(frame_classes):
    P[i, c] = 0.95
logp = np.log(P)

ali = align.uniform_alignment(20, 2)                     # 10 кадров на фонему
ans = gop.build_answer(logp, ali, ids, lexicon.IDX_TO_PHONE,
                       gop.GopConfig(variant="posterior", threshold=0.5))
for v in ans.verdicts:
    print(v.phoneme, v.is_error, v.diagnosis)
```

## Что дальше

1. Подготовьте данные — см. [data.md](data.md).
2. Обучите способ 1 или 2 — см. [method1-gop.md](method1-gop.md),
   [method2-ctc.md](method2-ctc.md).
3. Оцените и сравните — см. [evaluation.md](evaluation.md),
   [experiments.md](experiments.md).
4. Запустите тренажёр — см. [web-trainer.md](web-trainer.md).
