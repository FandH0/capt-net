"""Конфигурация признаков и путей.

План требует, чтобы каждая настройка признаков хранилась в своей папке кеша
с файлом ``config.json``, поэтому ``FeatureConfig`` умеет сериализоваться в
словарь и обратно.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields


@dataclass
class FeatureConfig:
    """Параметры извлечения признаков.

    Значения по умолчанию соответствуют плану: 16 кГц моно, log-mel на 80
    полос во ``float16``; MFCC, Δ, ΔΔ и CMVN считаются на лету.
    """

    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400          # окно 25 мс при 16 кГц
    hop_length: int = 160          # шаг 10 мс
    n_mels: int = 80
    fmin: float = 80.0
    fmax: float = 7600.0
    preemphasis: float = 0.97
    n_mfcc: int = 13
    input_kind: str = "mfcc"       # "mfcc" | "logmel" (Э7)
    use_delta: bool = True
    use_delta2: bool = True
    cmvn: bool = True
    cache_dtype: str = "float16"   # тип хранения log-mel в кеше

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "FeatureConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
