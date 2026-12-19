"""Признаки: log-mel, MFCC, дельты и CMVN.

Извлечение реализовано на чистом numpy, чтобы пайплайн признаков был
детерминированным и проверяемым без GPU. Библиотека ``librosa`` нужна только
для чтения и ресэмплинга аудио в :func:`load_wave`.

Схема (по плану):

* в кеш пишется только log-mel на 80 полос во ``float16`` (20 ч ≈ 1,2 ГБ);
* MFCC (DCT от log-mel), Δ, ΔΔ и CMVN считаются на лету при загрузке.
"""
from __future__ import annotations

import os

import numpy as np

from .config import FeatureConfig

_EPS = 1e-10


def hz_to_mel(hz: float | np.ndarray) -> float | np.ndarray:
    """Герцы в мел (шкала HTK: ``mel = 2595 * log10(1 + hz/700)``)."""
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    """Мел в герцы (обратная шкала HTK)."""
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int,
    n_fft: int,
    sample_rate: int,
    fmin: float = 80.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Треугольный мел-фильтрбанк (HTK). Возвращает ``(n_mels, n_fft//2+1)``."""
    if fmax is None:
        fmax = sample_rate / 2
    n_bins = n_fft // 2 + 1
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        if center > left:
            fb[i, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[i, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def preemphasis(wave: np.ndarray, coef: float) -> np.ndarray:
    """Предыскажение ``y[t] -= coef * y[t-1]`` (первый отсчёт не меняется)."""
    if coef <= 0:
        return wave
    out = np.array(wave, dtype=np.float32, copy=True)
    out[1:] -= coef * wave[:-1]
    return out


def _frame_windows(wave: np.ndarray, win_length: int, hop_length: int) -> np.ndarray:
    """Разбивает сигнал на кадры ``(n_frames, win_length)`` без центрирования."""
    n = wave.shape[0]
    if n < win_length:
        wave = np.pad(wave, (0, win_length - n))
        n = win_length
    n_frames = 1 + (n - win_length) // hop_length
    idx = np.arange(win_length)[None, :] + np.arange(n_frames)[:, None] * hop_length
    return wave[idx]


def stft_power(wave: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Спектр мощности ``(n_frames, n_fft//2+1)`` (окно Ханна)."""
    wave = np.asarray(wave, dtype=np.float32)
    wave = preemphasis(wave, cfg.preemphasis)
    frames = _frame_windows(wave, cfg.win_length, cfg.hop_length)
    window = np.hanning(cfg.win_length).astype(np.float32)
    frames = frames * window
    spec = np.fft.rfft(frames, n=cfg.n_fft, axis=1)
    return (spec.real**2 + spec.imag**2) / cfg.n_fft


def log_mel_from_wave(wave: np.ndarray, cfg: FeatureConfig, floor: float = _EPS) -> np.ndarray:
    """log-mel ``(n_frames, n_mels)`` во ``float16`` — то, что пишется в кеш."""
    power = stft_power(wave, cfg)
    fb = mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sample_rate, cfg.fmin, cfg.fmax)
    mel = power @ fb.T.astype(np.float32)
    return np.log(np.maximum(mel, floor)).astype(np.float16)


def _dct_basis(n_mfcc: int, n_mels: int) -> np.ndarray:
    """Ортонормированный базис DCT-II: ``(n_mels, n_mfcc)``."""
    k = np.arange(n_mfcc)[:, None]
    n = np.arange(n_mels)[None, :]
    basis = np.cos(np.pi / n_mels * (n + 0.5) * k)
    basis[0] *= np.sqrt(1.0 / n_mels)
    basis[1:] *= np.sqrt(2.0 / n_mels)
    return basis.T


def mfcc_from_logmel(logmel: np.ndarray, n_mfcc: int) -> np.ndarray:
    """MFCC (DCT-II от log-mel): ``(n_frames, n_mfcc)`` во ``float32``."""
    logmel = np.asarray(logmel, dtype=np.float32)
    return logmel @ _dct_basis(n_mfcc, logmel.shape[1]).astype(np.float32)


def delta(feats: np.ndarray, order: int = 1, width: int = 2) -> np.ndarray:
    """Дельта-коэффициенты (первая/вторая производная) по времени."""
    feats = np.asarray(feats, dtype=np.float32)
    if order == 0:
        return feats
    t_max = feats.shape[0] - 1
    denom = 2.0 * sum(w * w for w in range(1, width + 1))
    out = np.zeros_like(feats)
    for t in range(feats.shape[0]):
        acc = np.zeros(feats.shape[1], dtype=np.float64)
        for w in range(1, width + 1):
            acc += w * (feats[min(t + w, t_max)] - feats[max(t - w, 0)])
        out[t] = acc / denom
    return out.astype(np.float32)


def cmvn(feats: np.ndarray) -> np.ndarray:
    """Покадровая нормализация (среднее/дисперсия по всему высказыванию)."""
    feats = np.asarray(feats, dtype=np.float32)
    mu = feats.mean(axis=0, keepdims=True)
    sigma = feats.std(axis=0, keepdims=True) + _EPS
    return ((feats - mu) / sigma).astype(np.float32)


def frame_features(logmel: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Вход для моделей: MFCC или log-mel [+ Δ] [+ ΔΔ] [+ CMVN].

    ``input_kind="mfcc"`` — базовый вариант; ``"logmel"`` — вариант Э7,
    когда DCT не применяется и модель получает log-mel (80 полос) напрямую.
    """
    logmel = np.asarray(logmel, dtype=np.float32)
    if cfg.input_kind == "logmel":
        base = logmel
    elif cfg.input_kind == "mfcc":
        base = mfcc_from_logmel(logmel, cfg.n_mfcc)
    else:
        raise ValueError(f"неизвестный input_kind: {cfg.input_kind!r}")
    parts = [base]
    if cfg.use_delta:
        parts.append(delta(base, 1))
    if cfg.use_delta2:
        parts.append(delta(base, 2))
    feats = np.concatenate(parts, axis=1)
    if cfg.cmvn:
        feats = cmvn(feats)
    return feats.astype(np.float32)


def load_wave(path: str, sample_rate: int = 16000) -> np.ndarray:
    """Читает аудио и приводит к ``sample_rate`` моно (float32)."""
    try:
        import librosa  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("для чтения аудио нужен librosa — выполните `uv sync`") from exc
    wave, _ = librosa.load(path, sr=sample_rate, mono=True)
    return np.asarray(wave, dtype=np.float32)


def resample_mono(wave: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Приводит массив (например, из микрофона) к ``target_sr`` моно float32."""
    try:
        import librosa  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("для ресэмплинга нужен librosa — выполните `uv sync`") from exc
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if orig_sr != target_sr:
        wave = librosa.resample(wave, orig_sr=orig_sr, target_sr=target_sr)
    return np.asarray(wave, dtype=np.float32)


def trim_silence(
    wave: np.ndarray,
    sample_rate: int,
    *,
    top_db: float = 35.0,
    pad_ms: float = 30.0,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Обрезает ведущую и конечную тишину до нарезки на кадры.

    Используется только в Gradio-инференсе: корпусные данные и кэш признаков
    не проходят через эту функцию. RMS считается по коротким кадрам; активны
    кадры не тише ``max_rms * 10 ** (-top_db / 20)``. Вокруг найденной речи
    оставляется ``pad_ms``, чтобы не срезать атаку резкого согласного.
    """
    wave = np.asarray(wave, dtype=np.float32)
    if wave.size == 0:
        return wave
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    win = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    if wave.size < win:
        return wave

    frames = np.lib.stride_tricks.sliding_window_view(wave, win)[::hop]
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak = float(rms.max())
    if not np.isfinite(peak) or peak <= _EPS:
        return wave

    threshold = peak * 10.0 ** (-float(top_db) / 20.0)
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return wave

    pad = int(round(sample_rate * pad_ms / 1000.0))
    start = max(0, int(active[0]) * hop - pad)
    end = min(wave.size, int(active[-1]) * hop + win + pad)
    trimmed = wave[start:end]
    return trimmed if trimmed.size else wave


def wave_to_logmel(
    wave: np.ndarray,
    orig_sr: int,
    cfg: FeatureConfig,
    *,
    trim: bool = False,
    trim_top_db: float = 35.0,
    trim_pad_ms: float = 30.0,
) -> np.ndarray:
    """Микрофонный сигнал → log-mel (ресэмпл в 16 кГц + признаки).

    ``trim=True`` включает обрезку ведущей/конечной тишины — это используется
    только в Gradio; по умолчанию поведение прежнее.
    """
    wave = resample_mono(wave, orig_sr, cfg.sample_rate)
    if trim:
        wave = trim_silence(wave, cfg.sample_rate, top_db=trim_top_db, pad_ms=trim_pad_ms)
    return log_mel_from_wave(wave, cfg)


# --------------------------------------------------------------------------- #
# Кеш log-mel
# --------------------------------------------------------------------------- #
def cache_dir_name(cfg: FeatureConfig) -> str:
    """Имя папки кеша для конкретной настройки, напр. ``logmel80_v1``."""
    return f"logmel{cfg.n_mels}_v1"


def logmel_path(cache_dir: str, utt_id: str) -> str:
    """Путь к ``.npy`` с log-mel конкретного высказывания."""
    return os.path.join(cache_dir, f"{utt_id}.npy")


def save_logmel(cache_dir: str, utt_id: str, logmel: np.ndarray) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = logmel_path(cache_dir, utt_id)
    np.save(path, logmel.astype(np.float16))
    return path


def load_logmel(cache_dir: str, utt_id: str) -> np.ndarray:
    return np.load(logmel_path(cache_dir, utt_id))
