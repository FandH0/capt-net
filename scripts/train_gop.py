"""Обучение способа 1: flat start + классификатор кадров + реальнировка.

Схема (по плану):

* итерация 0 — равномерное выравнивание (flat start) и первый MLP;
* итерации 1..N — реальнировка Витерби по апостериорным вероятностям
  обученного MLP и повторное обучение.

Пример::

    uv run python scripts/train_gop.py \
        --cache data/cache/logmel80_v1 --train train20h --val dev_clean \
        --cmudict data/raw/cmudict.dict \
        --hidden 256,256 --context 2 --epochs 3 --out checkpoints/gop

Признаки грузятся целиком в память (20 ч MFCC ≈ 1,1 ГБ — как в плане).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import align, lexicon  # noqa: E402
from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.features import frame_features, load_logmel  # noqa: E402
from capt_net.models import FrameClassifier, count_parameters  # noqa: E402


def load_cache_list(cache_dir: str, name: str) -> tuple[FeatureConfig, list[dict]]:
    cfg = FeatureConfig.load(os.path.join(cache_dir, "config.json"))
    rows: list[dict] = []
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({**r, "n_frames": int(r["n_frames"])})
    return cfg, rows


def build_features(
    cache_dir: str, name: str, cmudict: dict, drop_oov: bool = True,
    feature_overrides: dict | None = None,
) -> tuple[FeatureConfig, list[np.ndarray], list[list[int]], list[str]]:
    """Возвращает (cfg, список признаков на высказывание, фонемные id, utt_id)."""
    cfg, rows = load_cache_list(cache_dir, name)
    if feature_overrides:
        cfg = FeatureConfig.from_dict({**cfg.to_dict(), **feature_overrides})
    feats_list: list[np.ndarray] = []
    phones_list: list[list[int]] = []
    utt_ids: list[str] = []
    for r in rows:
        npy = os.path.join(cache_dir, r["npy"])
        logmel = load_logmel(os.path.dirname(npy), os.path.splitext(os.path.basename(npy))[0])
        feats = frame_features(logmel, cfg)
        phones = lexicon.sentence_to_phones(cmudict, r["text"], drop_oov=drop_oov)
        ids = [lexicon.PHONE_TO_IDX[p] for p in phones]
        if not ids or len(feats) < len(ids):
            continue
        feats_list.append(feats)
        phones_list.append(ids)
        utt_ids.append(r["utt_id"])
    return cfg, feats_list, phones_list, utt_ids


@torch.no_grad()
def model_log_posteriors(model: FrameClassifier, feats: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    """Лог-апостериорные вероятности кадров ``(T, C)`` текущей модели."""
    model.eval()
    x = torch.from_numpy(feats).to(device)
    outs = []
    for i in range(0, x.shape[0], batch):
        logits = model(x[i:i + batch])
        outs.append(torch.log_softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def flat_start_labels(
    feats_list: list[np.ndarray],
    phones_list: list[list[int]],
    model: FrameClassifier | None = None,
    device: str = "cpu",
) -> list[np.ndarray]:
    """Метки кадров: равномерно (iter 0) или реальнировка Витерби (iter > 0)."""
    labels_list: list[np.ndarray] = []
    for feats, ids in zip(feats_list, phones_list):
        if model is None:
            ali = align.uniform_alignment(len(feats), len(ids))
        else:
            logp = model_log_posteriors(model, feats, device)
            ali = align.viterbi_alignment(logp, ids)
        labels_list.append(align.alignment_to_frame_labels(ali, ids))
    return labels_list


def train_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.shape[0]
    return total_loss / max(1, len(loader.dataset))


@torch.no_grad()
def frame_accuracy(model, feats, y, device, batch: int = 4096) -> float:
    model.eval()
    x = torch.from_numpy(feats).to(device)
    yt = torch.from_numpy(y)
    correct = 0
    for i in range(0, x.shape[0], batch):
        pred = model(x[i:i + batch]).argmax(dim=1).cpu()
        correct += int((pred == yt[i:i + batch]).sum())
    return correct / len(y)


@torch.no_grad()
def frame_loss(model, feats, y, device, batch: int = 4096) -> float:
    """Кросс-энтропия на кадрах (для валидации)."""
    model.eval()
    x = torch.from_numpy(feats).to(device)
    yt = torch.from_numpy(y).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    total = 0.0
    n = 0
    for i in range(0, x.shape[0], batch):
        logits = model(x[i:i + batch])
        total += float(criterion(logits, yt[i:i + batch])) * logits.shape[0]
        n += logits.shape[0]
    return total / max(1, n)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--train", required=True, help="имя набора в кеше (напр. train20h)")
    p.add_argument("--val", default="", help="имя валидационного набора в кеше (напр. dev_clean)")
    p.add_argument("--cmudict", required=True)
    p.add_argument("--hidden", default="256,256", help="размеры скрытых слоёв через запятую")
    p.add_argument("--context", type=int, default=0)
    p.add_argument("--feature-config", default="", help="JSON с переопределением FeatureConfig (Э7)")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--realign", type=int, default=2, help="сколько раз реальнировать Витерби")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="", help="cuda/cpu; пусто — авто")
    p.add_argument("--out", required=True, help="каталог чекпойнтов")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    hidden = [int(x) for x in args.hidden.split(",") if x]

    cmudict = lexicon.parse_cmudict(args.cmudict)
    overrides = json.load(open(args.feature_config, encoding="utf-8")) if args.feature_config else None
    cfg, feats_list, phones_list, utt_ids = build_features(
        args.cache, args.train, cmudict, feature_overrides=overrides
    )
    print(f"обучение: {len(feats_list)} высказываний, {sum(len(f) for f in feats_list)} кадров")

    v_feats_list: list[np.ndarray] = []
    v_phones_list: list[list[int]] = []
    if args.val:
        _, v_feats_list, v_phones_list, _ = build_features(
            args.cache, args.val, cmudict, feature_overrides=overrides
        )
    val_feats = np.concatenate(v_feats_list) if v_feats_list else None

    input_dim = feats_list[0].shape[1]
    num_classes = len(lexicon.ALL_PHONES)
    model = FrameClassifier(input_dim, hidden, num_classes, args.context, args.dropout).to(device)
    print(f"модель: input={input_dim} hidden={hidden} classes={num_classes} "
          f"context={args.context} input_kind={cfg.input_kind} "
          f"use_delta={cfg.use_delta} use_delta2={cfg.use_delta2} "
          f"params={count_parameters(model)} device={device}")

    os.makedirs(args.out, exist_ok=True)
    best_score = float("-inf")
    best_state = None
    for it in range(args.realign + 1):
        val_labels = None
        if v_feats_list:
            # метки валидации — Витерби по текущей модели (до обучения итерации)
            val_labels = np.concatenate(
                flat_start_labels(v_feats_list, v_phones_list, model if it > 0 else None, device)
            )
        labels_list = flat_start_labels(feats_list, phones_list, model if it > 0 else None, device)
        x = np.concatenate(feats_list)
        y = np.concatenate(labels_list)
        data = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = torch.nn.CrossEntropyLoss()
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, loader, optimizer, criterion, device)
            acc = frame_accuracy(model, x, y, device)
            val_str = ""
            score = acc
            if val_feats is not None and val_labels is not None:
                val_acc = frame_accuracy(model, val_feats, val_labels, device)
                val_loss = frame_loss(model, val_feats, val_labels, device)
                val_str = f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
                score = val_acc
            print(f"  iter{it} epoch{epoch}: loss={loss:.4f} acc={acc:.4f}{val_str}", flush=True)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.save(
            {
                "input_dim": input_dim,
                "hidden": hidden,
                "num_classes": num_classes,
                "context": args.context,
                "phones": lexicon.ALL_PHONES,
                "feature_config": cfg.to_dict(),
                "model_state": model.state_dict(),
            },
            os.path.join(args.out, f"iter{it}.pt"),
        )

    best_state_final = best_state if best_state is not None else model.state_dict()
    torch.save({"input_dim": input_dim, "hidden": hidden, "num_classes": num_classes,
                "context": args.context, "phones": lexicon.ALL_PHONES,
                "feature_config": cfg.to_dict(), "model_state": best_state_final},
               os.path.join(args.out, "best.pt"))
    print(f"чекпойнты сохранены в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
