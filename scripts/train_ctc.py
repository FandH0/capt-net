"""Обучение способа 2: распознаватель фонем на CTC (BiLSTM).

Пример::

    uv run python scripts/train_ctc.py \
        --cache data/cache/logmel80_v1 --train train20h --val dev_clean \
        --cmudict data/raw/cmudict.dict \
        --hidden 256 --layers 2 --epochs 3 --out checkpoints/ctc

Батчи собираются из фраз близкой длины (по плану: «читаем пофразно и собираем
батчи из фраз близкой длины»). После каждой эпохи печатается PER на dev.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import lexicon, recognize  # noqa: E402
from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.features import frame_features, load_logmel  # noqa: E402
from capt_net.models import PhonemeCTC, count_parameters  # noqa: E402


def load_cache_list(cache_dir: str, name: str) -> tuple[FeatureConfig, list[dict]]:
    cfg = FeatureConfig.load(os.path.join(cache_dir, "config.json"))
    rows: list[dict] = []
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({**r, "n_frames": int(r["n_frames"])})
    return cfg, rows


def build_set(cache_dir: str, name: str, cmudict: dict) -> tuple[FeatureConfig, list[np.ndarray], list[np.ndarray]]:
    """Возвращает ``(cfg, признаки, целевые индексы CTC)`` по высказываниям."""
    cfg, rows = load_cache_list(cache_dir, name)
    feats: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for r in rows:
        npy = os.path.join(cache_dir, r["npy"])
        logmel = load_logmel(os.path.dirname(npy), os.path.splitext(os.path.basename(npy))[0])
        f = frame_features(logmel, cfg)
        phones = lexicon.sentence_to_phones(cmudict, r["text"], drop_oov=True)
        if not phones:
            continue
        t = np.array([recognize.CTC_IDX[p] for p in phones], dtype=np.int64)
        if len(t) > f.shape[0]:
            continue  # CTC требует: целевая длина не больше входной
        feats.append(f)
        targets.append(t)
    return cfg, feats, targets


def make_batches(feats: list[np.ndarray], targets: list[np.ndarray], batch_size: int, shuffle: bool):
    order = list(range(len(feats)))
    if shuffle:
        np.random.shuffle(order)
    # группируем по близкой длине
    idx = sorted(order, key=lambda i: feats[i].shape[0])
    for start in range(0, len(idx), batch_size):
        batch = idx[start:start + batch_size]
        t_max = max(feats[i].shape[0] for i in batch)
        u_max = max(targets[i].shape[0] for i in batch)
        x = np.zeros((len(batch), t_max, feats[0].shape[1]), dtype=np.float32)
        y = np.zeros((len(batch), u_max), dtype=np.int64)
        in_lens = np.zeros(len(batch), dtype=np.int64)
        tgt_lens = np.zeros(len(batch), dtype=np.int64)
        for k, i in enumerate(batch):
            x[k, :feats[i].shape[0]] = feats[i]
            y[k, :targets[i].shape[0]] = targets[i]
            in_lens[k] = feats[i].shape[0]
            tgt_lens[k] = targets[i].shape[0]
        yield torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(in_lens), torch.from_numpy(tgt_lens)


@torch.no_grad()
def decode_all(model, feats, device, batch: int = 64) -> list[list[str]]:
    model.eval()
    out: list[list[str]] = []
    for f in feats:
        x = torch.from_numpy(f).unsqueeze(0).to(device)
        logits = model(x)[0]  # (T, C)
        logp = torch.log_softmax(logits, dim=1).cpu().numpy()
        out.append(recognize.greedy_decode(logp))
    return out


def phoneme_error_rate(expected: list[str], recognized: list[str]) -> float:
    ops = recognize.levenshtein_align(expected, recognized)
    edits = sum(1 for op, _, _ in ops if op != "match")
    return edits / max(1, len(expected))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", default="")
    p.add_argument("--cmudict", required=True)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--init-from", default="", help="чекпойнт для продолжения обучения (resume)")
    p.add_argument("--start-epoch", type=int, default=0, help="следующая эпоха после resume")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    cmudict = lexicon.parse_cmudict(args.cmudict)
    cfg, feats, targets = build_set(args.cache, args.train, cmudict)
    print(f"обучение: {len(feats)} высказываний")

    val_feats: list[np.ndarray] = []
    val_expected: list[list[str]] = []
    if args.val:
        _, val_feats, val_targets = build_set(args.cache, args.val, cmudict)
        val_expected = [[recognize.CTC_PHONES[i] for i in t] for t in val_targets]

    input_dim = feats[0].shape[1]
    model = PhonemeCTC(input_dim, args.hidden, recognize.NUM_CTC_CLASSES, args.layers, args.dropout).to(device)
    print(f"модель: input={input_dim} hidden={args.hidden} layers={args.layers} "
          f"classes={recognize.NUM_CTC_CLASSES} params={count_parameters(model)} device={device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc_loss = torch.nn.CTCLoss(blank=recognize.BLANK_IDX, zero_infinity=True)
    os.makedirs(args.out, exist_ok=True)

    start_epoch = args.start_epoch
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if start_epoch == 0:
            m = re.search(r"epoch(\d+)", os.path.basename(args.init_from))
            if m:
                start_epoch = int(m.group(1))
        print(f"resume из {args.init_from}, продолжаем с эпохи {start_epoch + 1}", flush=True)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        total = 0.0
        n_batches = 0
        for x, y, in_lens, tgt_lens in make_batches(feats, targets, args.batch_size, shuffle=True):
            x, y = x.to(device), y.to(device)
            logits = model(x)  # (B, T, C)
            log_probs = torch.log_softmax(logits, dim=2).permute(1, 0, 2)  # (T, B, C)
            loss = ctc_loss(log_probs, y, in_lens, tgt_lens)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            n_batches += 1
        avg = total / max(1, n_batches)

        per = float("nan")
        if val_feats:
            rec = decode_all(model, val_feats, device)
            per = float(np.mean([phoneme_error_rate(e, r) for e, r in zip(val_expected, rec)]))
        print(f"epoch{epoch}: loss={avg:.4f} val_PER={per:.4f}", flush=True)

        torch.save({
            "input_dim": input_dim, "hidden": args.hidden, "num_classes": recognize.NUM_CTC_CLASSES,
            "num_layers": args.layers, "feature_config": cfg.to_dict(), "ctc_phones": recognize.CTC_PHONES,
            "model_state": model.state_dict(),
        }, os.path.join(args.out, f"epoch{epoch}.pt"))

    print(f"чекпойнты сохранены в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
