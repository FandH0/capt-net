"""Обучение кадрового классификатора на BiLSTM (Э6) с flat start и Витерби.

Повторяет протокол ``train_gop.py`` (MLP), но модель обрабатывает
последовательности кадров. Батчи собираются из фраз близкой длины с padding;
loss считается только по реальным кадрам. Чекпойнт содержит ``arch="bilstm"``,
поэтому ``capt_net.inference.load_checkpoint`` и ``run_cv.py`` загружают его
без изменений интерфейса.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import align, lexicon  # noqa: E402
from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.features import frame_features, load_logmel  # noqa: E402
from capt_net.models import FrameBiLSTM, count_parameters  # noqa: E402


def load_cache_list(cache_dir: str, name: str):
    cfg = FeatureConfig.load(os.path.join(cache_dir, "config.json"))
    rows = []
    with open(os.path.join(cache_dir, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({**r, "n_frames": int(r["n_frames"])})
    return cfg, rows


def build_features(cache_dir, name, cmudict, feature_overrides=None):
    cfg, rows = load_cache_list(cache_dir, name)
    if feature_overrides:
        cfg = FeatureConfig.from_dict({**cfg.to_dict(), **feature_overrides})
    feats_list, phones_list, utt_ids = [], [], []
    for r in rows:
        npy = os.path.join(cache_dir, r["npy"])
        logmel = load_logmel(os.path.dirname(npy), os.path.splitext(os.path.basename(npy))[0])
        feats = frame_features(logmel, cfg)
        phones = lexicon.sentence_to_phones(cmudict, r["text"], drop_oov=True)
        ids = [lexicon.PHONE_TO_IDX[p] for p in phones]
        if not ids or len(feats) < len(ids):
            continue
        feats_list.append(feats)
        phones_list.append(ids)
        utt_ids.append(r["utt_id"])
    return cfg, feats_list, phones_list, utt_ids


@torch.no_grad()
def sequence_log_posteriors(model, feats, device):
    x = torch.from_numpy(feats).unsqueeze(0).to(device)
    logits = model(x)[0]
    return torch.log_softmax(logits, dim=1).cpu().numpy()


def make_labels(feats_list, phones_list, model=None, device="cpu"):
    out = []
    for feats, ids in zip(feats_list, phones_list):
        if model is None:
            ali = align.uniform_alignment(len(feats), len(ids))
        else:
            logp = sequence_log_posteriors(model, feats, device)
            ali = align.viterbi_alignment(logp, ids)
        out.append(align.alignment_to_frame_labels(ali, ids))
    return out


def padded_batches(feats, labels, batch_size, shuffle):
    order = list(range(len(feats)))
    if shuffle:
        np.random.shuffle(order)
    order = sorted(order, key=lambda i: len(feats[i]))
    D = feats[0].shape[1]
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        t_max = max(len(feats[i]) for i in batch)
        x = np.zeros((len(batch), t_max, D), dtype=np.float32)
        y = np.full((len(batch), t_max), -100, dtype=np.int64)
        for k, i in enumerate(batch):
            x[k, :len(feats[i])] = feats[i]
            y[k, :len(labels[i])] = labels[i]
        yield torch.from_numpy(x), torch.from_numpy(y)


def train_epoch(model, feats, labels, optimizer, batch_size, device):
    model.train()
    total, n_batches = 0.0, 0
    for xb, yb in padded_batches(feats, labels, batch_size, True):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=-100
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        n_batches += 1
    return total / max(1, n_batches)


@torch.no_grad()
def evaluate_model(model, feats, labels, device, batch_size):
    model.eval()
    correct = total_frames = 0
    loss_sum = 0.0
    for xb, yb in padded_batches(feats, labels, batch_size, False):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        mask = yb != -100
        correct += int((logits.argmax(dim=-1)[mask] == yb[mask]).sum().item())
        n = int(mask.sum().item())
        total_frames += n
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=-100
        )
        loss_sum += float(loss.item()) * n
    return correct / max(1, total_frames), loss_sum / max(1, total_frames)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", default="")
    p.add_argument("--cmudict", required=True)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--realign", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--feature-config", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cmudict = lexicon.parse_cmudict(args.cmudict)
    overrides = json.load(open(args.feature_config, encoding="utf-8")) if args.feature_config else None
    cfg, feats_list, phones_list, _ = build_features(
        args.cache, args.train, cmudict, feature_overrides=overrides
    )
    print(f"обучение: {len(feats_list)} высказываний, {sum(len(f) for f in feats_list)} кадров")

    v_feats_list, v_phones_list = [], []
    if args.val:
        _, v_feats_list, v_phones_list, _ = build_features(
            args.cache, args.val, cmudict, feature_overrides=overrides
        )

    input_dim = feats_list[0].shape[1]
    num_classes = len(lexicon.ALL_PHONES)
    model = FrameBiLSTM(
        input_dim, args.hidden_dim, args.layers, num_classes, args.dropout
    ).to(device)
    print(f"модель: arch=bilstm input={input_dim} hidden={args.hidden_dim} layers={args.layers} "
          f"classes={num_classes} input_kind={cfg.input_kind} params={count_parameters(model)} device={device}")

    os.makedirs(args.out, exist_ok=True)
    best_score = float("-inf")
    best_state = None
    for it in range(args.realign + 1):
        val_labels = None
        if v_feats_list:
            val_labels = make_labels(v_feats_list, v_phones_list, model if it > 0 else None, device)
        labels_list = make_labels(feats_list, phones_list, model if it > 0 else None, device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, feats_list, labels_list, optimizer, args.batch_size, device)
            acc, _ = evaluate_model(model, feats_list, labels_list, device, args.eval_batch_size)
            val_str = ""
            score = acc
            if v_feats_list and val_labels is not None:
                val_acc, val_loss = evaluate_model(
                    model, v_feats_list, val_labels, device, args.eval_batch_size
                )
                val_str = f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
                score = val_acc
            print(f"  iter{it} epoch{epoch}: loss={loss:.4f} acc={acc:.4f}{val_str}", flush=True)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        base = {
            "arch": "bilstm",
            "input_dim": input_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.layers,
            "num_classes": num_classes,
            "dropout": args.dropout,
            "phones": lexicon.ALL_PHONES,
            "feature_config": cfg.to_dict(),
        }
        torch.save({**base, "model_state": model.state_dict()}, os.path.join(args.out, f"iter{it}.pt"))

    if best_state is None:
        best_state = model.state_dict()
    torch.save({**base, "model_state": best_state}, os.path.join(args.out, "best.pt"))
    print(f"чекпойнты сохранены в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
