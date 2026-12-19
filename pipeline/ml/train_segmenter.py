"""Phase 1B — train the storm-core U-Net (CPU, small batches, event splits).

Spec compliance:
  * inputs  : REF + VEL grids from store/ml/volumes/**.npz (dataset_build.py)
  * norm    : train-split statistics only (store/ml/norm_stats.json)
  * splits  : event-level (splits.json); adjacent scans buffered at boundary
  * model   : SmallUNet base 16 (unet.py)
  * loss    : BCEWithLogits + Dice
  * optim   : AdamW
  * metrics : IoU, Dice, precision, recall on the held-out event each epoch
  * early stopping on val Dice; best checkpoint -> store/ml/model.pt

Training uses random 256x256 crops (both channels + mask) for speed on CPU;
validation runs full 461x461 grids (padded to 464x464, divisible by 8).

Usage:
  python train_segmenter.py [--epochs 30] [--batch 4] [--crop 256]
                            [--lr 1e-3] [--patience 6] [--limit-train N]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from dataset_build import MLDIR, STORE  # reuse paths
from unet import SmallUNet, count_params

torch.set_num_threads(min(12, os.cpu_count() or 4))


# ----------------------------------------------------------------- data utils
def load_norm_stats():
    with open(os.path.join(MLDIR, "norm_stats.json"), encoding="utf-8") as fh:
        return json.load(fh)


def normalize(ref, vel, stats):
    """Z-score with train stats; deterministic missing fills (documented)."""
    ref = (ref - stats["ref_mean"]) / stats["ref_std"]
    vel = (vel - stats["vel_mean"]) / stats["vel_std"]
    ref_nan = ~np.isfinite(ref)
    vel_nan = ~np.isfinite(vel)
    ref[ref_nan] = (stats["ref_min"] - stats["ref_mean"]) / stats["ref_std"]
    vel[vel_nan] = 0.0
    return np.stack([ref, vel]).astype(np.float32)


def core_mask(ref, core_dbz, min_cells=9):
    """Parameterized storm-core label (same rule as dataset_build.storm_core_mask).

    npz files store raw dBZ, so masks can be regenerated at any threshold
    without re-parsing radar (Phase 1C sensitivity analysis).
    """
    from scipy import ndimage
    base = np.isfinite(ref) & (ref >= core_dbz)
    if not base.any():
        return np.zeros(ref.shape, dtype=np.uint8)
    lab, n = ndimage.label(base, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros(ref.shape, dtype=np.uint8)
    sizes = np.bincount(lab.ravel())
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes[1:] >= min_cells
    return keep[lab].astype(np.uint8)


def load_volume(rec, stats, core_dbz=None):
    with np.load(rec["path"]) as z:
        ref, vel, mask = z["ref"], z["vel"], z["mask"]
    if core_dbz is not None and core_dbz != 45.0:
        mask = core_mask(ref, core_dbz)
    x = normalize(ref, vel, stats)
    return torch.from_numpy(x), torch.from_numpy(mask[None].astype(np.float32))


def random_crop(x, m, size, rng):
    h, w = x.shape[-2:]
    y0 = rng.integers(0, h - size + 1)
    x0 = rng.integers(0, w - size + 1)
    return x[..., y0:y0 + size, x0:x0 + size], m[..., y0:y0 + size, x0:x0 + size]


def pad8(x):
    """Pad H,W up to a multiple of 32 (461 -> 480) with zeros.

    The U-Net has 6 pooling stages, so inputs must be divisible by 2^5 = 32
    (464 is NOT: 464/32 = 14.5; odd intermediates break skip concatenation).
    Name kept as pad8 for backward compatibility with validate/export code.
    """
    h, w = x.shape[-2:]  # works for (C,H,W) and (N,C,H,W)
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph))
    return x


# --------------------------------------------------------------------- loss
class BCEDice(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        bce = self.bce(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(2, 3))
        dice = 1.0 - ((2.0 * inter + 1.0) / (p.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1.0)).mean()
        return bce + dice


# ----------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, val_recs, stats, threshold=0.5, core_dbz=None):
    """Full-grid metrics on the held-out event: IoU, Dice, precision, recall."""
    model.eval()
    tp = fp = fn = 0
    iou_sum = dice_sum = 0.0
    n_vol = 0
    for rec in val_recs:
        x, m = load_volume(rec, stats, core_dbz)
        x = pad8(x)
        logit = model(x[None])[0, 0]
        prob = torch.sigmoid(logit).numpy()[: m.shape[-2], : m.shape[-1]]
        pred = (prob >= threshold).astype(np.uint8)
        gt = m[0].numpy().astype(np.uint8)
        tp += int(((pred == 1) & (gt == 1)).sum())
        fp += int(((pred == 1) & (gt == 0)).sum())
        fn += int(((pred == 0) & (gt == 1)).sum())
        inter = int(((pred == 1) & (gt == 1)).sum())
        union = int(((pred == 1) | (gt == 1)).sum())
        if union:
            iou_sum += inter / union
        if pred.sum() + gt.sum():
            dice_sum += 2 * inter / (pred.sum() + gt.sum())
        n_vol += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "iou": iou_sum / max(n_vol, 1),
        "dice": dice_sum / max(n_vol, 1),
        "precision": prec,
        "recall": rec,
        "tp": tp, "fp": fp, "fn": fn, "n_vol": n_vol,
    }


# ------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--core-dbz", type=float, default=None,
                    help="override storm-core label threshold (Phase 1C sensitivity)")
    ap.add_argument("--tag", default=None,
                    help="suffix for model/log filenames (e.g. dbz40 -> model_dbz40.pt)")
    args = ap.parse_args()

    sfx = ("_" + args.tag) if args.tag else ""
    model_path = os.path.join(MLDIR, f"model{sfx}.pt")
    log_path = os.path.join(MLDIR, f"train_log{sfx}.jsonl")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    with open(os.path.join(MLDIR, "splits.json"), encoding="utf-8") as fh:
        splits = json.load(fh)
    # resolve paths (manifest stores radar/date + basename)
    for recs in splits.values():
        for r in recs:
            r["path"] = os.path.join(MLDIR, "volumes", r["radar"], r["date"], r["file"])
            if not os.path.exists(r["path"]):
                raise FileNotFoundError(r["path"])
    train_recs = splits["train"]
    val_recs = splits["val"]
    if args.limit_train:
        train_recs = train_recs[: args.limit_train]
    print(f"train: {len(train_recs)} volumes | val: {len(val_recs)} volumes")
    train_events = sorted({(r["radar"], r["date"]) for r in train_recs})
    val_events = sorted({(r["radar"], r["date"]) for r in val_recs})
    print(f"train events: {train_events}  val events: {val_events}")

    stats = load_norm_stats()

    model = SmallUNet()
    print(f"model params: {count_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lossf = BCEDice()

    os.makedirs(MLDIR, exist_ok=True)
    best = {"dice": -1.0}
    patience_left = args.patience
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        # shuffle volume order each epoch (mixes events, spec requirement)
        order = rng.permutation(len(train_recs))
        tot, nb = 0.0, 0
        t0 = time.time()
        for i in order:
            rec = train_recs[int(i)]
            xs, ms = [], []
            for _ in range(args.batch):
                x, m = load_volume(rec, stats, args.core_dbz)  # may repeat in-batch
                x, m = random_crop(x, m, args.crop, rng)
                xs.append(x)
                ms.append(m)
            xb = torch.stack(xs)
            mb = torch.stack(ms)
            opt.zero_grad()
            loss = lossf(model(xb), mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        train_loss = tot / max(nb, 1)
        met = evaluate(model, val_recs, stats, core_dbz=args.core_dbz)
        dt = time.time() - t0
        line = {"epoch": epoch, "train_loss": round(train_loss, 4),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in met.items()},
                "epoch_sec": round(dt, 1), "elapsed_sec": round(time.time() - t_start, 1)}
        print(json.dumps(line), flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
        if met["dice"] > best["dice"]:
            best = {"dice": met["dice"], "epoch": epoch}
            torch.save(model.state_dict(), model_path)
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early stop at epoch {epoch} (best dice {best['dice']:.4f} @ {best['epoch']})")
                break

    print(f"done. best val dice {best['dice']:.4f} (epoch {best.get('epoch')}); "
          f"model -> {model_path}")


if __name__ == "__main__":
    main()