"""GPU retraining of the winning refvelzrhrho segmenter (RX 6950 XT via
torch-directml), faithful port of the mc_experiment.py protocol.

Runs in the isolated Python 3.11 venv (store/venv311):
  store\venv311\Scripts\python.exe ml\gpu_train_segmenter.py --device dml0 --seed 0

Protocol (identical to the CPU multi-seed runs that produced the baseline
Dice 0.8452 +/- 0.0063 on held-out KDMX 2024-05-21):
  train = KTLX 2013-05-20 `_mc` (323 vols), val = KDMX 2024-05-21 `_mc` (261 vols)
  channels = REF+VEL+ZDR+RHO, stats from norm_stats_mc.json (train-only)
  SmallUNet(base=16), AdamW lr 1e-3, grad-clip 1.0, BCEDice loss
  batch 4, random crop 256, epochs 30, patience 6, per-epoch val stride 3,
  best checkpoint by val Dice, FULL validation (all 261 volumes) at end.

DML notes:
  - `--loss auto` (default) smoke-tests the original BCEDice
    (nn.BCEWithLogitsLoss) on the target device first. If its backward
    triggers the known aten::log_sigmoid DML limitation, it falls back to
    `BCEManualDice` (identical math, manual sigmoid+log with clamping) and
    records the deviation in the log. `--loss bcedice|dmlsafe` forces one.
  - Volumes are preloaded straight to the target device (train ~1.4 GB,
    val ~1.3 GB incl. masks; fine on 16 GB). Val volumes are pre-padded
    461 -> 480 (zero pad, same as pad8) so the eval loop needs no DML pad op.
  - Model is constructed on CPU (same init RNG as CPU runs) then moved.

Outputs (store/ml/):
  model_mc_refvelzrhrho_gpu_s{seed}.pt
  mc_train_log_refvelzrhrho_gpu_s{seed}.jsonl
  gpu_train_results.json   merged results across devices/seeds

Usage:
  store\venv311\Scripts\python.exe ml\gpu_train_segmenter.py \
      [--device dml0|dml1|cpu] [--seed 0] [--smoke 2] [--epochs 30]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from mc_experiment import (  # noqa: E402
    CHANNEL_SETS, TRAIN_DIR, VAL_DIR, STATS_PATH, MLDIR,
    list_recs, preload, load_volume,
)
from unet import SmallUNet, count_params  # noqa: E402
from train_segmenter import BCEDice, random_crop  # noqa: E402

TAG = "refvelzrhrho"
RESULTS_PATH = os.path.join(MLDIR, "gpu_train_results.json")


class BCEManualDice(nn.Module):
    """BCEDice with BCE computed manually (sigmoid + clamped log).

    Numerically identical intent to nn.BCEWithLogitsLoss but avoids
    aten::log_sigmoid, which torch-directml does not implement (it falls
    back to CPU and the autograd engine then asserts on device index).
    """

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        pc = torch.clamp(p, 1e-7, 1.0 - 1e-7)
        bce = -(target * torch.log(pc)
                + (1.0 - target) * torch.log(1.0 - pc)).mean()
        inter = (p * target).sum(dim=(2, 3))
        dice = 1.0 - ((2.0 * inter + 1.0)
                      / (p.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1.0)).mean()
        return bce + dice


def make_device(name):
    if name == "cpu":
        torch.set_num_threads(min(12, os.cpu_count() or 4))
        return torch.device("cpu")
    import torch_directml  # noqa: E402
    return torch_directml.device(int(name.replace("dml", "")))


def pad32_cpu(x):
    """Zero-pad H,W to a multiple of 32 on CPU tensors (same as pad8)."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph))
    return x


@torch.no_grad()
def evaluate_gpu(model, val_data, threshold=0.5, stride=1):
    """Full-grid metrics on preloaded, PRE-PADDED (x, mask) device tensors."""
    model.eval()
    tp = fp = fn = 0
    iou_sum = dice_sum = 0.0
    n_vol = 0
    for i, (x, m) in enumerate(val_data):
        if i % stride:
            continue
        logit = model(x[None])[0, 0]
        prob = torch.sigmoid(logit).cpu().numpy()[: m.shape[-2], : m.shape[-1]]
        pred = (prob >= threshold).astype(np.uint8)
        gt = m[0].cpu().numpy().astype(np.uint8)
        inter = int(((pred == 1) & (gt == 1)).sum())
        tp += inter
        fp += int(((pred == 1) & (gt == 0)).sum())
        fn += int(((pred == 0) & (gt == 1)).sum())
        union = int(((pred == 1) | (gt == 1)).sum())
        if union:
            iou_sum += inter / union
        if pred.sum() + gt.sum():
            dice_sum += 2 * inter / (pred.sum() + gt.sum())
        n_vol += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec_ = tp / (tp + fn) if tp + fn else 0.0
    return {"iou": iou_sum / max(n_vol, 1), "dice": dice_sum / max(n_vol, 1),
            "precision": prec, "recall": rec_,
            "tp": tp, "fp": fp, "fn": fn, "n_vol": n_vol}


def smoke_test(device, loss_name, train_data):
    """Run a few real training steps; return (ok, resolved_loss_name)."""
    model = SmallUNet(in_ch=len(CHANNEL_SETS[TAG]))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(999)
    lossf = BCEDice() if loss_name == "bcedice" else BCEManualDice()
    try:
        for _ in range(2):
            xs, ms = [], []
            for _ in range(4):
                x, m = train_data[int(rng.integers(len(train_data)))]
                x, m = random_crop(x, m, 256, rng)
                xs.append(x)
                ms.append(m)
            xb, mb = torch.stack(xs), torch.stack(ms)
            opt.zero_grad()
            loss = lossf(model(xb), mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            v = float(loss)
            if not np.isfinite(v):
                raise FloatingPointError(f"non-finite loss {v}")
        return True, loss_name
    except Exception as e:  # noqa: BLE001
        print(f"[smoke] {loss_name} failed on {device}: {type(e).__name__}: {e}",
              flush=True)
        return False, loss_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="dml0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--val-stride", type=int, default=3)
    ap.add_argument("--loss", default="auto",
                    choices=["auto", "bcedice", "dmlsafe"])
    ap.add_argument("--smoke", type=int, default=0,
                    help="run N smoke steps and exit (0 = full run)")
    ap.add_argument("--eval-only", action="store_true",
                    help="load existing best checkpoint and run FULL eval only")
    args = ap.parse_args()

    def load_state(path):
        """DML-saved state dicts store device tensors via numpy rebuild,
        which weights_only=True rejects; our own checkpoints are trusted."""
        try:
            return torch.load(path, weights_only=True)
        except Exception:  # noqa: BLE001
            return torch.load(path, weights_only=False)


    device = make_device(args.device)
    print(f"[gpu-train] device={args.device} seed={args.seed} "
          f"epochs={args.epochs} lr={args.lr}", flush=True)

    train_recs = list_recs(TRAIN_DIR)
    val_recs = list_recs(VAL_DIR)
    if not train_recs or not val_recs:
        raise SystemExit("missing _mc volumes")
    with open(STATS_PATH, encoding="utf-8") as fh:
        stats = json.load(fh)
    chans = CHANNEL_SETS[TAG]
    print(f"[gpu-train] channels={chans} train={len(train_recs)} "
          f"val={len(val_recs)}", flush=True)

    # preload to CPU-normalized form, then move to device (val pre-padded)
    print("[gpu-train] preloading...", flush=True)
    train_data, val_data = [], []
    for i, rec in enumerate(train_recs):
        x, m = load_volume(rec, chans, stats)
        train_data.append((x.to(device), m.to(device)))
        if (i + 1) % 100 == 0:
            print(f"  train {i + 1}/{len(train_recs)}", flush=True)
    for i, rec in enumerate(val_recs):
        x, m = load_volume(rec, chans, stats)
        x = pad32_cpu(x)
        val_data.append((x.to(device), m.to(device)))
        if (i + 1) % 100 == 0:
            print(f"  val {i + 1}/{len(val_recs)}", flush=True)
    print("[gpu-train] preload done", flush=True)

    loss_name = args.loss
    if args.smoke:
        ok, resolved = smoke_test(device, "bcedice" if args.loss == "auto"
                                  else args.loss, train_data)
        print(f"[smoke] ok={ok} loss={resolved}", flush=True)
        if not ok:
            ok2, resolved2 = smoke_test(device, "dmlsafe", train_data)
            print(f"[smoke] dmlsafe ok={ok2}", flush=True)
        return
    if args.loss == "auto":
        ok, _ = smoke_test(device, "bcedice", train_data)
        loss_name = "bcedice" if ok else "dmlsafe"
        print(f"[gpu-train] resolved loss = {loss_name}", flush=True)
    lossf = BCEDice() if loss_name == "bcedice" else BCEManualDice()

    torch.manual_seed(args.seed)
    model = SmallUNet(in_ch=len(chans))
    model = model.to(device)
    print(f"[gpu-train] params={count_params(model):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model_path = os.path.join(MLDIR, f"model_mc_{TAG}_gpu_s{args.seed}.pt")
    log_path = os.path.join(MLDIR, f"mc_train_log_{TAG}_gpu_s{args.seed}.jsonl")
    if not args.eval_only:
        open(log_path, "w").close()

    rng = np.random.default_rng(args.seed)
    best = {"dice": -1.0}
    patience_left = args.patience
    t_start = time.time()
    if args.eval_only:
        model.load_state_dict(load_state(model_path))
        full = evaluate_gpu(model, val_data, stride=1)
        print(f"[gpu-train] FULL val (all {full['n_vol']} volumes): "
              f"{json.dumps(full)}", flush=True)
        # recover best-val info from the training log if present
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8") as fh:
                lines = [json.loads(l) for l in fh if l.strip()]
            if lines:
                b = max(lines, key=lambda r: r["dice"])
                best = {"dice": b["dice"], "epoch": b["epoch"],
                        "note": "recovered from training log (stride-3 val)"}
        result = {"device": args.device, "seed": args.seed, "tag": TAG,
                  "channels": chans, "params": count_params(model),
                  "loss": "bcedice", "lr": args.lr, "epochs": args.epochs,
                  "best_val": best, "full_val": full,
                  "elapsed_sec": round(time.time() - t_start, 1),
                  "note": "eval-only on existing checkpoint"}
        out = {}
        if os.path.exists(RESULTS_PATH):
            with open(RESULTS_PATH, encoding="utf-8") as fh:
                out = json.load(fh)
        out.setdefault("runs", {})[f"{args.device}_s{args.seed}"] = result
        with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(f"[gpu-train] wrote {RESULTS_PATH}", flush=True)
        return
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        t0 = time.time()
        for _ in range(len(train_recs)):
            xs, ms = [], []
            for _ in range(args.batch):
                x, m = train_data[int(rng.integers(len(train_data)))]
                x, m = random_crop(x, m, args.crop, rng)
                xs.append(x)
                ms.append(m)
            xb, mb = torch.stack(xs), torch.stack(ms)
            opt.zero_grad()
            loss = lossf(model(xb), mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        met = evaluate_gpu(model, val_data, stride=args.val_stride)
        dt = time.time() - t0
        line = {"epoch": epoch, "train_loss": round(tot / max(nb, 1), 4),
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in met.items()},
                "val_stride": args.val_stride,
                "epoch_sec": round(dt, 1),
                "elapsed_sec": round(time.time() - t_start, 1)}
        print(f"[gpu-train {args.device} s{args.seed}] {json.dumps(line)}",
              flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
        if met["dice"] > best["dice"]:
            best = {"dice": met["dice"], "epoch": epoch}
            torch.save(model.state_dict(), model_path)
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[gpu-train] early stop at epoch {epoch} "
                      f"(best dice {best['dice']:.4f} @ {best['epoch']})",
                      flush=True)
                break

    model.load_state_dict(load_state(model_path))
    full = evaluate_gpu(model, val_data, stride=1)
    print(f"[gpu-train] FULL val (all {full['n_vol']} volumes): "
          f"{json.dumps(full)}", flush=True)

    result = {"device": args.device, "seed": args.seed, "tag": TAG,
              "channels": chans, "params": count_params(model),
              "loss": loss_name, "lr": args.lr, "epochs": args.epochs,
              "best_val": best, "full_val": full,
              "elapsed_sec": round(time.time() - t_start, 1)}
    out = {}
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, encoding="utf-8") as fh:
            out = json.load(fh)
    out.setdefault("runs", {})[f"{args.device}_s{args.seed}"] = result
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"[gpu-train] wrote {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()