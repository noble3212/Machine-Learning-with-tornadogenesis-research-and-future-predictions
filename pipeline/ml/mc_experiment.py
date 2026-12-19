"""Phase 1E — multi-channel radar channel-ablation experiment.

Trains three SmallUNet variants on the SAME KTLX 2013-05-20 `_mc` volumes
(lowest sweep carrying all of REF/VEL/SW/ZDR/RHO, el >= 7) so the only
difference between models is the input channel set:

  refvel   : REF + VEL                    (controlled 2-channel baseline)
  refvelsw : REF + VEL + SW               (+ spectrum width)
  full     : REF + VEL + SW + ZDR + RHO   (+ dual-pol)

Validation: the completely unseen KDMX 2024-05-21 event (`_mc` build),
full 461x461 grids (pad8 -> 480), metrics = Dice/IoU/precision/recall vs
the 45 dBZ algorithmic core masks stored in the npz files.

Normalization (train-only, per channel, subsampled every 4th volume):
  REF -> z-score, NaN fill = train REF min   (Phase 1B policy)
  VEL -> z-score, NaN fill = 0 m/s           (Phase 1B policy)
  SW  -> z-score, NaN fill = 0 m/s           (no turbulence info)
  ZDR -> z-score, NaN fill = 0 dB            (neutral differential reflectivity)
  RHO -> z-score, NaN fill = train RHO min   (far below observed 0.4-1.1 range)
Documented in README (Phase 1E section).

Event-level separation: train = KTLX 2013-05-20, val = KDMX 2024-05-21
(different radars, different events; no boundary buffer needed).

Outputs (store/ml/):
  norm_stats_mc.json          per-channel train statistics
  model_mc_<tag>.pt           best checkpoint per variant
  mc_train_log_<tag>.jsonl    per-epoch metrics per variant
  mc_experiment_results.json  final comparison table

Usage:
  python mc_experiment.py [--variants refvel,refvelsw,full] [--epochs 30]
  python mc_experiment.py --stats-only
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from dataset_build import MLDIR, STAT_STRIDE  # reuse paths
from unet import SmallUNet, count_params
from train_segmenter import BCEDice, random_crop, pad8

torch.set_num_threads(min(12, os.cpu_count() or 4))

TRAIN_DIR = os.path.join(MLDIR, "volumes", "KTLX", "20130520_mc")
VAL_DIR = os.path.join(MLDIR, "volumes", "KDMX", "20240521_mc")
STATS_PATH = os.path.join(MLDIR, "norm_stats_mc.json")
RESULTS_PATH = os.path.join(MLDIR, "mc_experiment_results.json")  # seed-0 legacy
MS_RESULTS_PATH = os.path.join(MLDIR, "mc_experiment_results_ms.json")
SUMMARY_PATH = os.path.join(MLDIR, "mc_seed_summary.json")

CHANNEL_SETS = {
    "refvel": ["ref", "vel"],
    "refvelsw": ["ref", "vel", "sw"],
    "refvelzrhrho": ["ref", "vel", "zdr", "rho"],
    "full": ["ref", "vel", "sw", "zdr", "rho"],
}
# NaN fill policy (raw units, before z-scoring)
FILL = {"ref": "min", "vel": 0.0, "sw": 0.0, "zdr": 0.0, "rho": "min"}


def list_recs(d):
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        with np.load(f, allow_pickle=False) as z:
            meta = z["meta"]
            s = meta.item() if meta.size == 1 else meta
            if isinstance(s, bytes):
                s = s.decode("utf-8")
            meta = json.loads(s)
        recs.append({"file": os.path.basename(f), "path": f, **meta})
    recs.sort(key=lambda r: r["utc"])
    return recs


def compute_mc_stats(train_recs):
    """Per-channel train-only statistics (subsampled every STAT_STRIDE-th)."""
    vals = {k: [] for k in CHANNEL_SETS["full"]}
    for i, r in enumerate(train_recs):
        if i % STAT_STRIDE:
            continue
        with np.load(r["path"]) as z:
            for k in vals:
                a = z[k]
                vals[k].append(a[np.isfinite(a)])
    out = {"fill_policy": FILL, "stat_stride": STAT_STRIDE}
    for k, chunks in vals.items():
        v = np.concatenate(chunks)
        out[k] = {"mean": float(v.mean()), "std": float(v.std() or 1.0),
                  "min": float(v.min()), "max": float(v.max()),
                  "n": int(v.size)}
    return out


def normalize_mc(z, chans, stats):
    """Load npz arrays z (open) and return (C,H,W) float32 normalized stack."""
    outs = []
    for k in chans:
        a = z[k].astype(np.float64)
        s = stats[k]
        a = (a - s["mean"]) / s["std"]
        fill = FILL[k]
        bad = ~np.isfinite(z[k])
        a[bad] = (s["min"] - s["mean"]) / s["std"] if fill == "min" else fill
        outs.append(a.astype(np.float32))
    return np.stack(outs)


def load_volume(rec, chans, stats):
    with np.load(rec["path"]) as z:
        x = normalize_mc(z, chans, stats)
        m = z["mask"][None].astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(m)


def preload(recs, chans, stats):
    """Decompress + normalize all volumes once (RAM ~1-2 GB per event set).

    Keeps epochs I/O-bound-free on CPU; npz decompression of 5 channels x
    323/261 volumes otherwise dominates step time.
    """
    out = []
    for i, rec in enumerate(recs):
        x, m = load_volume(rec, chans, stats)
        out.append((x, m))
        if (i + 1) % 100 == 0:
            print(f"    preloaded {i + 1}/{len(recs)}", flush=True)
    return out


@torch.no_grad()
def evaluate(model, val_data, threshold=0.5, stride=1):
    """Full-grid metrics over preloaded (x, mask) pairs, optionally strided."""
    model.eval()
    tp = fp = fn = 0
    iou_sum = dice_sum = 0.0
    n_vol = 0
    for i, (x, m) in enumerate(val_data):
        if i % stride:
            continue
        xp = pad8(x)
        logit = model(xp[None])[0, 0]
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
    rec_ = tp / (tp + fn) if tp + fn else 0.0
    return {"iou": iou_sum / max(n_vol, 1), "dice": dice_sum / max(n_vol, 1),
            "precision": prec, "recall": rec_,
            "tp": tp, "fp": fp, "fn": fn, "n_vol": n_vol}


def train_variant(tag, seed, train_recs, val_recs, stats, args, train_data, val_data,
                  suffix=""):
    """suffix: optional tag suffix for model/log filenames so multi-event
    runs (e.g. mc_loeo.py) don't clobber the Phase 1E artifacts."""
    chans = CHANNEL_SETS[tag]
    model = SmallUNet(in_ch=len(chans))
    print(f"[{tag} s{seed}] channels={chans} params={count_params(model):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lossf = BCEDice()
    model_path = os.path.join(MLDIR, f"model_mc_{tag}{suffix}_s{seed}.pt")
    log_path = os.path.join(MLDIR, f"mc_train_log_{tag}{suffix}_s{seed}.jsonl")
    rng = np.random.default_rng(seed)
    best = {"dice": -1.0}
    patience_left = args.patience
    t_start = time.time()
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
        # per-epoch metrics on a strided subsample (speed); final eval is full
        met = evaluate(model, val_data, stride=args.val_stride)
        dt = time.time() - t0
        line = {"epoch": epoch, "train_loss": round(tot / max(nb, 1), 4),
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in met.items()},
                "val_stride": args.val_stride,
                "epoch_sec": round(dt, 1),
                "elapsed_sec": round(time.time() - t_start, 1)}
        print(f"[{tag} s{seed}] {json.dumps(line)}", flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
        if met["dice"] > best["dice"]:
            best = {"dice": met["dice"], "epoch": epoch}
            torch.save(model.state_dict(), model_path)
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[{tag} s{seed}] early stop at epoch {epoch} "
                      f"(best dice {best['dice']:.4f} @ {best['epoch']})", flush=True)
                break
    # restore best checkpoint and run FULL validation for the recorded result
    model.load_state_dict(torch.load(model_path, weights_only=True))
    full = evaluate(model, val_data, stride=1)
    print(f"[{tag} s{seed}] FULL val (all {full['n_vol']} volumes): "
          f"{json.dumps(full)}", flush=True)
    return {"tag": tag, "seed": seed, "channels": chans,
            "params": count_params(model), "best_val": best, "full_val": full}


def load_ms_results():
    if os.path.exists(MS_RESULTS_PATH):
        with open(MS_RESULTS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {"runs": {}}


def done_pairs():
    """(tag, seed) pairs already completed, from legacy seed-0 file + ms file."""
    done = set()
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, encoding="utf-8") as fh:
            for tag in json.load(fh).get("variants", {}):
                done.add((tag, 0))
    for tag, seeds in load_ms_results().get("runs", {}).items():
        for s in seeds:
            done.add((tag, int(s)))
    return done


def summarize():
    """Aggregate all seeds (legacy seed-0 + ms runs) -> mc_seed_summary.json."""
    runs = {}
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, encoding="utf-8") as fh:
            for tag, r in json.load(fh).get("variants", {}).items():
                runs.setdefault(tag, {})["0"] = r
    for tag, seeds in load_ms_results().get("runs", {}).items():
        runs.setdefault(tag, {}).update(seeds)
    out = {"per_config": {}}
    for tag, seeds in runs.items():
        per = {}
        for metric in ("dice", "iou", "precision", "recall"):
            vals = [float(r["full_val"][metric]) for r in seeds.values()]
            per[metric] = {"mean": float(np.mean(vals)),
                           "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                           "values": {s: round(v, 4) for s, v in
                                      sorted(seeds.items()) for r in [seeds[s]]
                                      for v in [r["full_val"][metric]]}}
        out["per_config"][tag] = {"n_seeds": len(seeds), **per}
    # paired differences vs the 2-channel baseline, per shared seed
    base = runs.get("refvel", {})
    diffs = {}
    for tag, seeds in runs.items():
        if tag == "refvel":
            continue
        shared = sorted(set(seeds) & set(base))
        if not shared:
            continue
        d = {m: [float(seeds[s]["full_val"][m]) - float(base[s]["full_val"][m])
                 for s in shared] for m in ("dice", "iou", "precision", "recall")}
        diffs[tag] = {"shared_seeds": shared,
                      **{m: {"mean": float(np.mean(v)),
                             "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                          for m, v in d.items()}}
    out["diff_vs_refvel"] = diffs
    with open(SUMMARY_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="refvel,refvelsw,full")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seeds", default="0",
                    help="comma-separated seeds, e.g. 0,1,2")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--val-stride", type=int, default=3,
                    help="subsample val volumes for per-epoch metrics; "
                         "final per-variant evaluation always uses all volumes")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip (tag, seed) pairs already in results files")
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--summarize", action="store_true",
                    help="aggregate all seeds -> mc_seed_summary.json and exit")
    args = ap.parse_args()

    if args.summarize:
        summarize()
        return

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    variants = [t.strip() for t in args.variants.split(",") if t.strip()]
    for t in variants:
        if t not in CHANNEL_SETS:
            raise SystemExit(f"unknown variant {t}")

    train_recs = list_recs(TRAIN_DIR)
    val_recs = list_recs(VAL_DIR)
    if not train_recs:
        raise SystemExit(f"no train volumes in {TRAIN_DIR}")
    if not val_recs:
        raise SystemExit(f"no val volumes in {VAL_DIR}")
    if args.limit_train:
        train_recs = train_recs[: args.limit_train]
    print(f"train: {len(train_recs)} KTLX 20130520_mc | val: {len(val_recs)} "
          f"KDMX 20240521_mc | seeds {seeds}", flush=True)

    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, encoding="utf-8") as fh:
            stats = json.load(fh)
        print(f"loaded existing {STATS_PATH}", flush=True)
    else:
        stats = compute_mc_stats(train_recs)
        with open(STATS_PATH, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=1)
        print(f"wrote {STATS_PATH}", flush=True)
    if args.stats_only:
        print(json.dumps({k: stats[k] for k in CHANNEL_SETS["full"]}, indent=1))
        return

    results = load_ms_results()
    done = done_pairs() if args.skip_done else set()

    # variants outer, seeds inner: preload each channel set once, free after
    for tag in variants:
        todo = [(s) for s in seeds if (tag, s) not in done]
        if not todo:
            print(f"[{tag}] all requested seeds already done; skipping", flush=True)
            continue
        train_data = preload(train_recs, CHANNEL_SETS[tag], stats)
        val_data = preload(val_recs, CHANNEL_SETS[tag], stats)
        for seed in todo:
            torch.manual_seed(seed)
            r = train_variant(tag, seed, train_recs, val_recs, stats, args,
                              train_data, val_data)
            results["runs"].setdefault(tag, {})[str(seed)] = r
            with open(MS_RESULTS_PATH, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=1)
            fv = r["full_val"]
            print(f"[{tag} s{seed}] done: dice {fv['dice']:.4f} iou {fv['iou']:.4f} "
                  f"P {fv['precision']:.4f} R {fv['recall']:.4f}", flush=True)
        del train_data, val_data

    print("\n=== multi-seed summary ===")
    summarize()


if __name__ == "__main__":
    main()