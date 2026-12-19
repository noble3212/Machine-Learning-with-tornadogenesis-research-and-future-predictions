"""Phase 1C — label-threshold sensitivity (40 / 45 / 50 dBZ).

Question: are the Phase-1B results robust to the storm-core LABEL rule?
The 45 dBZ / >=9-cell mask is an algorithmic choice, not survey truth.

Design (each threshold gets its own trained model — the fair test):
  * model_dbz40.pt / model.pt (45) / model_dbz50.pt, same hyperparameters.
  * Per-threshold held-out-event metrics vs that threshold's own labels
    (Dice, IoU, precision, recall).
  * Cross-evaluation: the 45-dBZ model scored against 40/45/50 labels shows
    how much apparent skill is label-geometry rather than storm structure.
  * Label agreement: pairwise GT-mask IoU between thresholds (val event).
  * Core counts + coverage per threshold.
  * Detection stability: per-volume core-count time series; mean |delta|
    between consecutive scans and lag-1 autocorrelation (GT and predicted).

Outputs store/ml/threshold_sensitivity.json.

Usage: python threshold_sensitivity.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from dataset_build import MLDIR
from train_segmenter import load_norm_stats
from validate import load_model, predict_masks

THRESHOLDS = [
    ("40", "model_dbz40.pt", 40.0),
    ("45", "model.pt", 45.0),
    ("50", "model_dbz50.pt", 50.0),
]


def mask_metrics(pred, gt):
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    inter = tp
    union = int(((pred == 1) | (gt == 1)).sum())
    return tp, fp, fn, inter, union


def core_counts(mask):
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    return n


def stability(counts):
    """Mean |delta| between consecutive scans + lag-1 autocorrelation."""
    c = np.asarray(counts, dtype=float)
    if len(c) < 3:
        return {"mean_abs_delta": None, "lag1_autocorr": None}
    d = np.abs(np.diff(c))
    x = c - c.mean()
    denom = float((x * x).sum())
    ac = float((x[:-1] * x[1:]).sum() / denom) if denom > 0 else None
    return {"mean_abs_delta": round(float(d.mean()), 3),
            "lag1_autocorr": round(ac, 3) if ac is not None else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(os.path.join(MLDIR, "splits.json"), encoding="utf-8") as fh:
        splits = json.load(fh)
    val_recs = splits["val"]
    for r in val_recs:
        r["path"] = os.path.join(MLDIR, "volumes", r["radar"], r["date"], r["file"])
    if args.limit:
        val_recs = val_recs[: args.limit]
    stats = load_norm_stats()

    out = {"note": "labels are algorithmic (REF>=X dBZ blobs >=9 cells), "
                   "not survey truth; each threshold evaluated against its own model"}
    gts = {}       # dbz -> list of gt masks
    preds = {}     # dbz -> list of predicted masks (own model)
    pred45 = {}    # cross-eval: 45 model preds vs other labels

    for tag, fname, dbz in THRESHOLDS:
        path = os.path.join(MLDIR, fname)
        if not os.path.exists(path):
            out[tag] = {"status": f"missing {fname}"}
            continue
        model = load_model_from(path)
        ps = predict_masks(model, val_recs, stats, core_dbz=dbz)
        preds[tag] = [p for (_r, p, _g) in ps]
        gts[tag] = [g for (_r, _p, g) in ps]
        tp = fp = fn = inter_tot = union_tot = 0
        iou_sum = dice_sum = n_vol = 0
        gt_counts, pred_counts = [], []
        for p, g in zip(preds[tag], gts[tag]):
            tp_, fp_, fn_, i_, u_ = mask_metrics(p, g)
            tp += tp_; fp += fp_; fn += fn_
            iou_sum += (i_ / u_) if u_ else 0.0
            dice_sum += (2 * i_ / (p.sum() + g.sum())) if (p.sum() + g.sum()) else 0.0
            n_vol += 1
            gt_counts.append(core_counts(g))
            pred_counts.append(core_counts(p))
        out[tag] = {
            "dbz": dbz, "model": fname, "n_vol": n_vol,
            "dice": round(dice_sum / max(n_vol, 1), 4),
            "iou": round(iou_sum / max(n_vol, 1), 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "gt_core_total": int(sum(gt_counts)),
            "pred_core_total": int(sum(pred_counts)),
            "gt_coverage_frac": round(float(np.mean([g.mean() for g in gts[tag]])), 5),
            "gt_count_stability": stability(gt_counts),
            "pred_count_stability": stability(pred_counts),
        }
        del model

    # cross-evaluation: 45 model vs all label sets
    if "45" in preds:
        cross = {}
        for tag in gts:
            tp = fp = fn = 0
            iou_sum = 0.0
            for p, g in zip(preds["45"], gts[tag]):
                tp_, fp_, fn_, i_, u_ = mask_metrics(p, g)
                tp += tp_; fp += fp_; fn += fn_
                iou_sum += (i_ / u_) if u_ else 0.0
            cross[f"vs_label_{tag}"] = {
                "dice_proxy": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
                "iou": round(iou_sum / max(len(gts[tag]), 1), 4),
            }
        out["cross_eval_45model"] = cross

    # label-vs-label agreement (GT masks)
    agree = {}
    tags = [t for t, _f, _d in THRESHOLDS if t in gts]
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a, b = tags[i], tags[j]
            iou_sum = 0.0
            for ga, gb in zip(gts[a], gts[b]):
                u = int(((ga == 1) | (gb == 1)).sum())
                inter = int(((ga == 1) & (gb == 1)).sum())
                iou_sum += (inter / u) if u else 1.0
            agree[f"{a}v{b}"] = round(iou_sum / max(len(gts[a]), 1), 4)
    out["label_agreement_iou"] = agree

    path = os.path.join(MLDIR, "threshold_sensitivity.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    print(f"wrote {path}")


def load_model_from(path):
    from unet import SmallUNet
    m = SmallUNet()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval()
    return m


if __name__ == "__main__":
    main()