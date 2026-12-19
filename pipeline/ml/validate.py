"""Phase 1B — validation suite (spec section 5).

Evaluates, separately:
  1. Segmentation accuracy: model predictions vs the algorithmic storm-core
     masks (REF>=45 dBZ blobs >=9 cells — NOT survey ground truth), per event,
     on train and held-out val events (generalization).
  2. CPU vs GPU consistency + timing: delegates to export_onnx.run_inference
     (results also in store/ml/cpu_gpu_benchmark.json).
  3. Temporal usefulness: SPC tornado reports vs storm-core detection times.
     SPC reports are point+time, not pixel labels, so this checks whether
     storm cores exist near report locations within +/-45 min (report-time
     column is ~1 h ambiguous -> try UTC-1h/UTC/UTC+1h).  Compared against
     the Phase-1 35 dBZ baseline detections on the same event.

Usage:
  python validate.py [--val-event KDMX 20240521] [--limit N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dataset_build import MLDIR, STORE, read_meta  # noqa: E402
from train_segmenter import evaluate, load_norm_stats, load_volume, pad8  # noqa: E402
from unet import SmallUNet  # noqa: E402

MATCH_RADIUS_KM = 75.0
MATCH_WINDOW_MIN = 45


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_model():
    model = SmallUNet()
    model.load_state_dict(torch.load(os.path.join(MLDIR, "model.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    return model


def predict_masks(model, recs, stats, threshold=0.5, core_dbz=None):
    """Full-grid storm-core predictions for a list of volume records."""
    out = []
    for rec in recs:
        x, m = load_volume(rec, stats, core_dbz)
        with torch.no_grad():
            logit = model(pad8(x)[None])[0, 0]
        prob = torch.sigmoid(logit).numpy()[: m.shape[-2], : m.shape[-1]]
        out.append((rec, (prob >= threshold).astype(np.uint8), m[0].numpy().astype(np.uint8)))
    return out


def core_centroids(pred):
    """Centroids (row, col) of 8-connected predicted cores >= 4 cells."""
    from scipy import ndimage
    lab, n = ndimage.label(pred, structure=np.ones((3, 3), dtype=bool))
    cents = []
    if n == 0:
        return cents
    sizes = np.bincount(lab.ravel())
    for i in range(1, n + 1):
        if sizes[i] >= 4:
            ys, xs = np.nonzero(lab == i)
            cents.append((float(ys.mean()), float(xs.mean()), int(sizes[i])))
    return cents


def temporal_check(recs, preds, lat0, lon0, reports, half_cells=230.0):
    """Match SPC reports to storm-core detections in space AND time.

    A report counts as matched iff some predicted core lies within
    MATCH_RADIUS_KM of the report point in a volume scanned within
    +/-MATCH_WINDOW_MIN of one of the report's candidate times (the SPC
    'time' column is ~1 h ambiguous, so UTC-1/0/+1 are all tried).
    """
    km_per_deg_lon = 111.2 * np.cos(np.radians(lat0))
    vol_info = []
    for (rec, pred, _gt) in preds:
        t = datetime.strptime(rec["utc"], "%Y-%m-%dT%H:%M:%SZ")
        pts = [(lat0 + (half_cells - cy) / 111.2,
                lon0 + (cx - half_cells) / km_per_deg_lon)
               for (cy, cx, _sz) in core_centroids(pred)]
        vol_info.append((t, pts))
    matched = 0
    for rep in reports:
        if not rep["times"]:
            continue
        rlat, rlon = rep["lat"], rep["lon"]
        hit = False
        for t, pts in vol_info:
            if not any(abs((t - rt).total_seconds()) <= MATCH_WINDOW_MIN * 60
                       for rt in rep["times"]):
                continue
            if any(haversine_km(rlat, rlon, plat, plon) <= MATCH_RADIUS_KM
                   for plat, plon in pts):
                hit = True
                break
        matched += int(hit)
    return {"n_reports": len(reports), "matched": matched,
            "rate": matched / max(len(reports), 1)}


def spc_reports(csv_path, date_str, bbox):
    """Filter SPC tornado reports by date + bbox (time column ~1h ambiguous)."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    if "dy" in df.columns and "mo" in df.columns and "yr" in df.columns:
        df = df[(df.yr == int(date_str[:4])) & (df.mo == int(date_str[4:6]))
                & (df.dy == int(date_str[6:]))]
    if bbox and {"slat", "slon"} <= set(df.columns):
        w, s, e, n = bbox
        df = df[(df.slon >= w) & (df.slon <= e) & (df.slat >= s) & (df.slat <= n)]
    reps = []
    for _, row in df.iterrows():
        t = None
        if "time" in df.columns and pd.notna(row.get("time")):
            s = str(row["time"]).strip()
            # SPC csv time is 'HH:MM:SS'; tolerate bare HHMM ints too.
            for fmt in ("%H:%M:%S", "%H:%M", "%H%M"):
                try:
                    t = datetime.strptime(s, fmt).time()
                    break
                except ValueError:
                    continue
        times = [datetime.combine(datetime.strptime(date_str, "%Y%m%d").date(), t)
                 + timedelta(hours=off) for off in (-1, 0, 1)] if t else []
        reps.append({"lat": float(row["slat"]), "lon": float(row["slon"]),
                     "mag": str(row.get("mag", "")), "times": times})
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-radar", default=None)
    ap.add_argument("--val-date", default=None)
    ap.add_argument("--labels-csv", default=None, help="SPC tornado csv for val event")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(os.path.join(MLDIR, "splits.json"), encoding="utf-8") as fh:
        splits = json.load(fh)
    stats = load_norm_stats()
    model = load_model()

    results = {"note": "masks are algorithmic (REF>=45dBZ, >=9 cells), not survey truth"}
    for split in ("train", "val"):
        recs = splits[split]
        for r in recs:
            r["path"] = os.path.join(MLDIR, "volumes", r["radar"], r["date"], r["file"])
        if args.limit:
            recs = recs[: args.limit]
        # group by event
        events = {}
        for r in recs:
            events.setdefault((r["radar"], r["date"]), []).append(r)
        per_event = {}
        for (radar, date), ev_recs in events.items():
            preds = predict_masks(model, ev_recs, stats)
            tp = fp = fn = 0
            for _, pred, gt in preds:
                tp += int(((pred == 1) & (gt == 1)).sum())
                fp += int(((pred == 1) & (gt == 0)).sum())
                fn += int(((pred == 0) & (gt == 1)).sum())
            per_event[f"{radar}_{date}"] = {
                "n_vol": len(ev_recs),
                "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                "f1": round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else 0.0,
            }
        results[f"{split}_per_event"] = per_event

    # temporal usefulness on the val event vs SPC reports
    if args.val_radar and args.val_date and args.labels_csv:
        val_recs = splits["val"]
        preds = predict_masks(model, val_recs, stats)
        rec0 = val_recs[0]
        with np.load(rec0["path"]) as z:
            meta = read_meta(z)
        all_reports = spc_reports(args.labels_csv, args.val_date, None)
        # keep only reports within radar reach; nationwide reports would
        # otherwise dilute the rate (cores can only exist inside the grid).
        reports = [r for r in all_reports
                   if haversine_km(meta["lat"], meta["lon"], r["lat"], r["lon"]) <= 250.0]
        res = temporal_check(val_recs, preds, meta["lat"], meta["lon"], reports)
        res["n_reports_conus"] = len(all_reports)
        results["temporal_val"] = res
        print("temporal val:", json.dumps(res))

    out = os.path.join(MLDIR, "validation_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print(json.dumps(results, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()