"""Phase 1D upgrade: compare greedy-centroid vs Hungarian+IoU+split/merge tracking.

Runs BOTH trackers over the identical saved predictions from the full 2024-05-21
KDMX event (store/ml/preds_val_20240521.npz — no GPU inference needed) and
reports the fragmentation/motion statistics side by side.

Also saves the new tracker's per-track geometry (scan-indexed centroids) to
store/ml/tracks_hungarian_20240521.npz for the viewer / Phase-2 features.

Usage: python track_compare.py [--out store/ml/tracking_comparison.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tracking  # noqa: E402
from full_event_gpu import track as track_greedy  # noqa: E402  (baseline, exact)

MLDIR = os.path.join(HERE, "..", "store", "ml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(MLDIR, "tracking_comparison.json"))
    args = ap.parse_args()

    d = np.load(os.path.join(MLDIR, "preds_val_20240521.npz"))
    preds = [d["preds"][i] for i in range(len(d["preds"]))]
    utcs = [datetime.fromisoformat(str(u)) for u in d["utc"]]
    print(f"loaded {len(preds)} volumes, {int(d['core_counts'].sum())} cores "
          f"(greedy-baseline count from full_event_results.json)")

    t0 = time.time()
    greedy = track_greedy(preds, utcs)
    t_greedy = time.time() - t0
    print(f"greedy baseline done in {t_greedy:.1f}s")

    t0 = time.time()
    hung = tracking.track_hungarian(preds, utcs, return_geometry=True)
    t_hung = time.time() - t0
    print(f"hungarian tracker done in {t_hung:.1f}s")

    # save track geometry (scan-indexed) for the viewer / Phase-2 features
    geom = hung.pop("geometry")
    flat = [p for g in geom for xy in g["pts"] for p in xy]
    np.savez_compressed(
        os.path.join(MLDIR, "tracks_hungarian_20240521.npz"),
        births=np.array([g["birth"] for g in geom], dtype=np.int32),
        lasts=np.array([g["last"] for g in geom], dtype=np.int32),
        pts=np.array(flat, dtype=np.float32),       # flat [x0,y0,x1,y1,...] per track
        lens=np.array([len(g["pts"]) for g in geom], dtype=np.int32),
        offsets=np.concatenate([[0], np.cumsum(
            [len(g["pts"]) for g in geom])]).astype(np.int64),
        utc=np.array([u.isoformat() for u in utcs]))

    def pick(r, keys):
        return {k: r.get(k) for k in keys}

    keys = ["n_tracks", "track_stops", "track_merges", "track_splits_spawned",
            "longest_track_scans", "mean_track_length", "tracks_ge_5_scans",
            "tracks_ge_10_scans", "tracks_ge_20_scans",
            "frac_detections_in_tracks_ge5", "mean_link_displacement_km"]
    comparison = {
        "event": "KDMX 2024-05-21 (held-out val, 258 volumes)",
        "n_detections": hung["n_detections"],
        "runtime_s": {"greedy": round(t_greedy, 1), "hungarian": round(t_hung, 1)},
        "greedy_baseline": pick(greedy, keys),
        "hungarian_iou_splitmerge": pick(hung, keys),
        "hungarian_full": hung,
        "greedy_full": greedy,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=1)
    print(json.dumps({k: comparison[k] for k in
                      ("greedy_baseline", "hungarian_iou_splitmerge")}, indent=1))
    print(f"wrote {args.out} + tracks_hungarian_20240521.npz")


if __name__ == "__main__":
    main()