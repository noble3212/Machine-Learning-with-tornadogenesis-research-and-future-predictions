"""Full 2024-05-21 (KDMX) event: ONNX/DirectML inference + storm-core tracking.

Runs the exported storm-core U-Net over EVERY held-out validation volume on
the RX 6950 XT (DML device 0), then links predicted cores between consecutive
scans into tracks and reports continuity/fragmentation statistics.

Measured (store/ml/full_event_results.json):
  * volumes processed, total wall time, per-batch latency percentiles,
    per-volume throughput; GPU dedicated-memory baseline/peak (best effort).
  * detection counts: cores per volume, volumes with >=1 core.
  * tracking: greedy nearest-centroid association (gate GATE_KM), track
    length distribution, fragmentation (track starts/stops), mean
    inter-scan displacement, temporal persistence (minutes).

Usage: python full_event_gpu.py [--batch 8] [--limit N] [--device 0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gpu"))
from dataset_build import MLDIR  # noqa: E402
from train_segmenter import load_norm_stats, load_volume, pad8  # noqa: E402
import dml  # noqa: E402

GATE_KM = 15.0        # max centroid displacement per scan (~6 min) to link
MIN_CORE_CELLS = 4    # predicted-core blob size kept for tracking (km^2)
HALF_CELLS = 230.0    # grid half-width in km (461 * 1 km)

PROB_THRESHOLD = 0.5


def gpu_mem_poll(stop_evt, interval=2.0):
    """Poll Windows GPU dedicated-memory counters; return (baseline, peak) MB."""
    samples = []
    cmd = ['powershell', '-NoProfile', '-Command',
           '(Get-Counter "\\GPU Adapter Memory(*)\\Dedicated Usage" '
           '-ErrorAction SilentlyContinue).CounterSamples | '
           'ForEach-Object { "$($_.InstanceName),$($_.CookedValue)" }']
    while not stop_evt.is_set():
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            for line in r.stdout.strip().splitlines():
                if "," in line:
                    name, val = line.rsplit(",", 1)
                    try:
                        samples.append((name, int(float(val)) / 1e6))
                    except ValueError:
                        pass
        except Exception:
            pass
        stop_evt.wait(interval)
    return samples


def centroids(pred):
    from scipy import ndimage
    lab, n = ndimage.label(pred, structure=np.ones((3, 3), dtype=bool))
    out = []
    if n == 0:
        return out
    sizes = np.bincount(lab.ravel())
    for i in range(1, n + 1):
        if sizes[i] >= MIN_CORE_CELLS:
            ys, xs = np.nonzero(lab == i)
            # grid: row 0 = north; col 0 = west; 1 km cells centered
            ky = HALF_CELLS - ys.mean()
            kx = xs.mean() - HALF_CELLS
            out.append((float(kx), float(ky), int(sizes[i])))
    return out


def track(preds_per_vol, utc_per_vol):
    """Greedy nearest-centroid tracking across consecutive volumes."""
    n_tracks = 0
    active = []   # list of [last_kx, last_ky, start_idx, last_idx, length]
    finished = []
    switches = 0
    disp = []
    for t in range(1, len(preds_per_vol)):
        dts = (utc_per_vol[t] - utc_per_vol[t - 1]).total_seconds() / 60.0
        cur = centroids(preds_per_vol[t])
        used = set()
        new_active = []
        for (kx, ky, sz) in cur:
            best, bestd = None, GATE_KM
            for j, tr in enumerate(active):
                if j in used:
                    continue  # one-to-one: a track takes at most one detection
                d = float(np.hypot(kx - tr[0], ky - tr[1]))
                if d < bestd:
                    best, bestd = j, d
            if best is not None:
                tr = active[best]
                disp.append(bestd)
                tr[0], tr[1], tr[3], tr[4] = kx, ky, t, tr[4] + 1
                new_active.append(tr)
                used.add(best)
            else:
                n_tracks += 1
                new_active.append([kx, ky, t, t, 1])
        for j, tr in enumerate(active):
            if j not in used:
                finished.append(tr)
                switches += 1  # track ended (potential identity switch)
        active = new_active
    all_tracks = finished + active
    lengths = sorted([tr[4] for tr in all_tracks], reverse=True)
    dur_min = [(utc_per_vol[tr[3]] - utc_per_vol[tr[2]]).total_seconds() / 60.0
               for tr in all_tracks]
    return {
        "n_tracks": len(all_tracks),
        "n_fragmentations": switches,
        "track_length_hist": {str(k): lengths.count(k) for k in sorted(set(lengths), reverse=True)},
        "longest_track_scans": lengths[0] if lengths else 0,
        "mean_link_displacement_km": round(float(np.mean(disp)), 3) if disp else None,
        "max_link_displacement_km": round(float(np.max(disp)), 3) if disp else None,
        "median_track_duration_min": round(float(np.median(dur_min)), 1) if dur_min else None,
        "tracks_ge_5_scans": sum(1 for L in lengths if L >= 5),
        "tracks_ge_10_scans": sum(1 for L in lengths if L >= 10),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", type=int, default=dml.DML_DEVICE)
    args = ap.parse_args()

    onnx_path = os.path.join(MLDIR, "unet_stormcore.onnx")
    with open(os.path.join(MLDIR, "splits.json"), encoding="utf-8") as fh:
        splits = json.load(fh)
    recs = splits["val"]
    for r in recs:
        r["path"] = os.path.join(MLDIR, "volumes", r["radar"], r["date"], r["file"])
    if args.limit:
        recs = recs[: args.limit]
    stats = load_norm_stats()

    sess = dml.get_session(onnx_path, device_id=args.device)

    # GPU memory polling thread (best effort)
    stop = threading.Event()
    mem_results = {}
    th = threading.Thread(target=lambda: mem_results.update(
        {"samples": gpu_mem_poll(stop)}), daemon=True)
    th.start()

    batch_ms, preds, utcs, core_counts = [], [], [], []
    t_all = time.time()
    for i in range(0, len(recs), args.batch):
        chunk = recs[i:i + args.batch]
        xs = []
        for rec in chunk:
            x, _m = load_volume(rec, stats)
            xs.append(pad8(x)[None])
        x = np.concatenate(xs, axis=0).astype(np.float32)
        t0 = time.time()
        out = sess.run(None, {"x": x})[0]
        batch_ms.append((time.time() - t0) * 1000.0)
        for j, rec in enumerate(chunk):
            prob = 1.0 / (1.0 + np.exp(-out[j, 0]))
            pred = (prob[:461, :461] >= PROB_THRESHOLD).astype(np.uint8)
            preds.append(pred)
            utcs.append(datetime.strptime(rec["utc"], "%Y-%m-%dT%H:%M:%SZ"))
            core_counts.append(len(centroids(pred)))
    total_s = time.time() - t_all
    time.sleep(3)  # let poller catch the peak
    stop.set()
    th.join(timeout=12)

    ms = np.array(batch_ms)
    per_vol_ms = ms / args.batch
    result = {
        "device": f"dml{args.device}", "batch": args.batch,
        "n_vol": len(recs), "total_s": round(total_s, 1),
        "throughput_vol_per_s": round(len(recs) / total_s, 2),
        "batch_ms": {"mean": round(float(ms.mean()), 1),
                     "p50": round(float(np.percentile(ms, 50)), 1),
                     "p95": round(float(np.percentile(ms, 95)), 1),
                     "max": round(float(ms.max()), 1)},
        "per_vol_ms": {"mean": round(float(per_vol_ms.mean()), 1),
                       "p95": round(float(np.percentile(per_vol_ms, 95)), 1)},
        "gpu_mem_mb": None,
        "detections": {"cores_total": int(sum(core_counts)),
                       "volumes_with_core": int(sum(1 for c in core_counts if c > 0)),
                       "cores_per_vol_mean": round(float(np.mean(core_counts)), 2),
                       "cores_per_vol_max": int(max(core_counts))},
    }
    # per-instance GPU memory delta attributable to the run
    if mem_results.get("samples"):
        by_inst = {}
        for name, mb in mem_results["samples"]:
            by_inst.setdefault(name, []).append(mb)
        result["gpu_mem_mb"] = {
            name: {"baseline": round(v[0], 0), "peak": round(max(v), 0),
                   "delta": round(max(v) - v[0], 0)}
            for name, v in by_inst.items() if max(v) - v[0] > 50 or max(v) > 500
        }

    # tracking on the full sequence
    result["tracking"] = track(preds, utcs)

    # save predictions + core counts for the viewer / later phases
    np.savez_compressed(os.path.join(MLDIR, "preds_val_20240521.npz"),
                        preds=np.array(preds, dtype=np.uint8),
                        core_counts=np.array(core_counts, dtype=np.int32),
                        utc=np.array([u.isoformat() for u in utcs]))

    path = os.path.join(MLDIR, "full_event_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()