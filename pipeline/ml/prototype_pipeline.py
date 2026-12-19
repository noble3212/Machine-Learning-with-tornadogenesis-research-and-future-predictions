"""Phase 5 Task 3 — integrated research prototype pipeline.

Combines the three validated research streams into ONE per-event output,
while keeping their predictions SEPARATE (no fused score) until each
stream's contribution is validated (standing directive):

  1. SEGMENTATION  — mc5 U-Net (ONNX, DirectML device 0) over every event
                     volume -> per-volume storm-core counts/areas.
  2. TRACKING      — Hungarian+IoU tracking of the masks -> per-track
                     geometry, feat11 aggregates, conservative SPC label,
                     and Phase-2 early-window (pre-anchor) features.
  3. NOWCAST       — Phase-3 REF(t)->REF(t+1) surrogate (torch checkpoint)
                     scored against persistence on sampled consecutive pairs.

Fold/checkpoint policy (documented, not hidden):
  fold A checkpoint (train KTLX2013+KDMX2023) for KDMX20240521;
  fold B checkpoint (train KDMX2024+KDMX2023) for KTLX20130520;
  fold A checkpoint for events NOT in the Phase-3 training set
  (KDMX20230331 seen in training; KOHX20211211 / KDGX20190418 unseen —
   flagged in the output as "event_unseen_in_nowcast_training").

Outputs:
  store/ml/prototype/prototype_<EID>.json
  store/ml/prototype/nowcast_stats_fold{A,B}.json   (cached z-score stats)

Usage: python prototype_pipeline.py [--events KOHX20211211 ...] [--device 0]
                                     [--nowcast-stride 4]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.normpath(os.path.join(HERE, ".."))
import sys  # noqa: E402
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PIPE, "gpu"))

from dataset_build import MLDIR, read_meta  # noqa: E402
import dml  # noqa: E402
import tracking  # noqa: E402
import phase2_dataset as p2d  # noqa: E402
import phase2_precursors as p2p  # noqa: E402
import phase3_nowcast as p3n  # noqa: E402
from unet import SmallUNet  # noqa: E402

PROTO = os.path.join(MLDIR, "prototype")
CKPT = {"A": os.path.join(MLDIR, "model_p3nowcast_foldA.pt"),
        "B": os.path.join(MLDIR, "model_p3nowcast_foldB.pt")}
FOLD_OF = {"KDMX20240521": "A", "KTLX20130520": "B"}  # held-out folds
ALL_EVENTS = ["KTLX20130520", "KDMX20240521", "KDMX20230331",
              "KOHX20211211", "KDGX20190418"]


def event_records(eid):
    vdir, _, stats_path = p2d.mc_paths(eid)
    files = sorted(glob.glob(os.path.join(vdir, "*.npz")))
    recs = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            meta = read_meta(z)
        recs.append({"file": os.path.basename(f), "path": f, **meta})
    recs.sort(key=lambda r: r["utc"])
    return recs, stats_path


def stream_segmentation(recs, stats_path, onnx_path, device):
    """Live mc5 segmentation -> per-volume core time series."""
    with open(stats_path, encoding="utf-8") as fh:
        mc_stats = json.load(fh)
    preds = p2d.segment_event(recs, mc_stats, device, mc=True,
                              mc_onnx=onnx_path, mc_stats=mc_stats)
    per_vol = []
    for rec, pred in zip(recs, preds):
        with np.load(rec["path"]) as z:
            ref, vel = z["ref"], z["vel"]
            sw = z["sw"] if "sw" in z else None
            zdr = z["zdr"] if "zdr" in z else None
            rho = z["rho"] if "rho" in z else None
        lab, cs = p2d.volume_component_stats(pred, ref, vel, sw, zdr, rho)
        areas = [v[0] for v in cs.values()]  # 1 km cells = km2
        per_vol.append({"utc": rec["utc"], "n_cores": len(cs),
                        "area_total_km2": round(float(np.sum(areas)), 1)
                        if areas else 0.0,
                        "area_max_km2": round(float(np.max(areas)), 1)
                        if areas else 0.0})
    return preds, per_vol


def stream_tracking(recs, preds, utcs, eid):
    """Live Hungarian tracking + feat11 + conservative SPC labels."""
    lab_per_vol, cstats_per_vol = [], []
    for rec, pred in zip(recs, preds):
        with np.load(rec["path"]) as z:
            ref, vel = z["ref"], z["vel"]
            sw = z["sw"] if "sw" in z else None
            zdr = z["zdr"] if "zdr" in z else None
            rho = z["rho"] if "rho" in z else None
        lab, cs = p2d.volume_component_stats(pred, ref, vel, sw, zdr, rho)
        lab_per_vol.append(lab)
        cstats_per_vol.append(cs)
    res = tracking.track_hungarian(preds, utcs, return_geometry=True)
    geom = res.pop("geometry")
    feat, pts_feat, pts_tmin, pts_km = p2d.track_features(
        geom, lab_per_vol, cstats_per_vol, utcs)
    cfg = p2d.EVENTS[eid]
    with np.load(recs[0]["path"], allow_pickle=False) as z:
        meta = read_meta(z)
    reports = p2d.load_reports(os.path.join(PIPE, "store", "labels",
                                            cfg["labels"]),
                               meta["lat"], meta["lon"],
                               cfg.get("official_times"))
    labels, rep_idx, rep_d, rep_dt = p2d.label_tracks(feat, geom, reports,
                                                      utcs)
    tracks = []
    names = p2d.feat_names(True)
    for i, g in enumerate(geom):
        tracks.append({
            "id": i,
            "birth_utc": utcs[g["birth"]].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_utc": utcs[g["last"]].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_scans": int(g["last"] - g["birth"] + 1),
            "feat": {n: (round(float(v), 3) if np.isfinite(v) else None)
                     for n, v in zip(names, feat[i])},
            "label": int(labels[i]),
            "label_meaning": {1: "tornadic", 0: "non-tornadic",
                              -1: "ambiguous"}[int(labels[i])],
            "rep_idx": int(rep_idx[i]),
        })
    return tracks


def stream_early(eid):
    """Phase-2 early-window (pre-anchor) features from the track npz."""
    npz = os.path.join(p2d.P2DIR, f"tracks_{eid}_mc.npz")
    if not os.path.exists(npz):
        return {"available": False, "note": "no tracks npz; run "
                        "phase2_dataset.py --mc first"}
    d = p2p.load_event(eid)
    out = []
    for i in range(len(d["labels"])):
        out.append({"track": i,
                    "anchor_min": (round(float(d["anchors"][i]), 1)
                                   if np.isfinite(d["anchors"][i]) else None),
                    "early": [round(float(v), 3) if np.isfinite(v) else None
                              for v in d["early"][i]]})
    return {"available": True, "names": p2p.EARLY_NAMES, "tracks": out}


def fold_stats(fold):
    """Cached train-event REF z-score stats for a nowcast fold."""
    path = os.path.join(PROTO, f"nowcast_stats_fold{fold}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d["mean"], d["std"]
    train_eids, _ = p3n.FOLDS[fold]
    mean, std, n = p3n.ref_stats(train_eids)
    os.makedirs(PROTO, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"mean": mean, "std": std, "n_values": n,
                   "train_events": train_eids}, fh, indent=1)
    return mean, std


def stream_env(eid):
    """Per-track HRRR environmental context (SUPPORTING CONTEXT ONLY).

    Env features did not improve held-out discrimination in the LR/GBM/GRU
    cycles (README "Phase 2 precursor cycle"); per the prototype directive
    they are reported alongside the other streams, not fused into any score.
    Joins by track index to env_tracks_<EID>.npz (ml/env_pertrack.py).
    """
    npz = os.path.join(p2d.P2DIR, f"env_tracks_{eid}.npz")
    if not os.path.exists(npz):
        return {"available": False,
                "note": "no per-track HRRR env (pre-2014 event or "
                        "ml/env_pertrack.py not run)"}
    with np.load(npz, allow_pickle=False) as z:
        names = [str(s) for s in z["feat_names"]]
        feat = z["feat"]
        labels = z["labels"]
    meta_path = os.path.join(p2d.P2DIR, f"env_tracks_{eid}.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    per_track = [{"track": i, "label": int(labels[i]),
                  "env": {n: (round(float(v), 3) if np.isfinite(v) else None)
                          for n, v in zip(names, feat[i])}}
                 for i in range(len(feat))]
    return {"available": True,
            "role": "supporting context only — env did not improve held-out "
                    "discrimination (GBM/GRU/LR cycles); reported, not fused",
            "summary": {
                "variables": names,
                "median": {n: round(float(np.nanmedian(feat[:, k])), 3)
                           for k, n in enumerate(names)},
                "n_tracks": int(len(feat)),
                "n_missing_tracks": int(meta.get("n_missing_tracks", 0)),
                "missing_variable_counts":
                meta.get("missing_variable_counts"),
                "hrrr_cycle_times": meta.get("cycle_times")},
            "tracks": per_track}


def stream_nowcast(eid, stride):
    """Phase-3 surrogate vs persistence on sampled consecutive pairs."""
    fold = FOLD_OF.get(eid, "A")
    ckpt = CKPT[fold]
    if not os.path.exists(ckpt):
        return {"available": False, "note": f"missing checkpoint {ckpt}"}
    train_eids, fold_test = p3n.FOLDS[fold]
    recs = event_records(eid)[0]
    refs, masks, times = p3n.preload_refs(recs)
    pairs = p3n.make_pairs(refs, masks, times)
    sel = [pairs[k] for k in range(0, len(pairs), max(stride, 1))]
    px = [refs[i] for i, _ in sel]
    py = [refs[j] for _, j in sel]
    mean, std = fold_stats(fold)
    model = SmallUNet(in_ch=1)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    t0 = time.time()
    out = p3n.score_grid(model, px, py, mean, std, stride=1)
    out.update({
        "fold": fold, "checkpoint": os.path.basename(ckpt),
        "trained_on": train_eids,
        "event_unseen_in_nowcast_training": eid not in train_eids,
        "note": ("in-sample: event was part of this fold's training set"
                 if eid in train_eids else
                 ("held-out test event for this fold"
                  if eid == fold_test else
                  "event outside Phase-3 training set; fold-A checkpoint "
                  "applied as documented surrogate demo")),
        "elapsed_s": round(time.time() - t0, 1),
    })
    return out


def run_event(eid, device, stride):
    print(f"[{eid}] prototype pipeline")
    t0 = time.time()
    recs, stats_path = event_records(eid)
    _, onnx_path, _ = p2d.mc_paths(eid)
    utcs = [datetime.strptime(r["utc"], "%Y-%m-%dT%H:%M:%SZ") for r in recs]
    print(f"[{eid}] {len(recs)} volumes")

    preds, seg_series = stream_segmentation(recs, stats_path, onnx_path,
                                            device)
    print(f"[{eid}] segmentation done")
    tracks = stream_tracking(recs, preds, utcs, eid)
    print(f"[{eid}] tracking done: {len(tracks)} tracks")
    early = stream_early(eid)
    env = stream_env(eid)
    now = stream_nowcast(eid, stride)
    print(f"[{eid}] nowcast done")

    out = {
        "event": eid,
        "generated_at_utc": datetime.now(timezone.utc)
                            .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_volumes": len(recs),
        "streams": {"segmentation": {"model": "unet_stormcore_mc5.onnx",
                                     "runtime": "ONNX/DirectML device "
                                                f"{device}",
                                     "per_volume": seg_series},
                    "tracking": {"algorithm": "hungarian+IoU",
                                 "tracks": tracks},
                    "early_features": early,
                    "environment": env,
                    "nowcast": now},
        "separation_note": "Segmentation, tracking/early-features, "
                           "environment (context) and nowcast outputs are "
                           "reported separately; no fused score until "
                           "per-stream contributions are validated "
                           "(Task 3 directive).",
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(PROTO, exist_ok=True)
    path = os.path.join(PROTO, f"prototype_{eid}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    torn = sum(1 for t in tracks if t["label"] == 1)
    print(f"[{eid}] wrote {path}  tracks={len(tracks)} tornadic={torn} "
          f"({out['elapsed_s']}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="*", default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--nowcast-stride", type=int, default=4)
    args = ap.parse_args()
    events = args.events or ALL_EVENTS
    for eid in events:
        run_event(eid, args.device, args.nowcast_stride)


if __name__ == "__main__":
    main()