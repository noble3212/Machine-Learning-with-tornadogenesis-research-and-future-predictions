"""Phase 1B — build storm-core segmentation datasets from NEXRAD Level-II.

For each radar-day, per volume scan:
  1. Parse the AR2V file (preprocess/nexrad_ar2v.parse_volume).
  2. Pick the LOWEST elevation sweep carrying BOTH REF and VEL
     (2011 KOHX el-1 has no VEL; el-2 does — verified in Phase 1B prep).
  3. Project REF and VEL onto the radar-centred 1-km Cartesian grid
     (same geometry as Phase 1: 461x461, max range 230 km; max-composite).
  4. Algorithmic storm-core label (NOT ground truth from surveys):
       mask = (REF >= CORE_DBZ) & finite, 8-connected components >= CORE_MIN_CELLS.
  5. Save one compressed .npz per volume: ref float32, vel float32,
     mask uint8 (all 461x461) + metadata JSON sidecar.

Split policy (spec: split by storm event; adjacent scans must not straddle):
  * train : KOHX 2011-04-27 + KOHX 2011-04-28 (two events mixed)
  * val   : one completely unseen event/radar/year (2024-05-21 KDMX if the
            archive serves it, else 2013-05-20 KTLX — see README)
  * Boundary buffer: drop the last BUFFER volumes of the last train day and
    the first BUFFER of the val day so consecutive ~4-6 min scans never cross
    the split.  (04-27/04-28 are both train, so no buffer is needed between
    them; documented deviation from the prep note.)

Normalization statistics (train-only, per spec): mean/std over all finite
REF and VEL values in the train split (subsampled for speed, see --stat-stride);
saved to store/ml/norm_stats.json and applied identically to val.

Missing-data policy (documented, deterministic, applied at load time):
  REF NaN -> train-split minimum dBZ (before z-scoring)
  VEL NaN -> 0 m/s
  (NaN means "no coverage"; both fills are outside/at the edge of the
   informative range, and the U-Net sees exactly 2 input channels.)

Usage:
  python dataset_build.py --radar KOHX --date 20110427 [--limit N]
  python dataset_build.py --stats            # recompute norm stats + manifest
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(PIPE, "preprocess"))
from nexrad_ar2v import filename_parts, parse_volume  # noqa: E402
from radar_preprocess import GRID_KM, MAX_RANGE_KM, KM_PER_DEG_LAT, grid_dims  # noqa: E402

STORE = os.path.join(PIPE, "store")
MLDIR = os.path.join(STORE, "ml")

def read_meta(z):
    """Read the meta JSON from a volume npz.

    Handles both storage forms: legacy npz written with .encode() (numpy
    bytes dtype 'S', .item() -> bytes) and current unicode string storage.
    """
    m = z["meta"]
    s = m.item() if m.size == 1 else m
    if isinstance(s, bytes):
        s = s.decode("utf-8")
    return json.loads(s)


CORE_DBZ = 45.0        # storm-core reflectivity threshold (dBZ)
CORE_MIN_CELLS = 9     # minimum 8-connected core area (~9 km^2)
BUFFER = 3             # volumes dropped at split boundaries
STAT_STRIDE = 4        # use every Nth volume for norm statistics


def project_moment(radials, lat0, lon0, moment):
    """Max-composite one moment of a sweep onto the Cartesian grid.

    Same geometry as radar_preprocess.project_sweep, generalized to any
    moment name present in the radial's moments dict.
    """
    n, half = grid_dims()
    grid = np.full((n, n), np.nan, dtype=np.float32)
    for r in radials:
        m = r["moments"].get(moment)
        if m is None or m.get("data") is None:
            continue
        data = m["data"]
        first = m["first_gate"] / 1000.0
        spacing = m["gate_spacing"] / 1000.0
        ranges = first + spacing * np.arange(len(data), dtype=np.float64)
        keep = np.isfinite(data) & (ranges <= MAX_RANGE_KM) & (ranges > 0)
        if not keep.any():
            continue
        az = np.radians(r["azimuth"])
        x = ranges[keep] * np.sin(az)
        y = ranges[keep] * np.cos(az)
        v = data[keep]
        ix = np.round(x / GRID_KM + half).astype(np.int32)
        iy = np.round(half - y / GRID_KM).astype(np.int32)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        np.fmax.at(grid, (iy[ok], ix[ok]), v[ok])
    return grid


def lowest_sweep_refvel(vol):
    """Lowest elevation number whose radials carry both REF and VEL."""
    by_el = {}
    for r in vol["radials"]:
        ref = r["moments"].get("REF")
        vel = r["moments"].get("VEL")
        if ref is not None and ref.get("data") is not None and \
           vel is not None and vel.get("data") is not None:
            by_el.setdefault(r["elevation_number"], []).append(r)
    if not by_el:
        raise ValueError("no sweep with both REF and VEL")
    el = min(by_el)
    return el, by_el[el]


def lowest_sweep_moments(vol, moments):
    """Lowest elevation whose radials carry ALL requested moments.

    Needed for dual-pol: ZDR/RHO/PHI live on elevations >= 7 while the lowest
    REF+VEL sweep (el 2) has no dual-pol (verified 2026-12-16 on KTLX 2013 and
    KDMX 2024 files).
    """
    by_el = {}
    for r in vol["radials"]:
        if all(r["moments"].get(m) is not None
               and r["moments"][m].get("data") is not None for m in moments):
            by_el.setdefault(r["elevation_number"], []).append(r)
    if not by_el:
        raise ValueError(f"no sweep with all of {moments}")
    el = min(by_el)
    return el, by_el[el]


def storm_core_mask(ref):
    """Algorithmic storm-core label: >=CORE_DBZ blobs of >=CORE_MIN_CELLS cells."""
    base = np.isfinite(ref) & (ref >= CORE_DBZ)
    if not base.any():
        return np.zeros(ref.shape, dtype=np.uint8)
    lab, n = ndimage.label(base, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros(ref.shape, dtype=np.uint8)
    sizes = np.bincount(lab.ravel())
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes[1:] >= CORE_MIN_CELLS
    return keep[lab].astype(np.uint8)


def build_day(radar, date, limit=None, moments=None, suffix=""):
    """Build npz volumes for one radar-day. Returns list of volume records.

    moments: optional list incl. 'REF' (+ any other Level-II moment names);
    selects the lowest sweep carrying ALL of them and stores every projected
    grid as a lowercased npz key (ref/vel/mask keep their standard names).
    suffix: subdirectory suffix so multi-channel builds don't clobber the
    standard 2-channel volumes (e.g. date 20130520 + suffix '_mc').
    """
    # 2024 V06 objects are extensionless; match .gz and bare names.
    files = sorted(glob.glob(os.path.join(STORE, "radar", radar, f"{radar}{date}_*")))
    if limit:
        files = files[:limit]
    outdir = os.path.join(MLDIR, "volumes", radar, date + suffix)
    os.makedirs(outdir, exist_ok=True)
    recs, skipped = [], []
    t0 = time.time()
    for i, path in enumerate(files):
        _, _, time_s, utc = filename_parts(path)
        name = f"{radar}{date}_{time_s}"
        dest = os.path.join(outdir, name + ".npz")
        try:
            if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
                vol = parse_volume(path)
                if vol["lat"] is None:
                    raise ValueError("no VOL block")
                if moments:
                    el, radials = lowest_sweep_moments(vol, moments)
                    grids = {m: project_moment(radials, vol["lat"], vol["lon"], m)
                             for m in moments}
                    ref = grids.get("REF")
                    if ref is None:
                        raise ValueError("moments must include REF")
                    vel = grids.get("VEL")
                    if vel is None:
                        vel = np.full_like(ref, np.nan)
                    mask = storm_core_mask(ref)
                    extra = {m.lower(): g for m, g in grids.items()
                             if m not in ("REF", "VEL")}
                else:
                    el, radials = lowest_sweep_refvel(vol)
                    ref = project_moment(radials, vol["lat"], vol["lon"], "REF")
                    vel = project_moment(radials, vol["lat"], vol["lon"], "VEL")
                    mask = storm_core_mask(ref)
                    extra = {}
                np.savez_compressed(
                    dest, ref=ref, vel=vel, mask=mask, **extra,
                    meta=json.dumps({
                        "radar": radar, "date": date, "utc": utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "elevation": el, "lat": round(vol["lat"], 4), "lon": round(vol["lon"], 4),
                        "moments": moments or ["REF", "VEL"],
                        "core_frac": round(float(mask.mean()), 5),
                        "ref_cov": round(float(np.isfinite(ref).mean()), 4),
                        "vel_cov": round(float(np.isfinite(vel).mean()), 4),
                    }),
                )
            with np.load(dest, allow_pickle=False) as z:
                meta = read_meta(z)
            recs.append({"file": os.path.basename(dest), "path": dest, **meta})
        except Exception as e:
            skipped.append((os.path.basename(path), f"{type(e).__name__}: {e}"))
        if (i + 1) % 25 == 0 or i + 1 == len(files):
            print(f"  {radar} {date}: {i + 1}/{len(files)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"  {radar} {date}: built {len(recs)}/{len(files)}; skipped {len(skipped)}")
    for f, why in skipped[:10]:
        print(f"    SKIP {f}: {why}")
    return recs


def compute_stats(train_recs):
    """Train-only normalization statistics (subsampled)."""
    ref_vals, vel_vals = [], []
    for i, r in enumerate(train_recs):
        if i % STAT_STRIDE:
            continue
        with np.load(r["path"]) as z:
            ref_vals.append(z["ref"][np.isfinite(z["ref"])])
            vel_vals.append(z["vel"][np.isfinite(z["vel"])])
    rv = np.concatenate(ref_vals)
    vv = np.concatenate(vel_vals)
    return {
        "ref_mean": float(rv.mean()), "ref_std": float(rv.std()),
        "ref_min": float(rv.min()), "ref_max": float(rv.max()),
        "vel_mean": float(vv.mean()), "vel_std": float(vv.std()),
        "n_ref_samples": int(rv.size), "n_vel_samples": int(vv.size),
        "core_dbz": CORE_DBZ, "core_min_cells": CORE_MIN_CELLS,
        "fill_ref": "train ref_min", "fill_vel": "0.0",
    }


def write_manifest(splits):
    """splits: {split_name: [rec, ...]} -> store/ml/splits.json (with buffers applied)."""
    os.makedirs(MLDIR, exist_ok=True)
    out = {}
    for name, recs in splits.items():
        out[name] = [{"file": r["file"], "radar": r["radar"], "date": r["date"],
                      "utc": r["utc"], "elevation": r["elevation"],
                      "core_frac": r["core_frac"]} for r in recs]
    path = os.path.join(MLDIR, "splits.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}: " + ", ".join(f"{k}={len(v)}" for k, v in out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar")
    ap.add_argument("--date")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--moments", nargs="*", default=None,
                    help="e.g. --moments REF VEL SW ZDR RHO (lowest sweep with all)")
    ap.add_argument("--suffix", default="",
                    help="volume-dir suffix for multi-channel builds, e.g. _mc")
    ap.add_argument("--stats", action="store_true",
                    help="recompute norm stats + splits manifest from existing volumes")
    ap.add_argument("--val-radar", default=None, help="validation radar for --stats")
    ap.add_argument("--val-date", default=None, help="validation date for --stats")
    args = ap.parse_args()

    if args.stats:
        train = []
        for radar, date in [("KOHX", "20110427"), ("KOHX", "20110428")]:
            d = os.path.join(MLDIR, "volumes", radar, date)
            if not os.path.isdir(d):
                print(f"missing {d}; build it first")
                continue
            for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
                with np.load(f, allow_pickle=False) as z:
                    meta = read_meta(z)
                train.append({"file": os.path.basename(f), "path": f, **meta})
        train.sort(key=lambda r: r["utc"])
        splits = {"train": train}
        if args.val_radar and args.val_date:
            d = os.path.join(MLDIR, "volumes", args.val_radar, args.val_date)
            val = []
            for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
                with np.load(f, allow_pickle=False) as z:
                    meta = read_meta(z)
                val.append({"file": os.path.basename(f), "path": f, **meta})
            val.sort(key=lambda r: r["utc"])
            # boundary buffer: last BUFFER of train, first BUFFER of val
            splits["train"] = train[:-BUFFER]
            splits["val"] = val[BUFFER:]
            print(f"boundary buffer: dropped {BUFFER} train + {BUFFER} val volumes")
        stats = compute_stats(splits["train"])
        os.makedirs(MLDIR, exist_ok=True)
        with open(os.path.join(MLDIR, "norm_stats.json"), "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=1)
        write_manifest(splits)
        print("norm stats:", json.dumps(stats, indent=1))
        return

    if not (args.radar and args.date):
        ap.error("--radar and --date required (or --stats)")
    build_day(args.radar, args.date, args.limit, args.moments, args.suffix)


if __name__ == "__main__":
    main()