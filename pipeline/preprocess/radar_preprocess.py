"""Phase-1 CPU radar preprocessing: storm-cell detection + tracking baseline.

Pipeline (per volume scan):
  1. Parse the AR2V file (nexrad_ar2v.parse_volume).
  2. Take the lowest elevation sweep carrying REF.
  3. Project gates onto a radar-centred 1-km equirectangular Cartesian grid
     (x = east, y = north; north = r*cos(az), east = r*sin(az)), range-clipped
     to MAX_RANGE_KM.  Cells take the maximum dBZ over all gates that fall in
     them (simple max-composite of the lowest sweep).
  4. Threshold at DBZ_THRESHOLD (35 dBZ), 8-connected components, drop objects
     smaller than MIN_CELLS.  Each surviving object = a "storm cell":
     centroid (lat/lon), area, max/mean dBZ.
  5. Persist: uint8 dBZ grid (.npy, 255 = no data) + one JSONL record.

Then, across consecutive volume scans (gap <= MAX_GAP_MIN):
  6. Greedy nearest-centroid matching (gated at MATCH_MAX_KM) builds storm
     tracks; motion vectors (speed km/h, direction) per segment.

Outputs (under store/derived/<RADAR>/):
  ref_lowest_<YYYYMMDD>_<HHMMSS>.npy   lowest-sweep composite grid, uint8
  storms_<YYYYMMDD>.jsonl               per-volume detection records
  tracks_<YYYYMMDD>.jsonl               tracked storm objects + motion
  summary_<YYYYMMDD>.json               aggregate stats + SPC-label sanity

Usage:
  python radar_preprocess.py --radar KOHX --date 20110427 [--limit N]

Trustworthy-baseline principle: this script is deliberately CPU-only and
simple.  GPU detection workloads come only after these outputs are sanity
checked (detection counts vs diurnal cycle, motion vectors vs synoptic flow,
storm tracks near SPC tornado reports).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nexrad_ar2v import filename_parts, parse_volume  # noqa: E402

# --- baseline configuration (documented constants; tune via experiments) ---
GRID_KM = 1.0          # Cartesian grid cell size
MAX_RANGE_KM = 230.0   # clip radius (NEXRAD 2-460 km REF; keep dense region)
DBZ_THRESHOLD = 35.0   # storm-core threshold (dBZ)
MIN_CELLS = 8          # minimum object area in grid cells (~8 km^2)
MAX_GAP_MIN = 20.0     # max inter-volume gap for tracking (volume ~4.4 min)
MATCH_MAX_KM = 25.0    # max centroid displacement to match across scans
KM_PER_DEG_LAT = 111.2

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.normpath(os.path.join(HERE, "..", "store"))


def grid_dims():
    n = int(round(2 * MAX_RANGE_KM / GRID_KM)) + 1
    return n, MAX_RANGE_KM / GRID_KM  # n x n, half-width in cells


def project_sweep(radials, lat0, lon0):
    """Max-composite the lowest sweep onto the Cartesian grid.

    Returns (grid float32 NaN-filled, n_cells, half_cells).
    """
    n, half = grid_dims()
    grid = np.full((n, n), np.nan, dtype=np.float32)
    km_per_deg_lon = KM_PER_DEG_LAT * np.cos(np.radians(lat0))
    # gate ranges in km
    for r in radials:
        m = r["moments"].get("REF")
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
        x = ranges[keep] * np.sin(az)   # east km
        y = ranges[keep] * np.cos(az)   # north km
        v = data[keep]
        ix = np.round(x / GRID_KM + half).astype(np.int32)
        iy = np.round(half - y / GRID_KM).astype(np.int32)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        np.fmax.at(grid, (iy[ok], ix[ok]), v[ok])
    return grid, n, half, km_per_deg_lon


def cell_to_latlon(iy, ix, half, lat0, lon0, km_per_deg_lon):
    y_km = (half - iy) * GRID_KM
    x_km = (ix - half) * GRID_KM
    lat = lat0 + y_km / KM_PER_DEG_LAT
    lon = lon0 + x_km / km_per_deg_lon
    return lat, lon


def detect_storms(grid, n, half, lat0, lon0, km_per_deg_lon):
    """Threshold + connected components -> list of storm-cell dicts."""
    mask = np.isfinite(grid) & (grid >= DBZ_THRESHOLD)
    if not mask.any():
        return [], mask
    structure = np.ones((3, 3), dtype=bool)  # 8-connectivity
    lab, nobj = ndimage.label(mask, structure=structure)
    if nobj == 0:
        return [], mask
    sizes = np.bincount(lab.ravel())
    storms = []
    for obj in range(1, nobj + 1):
        cells = int(sizes[obj])
        if cells < MIN_CELLS:
            continue
        ys, xs = np.nonzero(lab == obj)
        iy_c, ix_c = float(ys.mean()), float(xs.mean())
        lat, lon = cell_to_latlon(iy_c, ix_c, half, lat0, lon0, km_per_deg_lon)
        vals = grid[ys, xs]
        storms.append(
            {
                "lon": round(float(lon), 4),
                "lat": round(float(lat), 4),
                "area_km2": round(cells * GRID_KM * GRID_KM, 1),
                "max_dbz": round(float(np.nanmax(vals)), 1),
                "mean_dbz": round(float(np.nanmean(vals)), 1),
                "cells": cells,
            }
        )
    storms.sort(key=lambda s: -s["area_km2"])
    return storms, mask


def save_grid(grid, path):
    out = np.where(np.isfinite(grid), np.clip(grid, 0, 254), 255).astype(np.uint8)
    np.save(path, out)


def process_volumes(radar, date, outdir, limit=None):
    files = sorted(
        f
        for f in os.listdir(os.path.join(STORE, "radar", radar))
        if f.startswith(f"{radar}{date}_") and f.endswith(".gz")
    )
    if limit:
        files = files[:limit]
    os.makedirs(outdir, exist_ok=True)
    storms_path = os.path.join(outdir, f"storms_{date}.jsonl")
    records = []
    t0 = time.time()
    skipped = []
    for i, fname in enumerate(files):
        path = os.path.join(STORE, "radar", radar, fname)
        _, _, time_s, utc = filename_parts(path)
        try:
            vol = parse_volume(path)
            el, radials = _lowest_sweep(vol)
            if vol["lat"] is None:
                skipped.append((fname, "no VOL block"))
                continue
            grid, n, half, kpl = project_sweep(radials, vol["lat"], vol["lon"])
            storms, mask = detect_storms(grid, n, half, vol["lat"], vol["lon"], kpl)
            gpath = os.path.join(outdir, f"ref_lowest_{date}_{time_s}.npy")
            save_grid(grid, gpath)
            rec = {
                "file": fname,
                "radar": radar,
                "utc": utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elevation": el,
                "elevation_angle": round(radials[0]["elevation_angle"], 2),
                "n_radials": len(radials),
                "radar_lat": round(vol["lat"], 4),
                "radar_lon": round(vol["lon"], 4),
                "grid": {"n": n, "km": GRID_KM, "max_range_km": MAX_RANGE_KM},
                "coverage_frac": round(float(np.isfinite(grid).mean()), 4),
                "core_frac": round(float(mask.mean()), 5),
                "n_storms": len(storms),
                "storms": storms,
                "grid_file": os.path.basename(gpath),
            }
            records.append(rec)
            with open(storms_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception as e:  # keep the batch going; log failures
            skipped.append((fname, f"{type(e).__name__}: {e}"))
        if (i + 1) % 25 == 0 or i + 1 == len(files):
            dt = time.time() - t0
            print(
                f"  {i + 1}/{len(files)} volumes  ({dt:.0f}s, "
                f"{dt / (i + 1):.2f}s/vol)  storms so far: "
                f"{sum(len(r['storms']) for r in records)}",
                flush=True,
            )
    print(f"processed {len(records)}/{len(files)}; skipped {len(skipped)}")
    for fname, why in skipped[:10]:
        print(f"  SKIP {fname}: {why}")
    return records, skipped


def _lowest_sweep(vol):
    by_el = {}
    for r in vol["radials"]:
        m = r["moments"].get("REF")
        if m is not None and m.get("data") is not None:
            by_el.setdefault(r["elevation_number"], []).append(r)
    if not by_el:
        raise ValueError("no REF data in volume")
    el = min(by_el)
    return el, by_el[el]


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------
def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def track_storms(records):
    """Greedy nearest-centroid matching across consecutive volume scans."""
    tracks = []  # each: {"id", "obs": [rec-level dicts], "alive"}
    active = []  # tracks still eligible for matching
    next_id = 1
    for rec in records:
        t = datetime.strptime(rec["utc"], "%Y-%m-%dT%H:%M:%SZ")
        storms = rec["storms"]
        # build candidate matches: (distance, track, storm)
        cand = []
        for ti, tr in enumerate(active):
            last = tr["obs"][-1]
            dt_min = (t - datetime.strptime(last["utc"], "%Y-%m-%dT%H:%M:%SZ")).total_seconds() / 60
            if dt_min > MAX_GAP_MIN:
                tr["dead"] = True
                continue
            for si, s in enumerate(storms):
                d = _haversine_km(last["lat"], last["lon"], s["lat"], s["lon"])
                if d <= MATCH_MAX_KM:
                    cand.append((d, ti, si))
        cand.sort(key=lambda c: c[0])
        used_t, used_s = set(), set()
        for d, ti, si in cand:
            if ti in used_t or si in used_s:
                continue
            used_t.add(ti)
            used_s.add(si)
            s = storms[si]
            active[ti]["obs"].append(
                {
                    "utc": rec["utc"],
                    "lon": s["lon"],
                    "lat": s["lat"],
                    "area_km2": s["area_km2"],
                    "max_dbz": s["max_dbz"],
                }
            )
        # unmatched storms start new tracks
        for si, s in enumerate(storms):
            if si not in used_s:
                active.append(
                    {
                        "id": next_id,
                        "born": rec["utc"],
                        "obs": [
                            {
                                "utc": rec["utc"],
                                "lon": s["lon"],
                                "lat": s["lat"],
                                "area_km2": s["area_km2"],
                                "max_dbz": s["max_dbz"],
                            }
                        ],
                    }
                )
                next_id += 1
        # retire dead tracks
        keep = []
        for tr in active:
            if tr.get("dead"):
                tracks.append(tr)
            else:
                keep.append(tr)
        active = keep
    tracks.extend(active)

    # attach motion vectors per segment
    out = []
    for tr in tracks:
        obs = tr["obs"]
        segs = []
        for a, b in zip(obs, obs[1:]):
            ta = datetime.strptime(a["utc"], "%Y-%m-%dT%H:%M:%SZ")
            tb = datetime.strptime(b["utc"], "%Y-%m-%dT%H:%M:%SZ")
            dt_h = max((tb - ta).total_seconds() / 3600.0, 1e-6)
            d_km = _haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
            # bearing of motion (deg from north, clockwise)
            p1, p2 = np.radians(a["lat"]), np.radians(b["lat"])
            dl = np.radians(b["lon"] - a["lon"])
            y = np.sin(dl) * np.cos(p2)
            x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
            bearing = (np.degrees(np.arctan2(y, x)) + 360) % 360
            segs.append(
                {
                    "utc": b["utc"],
                    "speed_kmh": round(d_km / dt_h, 1),
                    "bearing_deg": round(float(bearing), 1),
                    "dist_km": round(d_km, 1),
                }
            )
        out.append(
            {
                "track_id": tr["id"],
                "n_obs": len(obs),
                "first_utc": obs[0]["utc"],
                "last_utc": obs[-1]["utc"],
                "duration_min": round(
                    (datetime.strptime(obs[-1]["utc"], "%Y-%m-%dT%H:%M:%SZ")
                     - datetime.strptime(obs[0]["utc"], "%Y-%m-%dT%H:%M:%SZ")
                    ).total_seconds() / 60, 1
                ),
                "max_area_km2": max(o["area_km2"] for o in obs),
                "max_dbz": max(o["max_dbz"] for o in obs),
                "motion": segs,
                "obs": obs,
            }
        )
    return out


def spc_sanity(records, tracks, event_id):
    """Fraction of SPC tornado reports near a track obs in space+time."""
    import pandas as pd

    pq = os.path.join(
        STORE, "labels", f"{event_id}_tornado_labels.parquet"
    )
    if not os.path.exists(pq):
        return {"note": "labels parquet not found", "path": pq}
    df = pd.read_parquet(pq)
    lat_col = next((c for c in df.columns if c.lower() in ("slat", "lat")), None)
    lon_col = next((c for c in df.columns if c.lower() in ("slon", "lon")), None)
    if lat_col is None or lon_col is None:
        return {"note": f"no lat/lon columns in {list(df.columns)}"}
    # candidate obs: every track observation
    obs = []
    for tr in tracks:
        for o in tr["obs"]:
            obs.append((o["lat"], o["lon"], datetime.strptime(o["utc"], "%Y-%m-%dT%H:%M:%SZ")))
    if not obs:
        return {"n_reports": len(df), "matched": 0}
    olat = np.array([o[0] for o in obs])
    olon = np.array([o[1] for o in obs])
    ot = np.array([o[2] for o in obs])
    matched = 0
    for _, row in df.iterrows():
        la, lo = float(row[lat_col]), float(row[lon_col])
        d = _haversine_km(olat, olon, la, lo)
        near = np.nonzero(d <= 75.0)[0]
        if len(near) == 0:
            continue
        times = _report_utc_candidates(row)
        hit = any(
            abs((ot[j] - t).total_seconds()) <= 45 * 60
            for j in near
            for t in times
        )
        matched += int(hit)
    return {"n_reports": len(df), "matched": matched,
            "match_frac": round(matched / max(len(df), 1), 3),
            "criteria": "track obs within 75 km and +/-45 min of report "
                        "(report time tried as UTC, UTC+1h, UTC-1h)"}


def _report_utc_candidates(row):
    """Candidate report UTC times, absorbing the documented ~1 h ambiguity of
    the SPC WCM time column (pipeline/README.md)."""
    base = None
    for col in ("time", "time_utc"):
        if col in row.index and isinstance(row[col], str):
            try:
                base = datetime.strptime(
                    str(row["date"])[:10] + " " + row[col][:5], "%Y-%m-%d %H:%M"
                )
                break
            except ValueError:
                pass
    if base is None:
        d = str(row.get("date", "2011-04-27"))[:10]
        base = datetime.strptime(d, "%Y-%m-%d")
    return [base - timedelta(hours=1), base, base + timedelta(hours=1)]


def summarize(records, tracks, date, spc):
    hourly = Counter()
    for rec in records:
        h = rec["utc"][11:13]
        hourly[h] += rec["n_storms"]
    speeds = [s["speed_kmh"] for tr in tracks for s in tr["motion"]]
    bearings = [s["bearing_deg"] for tr in tracks for s in tr["motion"]]
    bins = Counter(int(b // 45) * 45 for b in bearings)
    dur = [tr["duration_min"] for tr in tracks]
    summary = {
        "date": date,
        "n_volumes": len(records),
        "n_storm_detections": sum(r["n_storms"] for r in records),
        "mean_storms_per_volume": round(
            sum(r["n_storms"] for r in records) / max(len(records), 1), 2
        ),
        "hourly_detections": {k: hourly[k] for k in sorted(hourly)},
        "n_tracks": len(tracks),
        "track_duration_min": {
            "p50": float(np.percentile(dur, 50)) if dur else None,
            "p90": float(np.percentile(dur, 90)) if dur else None,
            "max": max(dur) if dur else None,
        },
        "motion_speed_kmh": {
            "p10": float(np.percentile(speeds, 10)) if speeds else None,
            "p50": float(np.percentile(speeds, 50)) if speeds else None,
            "p90": float(np.percentile(speeds, 90)) if speeds else None,
        },
        "motion_bearing_hist_45deg": {str(k): bins[k] for k in sorted(bins)},
        "spc_label_sanity": spc,
        "config": {
            "grid_km": GRID_KM,
            "max_range_km": MAX_RANGE_KM,
            "dbz_threshold": DBZ_THRESHOLD,
            "min_cells": MIN_CELLS,
            "match_max_km": MATCH_MAX_KM,
            "max_gap_min": MAX_GAP_MIN,
        },
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar", default="KOHX")
    ap.add_argument("--date", default="20110427")
    ap.add_argument("--event", default="2011-04-27_superoutbreak")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-tracking", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(STORE, "derived", args.radar)
    storms_path = os.path.join(outdir, f"storms_{args.date}.jsonl")
    if os.path.exists(storms_path) and args.limit is None:
        os.remove(storms_path)  # rebuild from scratch (idempotent)

    print(f"== preprocessing {args.radar} {args.date} -> {outdir}")
    records, skipped = process_volumes(args.radar, args.date, outdir, args.limit)
    if not records:
        print("nothing processed")
        return

    if args.skip_tracking:
        return

    print("== tracking")
    tracks = track_storms(records)
    tracks_path = os.path.join(outdir, f"tracks_{args.date}.jsonl")
    with open(tracks_path, "w", encoding="utf-8") as fh:
        for tr in tracks:
            fh.write(json.dumps(tr) + "\n")
    print(f"  {len(tracks)} tracks -> {tracks_path}")

    print("== SPC label sanity")
    spc = spc_sanity(records, tracks, args.event)
    print(" ", spc)

    summary = summarize(records, tracks, args.date, spc)
    spath = os.path.join(outdir, f"summary_{args.date}.json")
    with open(spath, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("== summary")
    print(json.dumps(summary, indent=2))
    print(f"summary -> {spath}")


if __name__ == "__main__":
    main()