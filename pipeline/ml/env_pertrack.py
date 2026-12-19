"""Phase 2 Task 2 — per-track environmental join (fixes centroid mismatch).

Previous env features joined each event's HRRR analysis at the radar/event
centroid with a single event cycle (R6). This module samples HRRR at each
storm track's OWN first-scan location and joins the latest cycle with
valid_time <= the track's first-scan time (R1/R6 compliant).

Inputs:
  store/ml/phase2/tracks_<EID>_mc.nz   (pts_km, pts_tmin, utc, births)
  store/ml/volumes/<RADAR>/<DATE>_mc/  (first-volume meta -> radar lat/lon)
  store/hrrr/<event-dir>/              (wrfsfcf00 grib2 cycles)

Output:
  store/ml/phase2/env_tracks_<EID>.npz
    feat (n_tracks, 8) float32:
      0 cape_surface (J/kg), 1 cin_surface (J/kg), 2 hlcy_0_1km,
      3 hlcy_0_3km, 4 shear_850_500hPa (m/s, derived), 5 mslp_analysis (Pa),
      6 tmp_2m (K), 7 missing_flag (1 if ANY variable null in joined cycle)
    feat_names, sampled_lat, sampled_lon (the track first-scan position),
    age_min (n,) float32: first-scan time minus joined cycle valid_time,
    labels (copied for convenience)
  store/ml/phase2/env_tracks_<EID>.json  sidecar: per-track joined-cycle
    valid_time / init_time / forecast_hour, coverage summary, caveats.

Tracks whose first scan precedes the first HRRR cycle get missing_flag=1 and
NaN features (R7: documented, never substituted).

Usage: python env_pertrack.py [--events KOHX20211211 KDGX20190418 ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PIPE, "fetch"))

from dataset_build import MLDIR, read_meta  # noqa: E402
from phase2_dataset import EVENTS, KM_LAT  # noqa: E402
from extract_env_points import sample_directory  # noqa: E402

P2DIR = os.path.join(MLDIR, "phase2")

# event id -> HRRR directory (store/hrrr/<dir>)
HRRR_DIRS = {
    "KDMX20240521": "2024-05-21_greenfield_ia",
    "KDMX20230331": "2023-03-31_iowa_outbreak",
    "KOHX20211211": "2021-12-11_ky_outbreak",
    "KDGX20190418": "2019-04-18_se_outbreak",
}
# 2024-05-21: 21Z cycle kept for temporal-sensitivity comparison only
# (post-touchdown); the join rule (valid_time <= T) handles this naturally
# because pre-touchdown tracks never see it.

VAR_ORDER = ["cape_surface", "cin_surface", "hlcy_0_1km", "hlcy_0_3km",
             "shear_850_500hPa", "mslp_analysis", "tmp_2m"]
KX_LON = 111.320  # km per degree longitude at equator (phase2_dataset uses
                  # kx_lon = 111.320*cos(lat); inverse below)


def km_to_latlon(kx, ky, radar_lat, radar_lon):
    lat = radar_lat + ky / KM_LAT
    lon = radar_lon + kx / (KX_LON * np.cos(np.radians(radar_lat)))
    return float(lat), float(lon)


def run_event(eid):
    cfg = EVENTS[eid]
    tracks_path = os.path.join(P2DIR, f"tracks_{eid}_mc.npz")
    if not os.path.exists(tracks_path):
        print(f"[{eid}] no track npz ({tracks_path}); run phase2_dataset --mc first")
        return None
    hrrr_dir = os.path.join(PIPE, "store", "hrrr", HRRR_DIRS[eid])
    if not os.path.isdir(hrrr_dir):
        print(f"[{eid}] no HRRR dir {hrrr_dir}; skipping (R7 missing)")
        return None

    z = np.load(tracks_path)
    pts_km, births, labels = z["pts_km"], z["births"], z["labels"]
    utcs = [datetime.fromisoformat(str(s)) for s in z["utc"]]
    n_tracks = len(births)

    # radar lat/lon from the first event volume
    vdir = os.path.join(MLDIR, "volumes", cfg["radar"], cfg["date"] + "_mc")
    files = sorted(glob.glob(os.path.join(vdir, "*.npz")))
    with np.load(files[0], allow_pickle=False) as zf:
        meta = read_meta(zf)
    radar_lat, radar_lon = meta["lat"], meta["lon"]

    # sample points: each track's first-scan centroid position
    points, t_first, positions = {}, [], []
    for i in range(n_tracks):
        kx, ky = float(pts_km[i, 0, 0]), float(pts_km[i, 0, 1])
        if not (np.isfinite(kx) and np.isfinite(ky)):
            lat, lon = radar_lat, radar_lon  # degenerate track: radar ref
        else:
            lat, lon = km_to_latlon(kx, ky, radar_lat, radar_lon)
        points[f"t{i:03d}"] = (lat, lon)
        t_first.append(utcs[int(births[i])])
        positions.append((lat, lon))

    print(f"[{eid}] sampling {len(points)} track positions from {hrrr_dir}")
    result = sample_directory(hrrr_dir, points)

    # join: latest cycle with valid_time <= track first-scan time
    cycles = sorted(result["cycles"], key=lambda c: c["valid_time"] or "")
    cyc_dt = [datetime.strptime(c["valid_time"], "%Y-%m-%dT%H:%M:%SZ")
              for c in cycles] if cycles else []

    feat = np.full((n_tracks, 8), np.nan, dtype=np.float32)
    ages = np.full(n_tracks, np.nan, dtype=np.float32)
    side = []
    n_missing = 0
    for i in range(n_tracks):
        pid = f"t{i:03d}"
        chosen = None
        for ci, cdt in enumerate(cyc_dt):
            if cdt <= t_first[i]:
                chosen = ci  # cycles sorted; last one <= T
        if chosen is None:
            feat[i, 7] = 1.0
            n_missing += 1
            side.append(dict(track=pid, joined=None,
                             note="no HRRR cycle with valid_time <= first scan"))
            continue
        c = cycles[chosen]
        vals = c["points"][pid]
        row_missing = 0
        for j, vn in enumerate(VAR_ORDER):
            v = vals.get(vn)
            if v is None:
                row_missing = 1
            else:
                feat[i, j] = v
        feat[i, 7] = float(row_missing)
        n_missing += row_missing
        ages[i] = (t_first[i] - cyc_dt[chosen]).total_seconds() / 60.0
        side.append(dict(track=pid,
                         first_scan=t_first[i].strftime("%Y-%m-%dT%H:%M:%SZ"),
                         joined_file=c["file"],
                         joined_valid_time=c["valid_time"],
                         joined_init_time=c.get("init_time"),
                         joined_forecast_hour=c.get("forecast_hour"),
                         age_min=round(float(ages[i]), 1)))

    np_path = os.path.join(P2DIR, f"env_tracks_{eid}.npz")
    np.savez_compressed(np_path,
                        feat=feat,
                        feat_names=np.array(VAR_ORDER + ["missing_flag"]),
                        sampled_lat=np.array([p[0] for p in positions]),
                        sampled_lon=np.array([p[1] for p in positions]),
                        age_min=ages,
                        labels=labels)
    summary = dict(
        event=eid, hrrr_dir=hrrr_dir,
        radar_latlon=[radar_lat, radar_lon],
        n_tracks=n_tracks,
        n_cycles=len(cycles),
        cycle_times=[c["valid_time"] for c in cycles],
        n_missing_tracks=int((feat[:, 7] == 1).sum()),
        n_tracks_before_first_cycle=int(sum(
            1 for s in side if s.get("joined_file") is None)),
        missing_variable_counts=result["missing_counts"],
        variables=VAR_ORDER,
        join_rule="latest HRRR cycle with valid_time <= track first-scan time",
        per_track=side,
        caveats=[
            "R1/R6: only cycles valid at or before each track's first scan.",
            "R7: missing values are NaN + missing_flag, never substituted.",
            "Nearest-grid-point sample (~3 km) at the track's first-scan "
            "centroid; later track positions are not resampled (v1).",
        ],
    )
    with open(os.path.join(P2DIR, f"env_tracks_{eid}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"[{eid}] wrote {np_path}  tracks={n_tracks} "
          f"missing={int((feat[:, 7] == 1).sum())}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="*",
                    default=sorted(HRRR_DIRS.keys()))
    args = ap.parse_args()
    for eid in args.events:
        run_event(eid)


if __name__ == "__main__":
    main()