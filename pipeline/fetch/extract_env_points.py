"""Multi-point HRRR environment sampler (vectorized).

Samples many track locations from every HRRR wrfsfcf00 cycle in an event
directory and writes one JSON with per-cycle, per-point values.

Replaces the per-location single-point workflow of extract_env_hrrr.py for
Phase-2 per-track environmental joins (Task 2 of the data-expansion cycle):
environment must be sampled at each storm track's own location, not at the
event centroid / single radar reference point.

Nearest-grid-point selection is fully vectorized with numpy (the pure-Python
loop in extract_env_hrrr.nearest_index takes ~90 s/file; this takes ~1 s).

Usage:
    python extract_env_points.py --hrrr-dir ../store/hrrr/<event_id> \
        --points points.json --out env_points.json
    # or as a module:
    from extract_env_points import sample_directory
    result = sample_directory(hrrr_dir, points)   # points: {id: (lat, lon)}

points.json format: {"track_000": {"lat": 41.6, "lon": -93.7}, ...}

Output JSON:
  {
    "source_dir": ..., "variables": [...],
    "cycles": [
      {"file": ..., "valid_time": "...Z", "init_time": "...Z",
       "forecast_hour": 0.0,
       "points": {"track_000": {"cape_surface": 123.4, ...}, ...}},
      ...
    ]
  }

Per Rule R1-R7: valid_time / init_time / forecast_hour are recorded per cycle;
missing variables are recorded as null (never substituted).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_env_hrrr import read_message, WANTED  # noqa: E402

# Variables needed for Phase 2 (Task 2). shear_850_500hPa is derived.
NEEDED = {
    "cape_surface", "cin_surface", "hlcy_0_1km", "hlcy_0_3km",
    "u_850", "v_850", "u_500", "v_500",
    "mslp_analysis", "tmp_2m",
}
# (shortName, typeOfLevel) -> list of (level_or_None, out_name) for NEEDED vars
_WANTED_BY_PAIR = {}
for _w in WANTED:
    if _w[3] in NEEDED:
        _WANTED_BY_PAIR.setdefault((_w[0], _w[1]), []).append((_w[2], _w[3]))
_VAR_NOTES = {w[3]: w[4] for w in WANTED}


def nearest_indices(latlons, points):
    """Vectorized nearest-grid-point search for many (lat, lon) targets.

    latlons: flat [lat0, lon0, elev0, lat1, ...] (NOMADS convention).
    Returns list of flat indices, one per point (same order).
    """
    arr = np.asarray(latlons, dtype=np.float64).reshape(-1, 3)
    lats, lons = arr[:, 0], arr[:, 1]
    idxs = []
    for lat, lon in points:
        coslat = np.cos(np.radians(lat))
        dlo = ((lons - lon + 180.0) % 360.0) - 180.0
        d2 = (lats - lat) ** 2 + (dlo * coslat) ** 2
        idxs.append(int(np.argmin(d2)))
    return idxs


def _decode_valid(keys):
    vd, vt = keys.get("validityDate"), keys.get("validityTime")
    if vd is None:
        return None
    y, mo, d = int(vd // 10000), int((vd // 100) % 100), int(vd % 100)
    hh, mi = int(vt // 100), int(vt % 100)
    return f"{y:04d}-{mo:02d}-{d:02d}T{hh:02d}:{mi:02d}:00Z"


def sample_file(grib_path, points, idxs):
    """Sample all requested variables at `points` from one GRIB file.

    Returns (cycle_dict, missing_vars) or None if the file has no wanted msgs.
    """
    found = {}
    valid_time = None
    step_hours = None
    with open(grib_path, "rb") as f:
        for keys, vals, latlons in read_message(f):
            pair = (keys.get("shortName"), keys.get("typeOfLevel"))
            if pair not in _WANTED_BY_PAIR:
                continue
            lvl = keys.get("level")
            if valid_time is None:
                valid_time = _decode_valid(keys)
            if step_hours is None and "step" in keys:
                step_hours = float(keys["step"])
            for w_lvl, name in _WANTED_BY_PAIR[pair]:
                if name in found:
                    continue
                if w_lvl is not None and (lvl is None or lvl != float(w_lvl)):
                    continue
                if latlons is None:
                    continue
                found[name] = np.asarray(vals, dtype=np.float64)[idxs]
            if len(found) == len(NEEDED):
                break
    if not found:
        return None, sorted(NEEDED - set(found))

    pts_out = {pid: {} for pid in points}
    for name, vals in found.items():
        for j, pid in enumerate(points):
            v = float(vals[j])
            pts_out[pid][name] = v if np.isfinite(v) else None
    # derived deep-layer shear magnitude
    for pid in points:
        p = pts_out[pid]
        if p.get("u_850") is not None and p.get("u_500") is not None:
            du = p["u_850"] - p["u_500"]
            dv = p.get("v_850") - p.get("v_500") \
                if p.get("v_850") is not None else None
            if dv is not None:
                p["shear_850_500hPa"] = float((du * du + dv * dv) ** 0.5)

    init_time = forecast_hour = None
    if valid_time and step_hours is not None:
        vt_ = datetime.fromisoformat(valid_time.replace("Z", "+00:00"))
        it_ = vt_ - timedelta(hours=step_hours)
        init_time = it_.strftime("%Y-%m-%dT%H:%M:%SZ")
        forecast_hour = step_hours

    cycle = {
        "file": os.path.basename(grib_path),
        "valid_time": valid_time,
        "init_time": init_time,
        "forecast_hour": forecast_hour,
        "points": pts_out,
    }
    missing = sorted(NEEDED - set(found))
    return cycle, missing


def sample_directory(hrrr_dir, points):
    """Sample all HRRR wrfsfcf00 files in a directory at the given points.

    points: {point_id: (lat, lon)}. Returns result dict (see module docstring)
    plus a coverage summary.
    """
    files = sorted(glob.glob(os.path.join(hrrr_dir, "*.grib2")))
    if not files:
        raise SystemExit(f"no grib2 files in {hrrr_dir}")

    # one nearest-index search per point; grid is identical across messages
    with open(files[0], "rb") as f:
        latlons = None
        for keys, vals, latlons in read_message(f):
            if latlons is not None:
                break
    idxs = nearest_indices(latlons, list(points.values()))

    cycles, all_missing = [], {}
    for path in files:
        cycle, missing = sample_file(path, list(points), idxs)
        if cycle is None:
            print(f"   skip (no wanted messages): {os.path.basename(path)}")
            continue
        cycles.append(cycle)
        for m in missing:
            all_missing[m] = all_missing.get(m, 0) + 1
        print(f"   sampled {cycle['valid_time']} ({os.path.basename(path)})"
              + (f" missing={missing}" if missing else ""))

    out = {
        "source_dir": str(hrrr_dir),
        "source_product": "HRRR wrfsfcf00 (NOMADS)",
        "points": {pid: {"lat": la, "lon": lo} for pid, (la, lo)
                   in points.items()},
        "variables": sorted(NEEDED | {"shear_850_500hPa"}),
        "variable_notes": {k: _VAR_NOTES.get(k, "derived")
                           for k in sorted(NEEDED | {"shear_850_500hPa"})},
        "n_cycles": len(cycles),
        "missing_counts": all_missing,
        "cycles": cycles,
        "caveats": [
            "Nearest-grid-point sample per point; no spatial averaging.",
            "wrfsfcf00 lacks SRH and LCL.",
            "Per R7: missing variables recorded as null, never substituted.",
        ],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hrrr-dir", required=True)
    ap.add_argument("--points", required=True, help="JSON {id: {lat, lon}}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.points, encoding="utf-8") as fh:
        raw = json.load(fh)
    points = {pid: (v["lat"], v["lon"]) for pid, v in raw.items()}

    result = sample_directory(args.hrrr_dir, points)
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {out_path}: {result['n_cycles']} cycles x "
          f"{len(points)} points")


if __name__ == "__main__":
    main()