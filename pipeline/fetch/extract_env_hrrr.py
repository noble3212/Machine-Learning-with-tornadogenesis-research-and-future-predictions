"""Extract near-storm environment variables from an HRRR GRIB2 file.

Reads GRIB messages directly via the eccodes low-level API (avoids cfgrib
index ambiguities on multi-level NOMADS files such as wrfsfcf00, which
combine surface, isobaric, and layer diagnostics in one file).

Samples the nearest grid point to a target location and writes a JSON
summary of instability/shear/thermodynamic variables for a Phase-2 event.

Usage:
    python extract_env_hrrr.py --grib PATH --lat LAT --lon LON --out OUT.json
                               [--label TEXT]

Notes:
- HRRR on NOMADS starts 2014-07-30; earlier events need ERA5/NARR (future work).
- wrfsfcf00 carries CAPE/CIN/HLCY/max_vo diagnostics but NOT SRH or LCL;
  those require additional products (future fetch).
"""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import eccodes

# (shortName, typeOfLevel, level-or-None, output-name, units-note)
WANTED = [
    ("cape", "surface", None, "cape_surface", "J/kg, surface-based"),
    ("cape", "heightAboveGroundLayer", 0, "cape_hgl_0", "J/kg, 0-AGL layer"),
    ("cape", "pressureFromGroundLayer", 9000, "cape_pfgl_9k", "J/kg, 0-9 kft-ish AGL layer"),
    ("cin", "surface", None, "cin_surface", "J/kg"),
    ("cin", "pressureFromGroundLayer", 9000, "cin_pfgl_9k", "J/kg"),
    ("hlcy", "heightAboveGroundLayer", 1000, "hlcy_0_1km", "m2/s2, 0-1 km AGL helicity"),
    ("hlcy", "heightAboveGroundLayer", 3000, "hlcy_0_3km", "m2/s2, 0-3 km AGL helicity"),
    ("max_vo", "heightAboveGroundLayer", 1000, "max_vo_0_1km", "updraft proxy, max vertical velocity 0-1 km"),
    ("max_vo", "heightAboveGroundLayer", 2000, "max_vo_0_2km", "updraft proxy, max vertical velocity 0-2 km"),
    ("2t", "heightAboveGround", 2, "tmp_2m", "K"),
    ("2d", "heightAboveGround", 2, "dpt_2m", "K"),
    ("10u", "heightAboveGround", 10, "u_10m", "m/s"),
    ("10v", "heightAboveGround", 10, "v_10m", "m/s"),
    ("gust", "surface", None, "gust_surface", "m/s"),
    ("mslma", "meanSea", None, "mslp_analysis", "Pa"),
    ("sp", "surface", None, "surface_pressure", "Pa"),
    ("pwat", "atmosphereSingleLayer", None, "pwat", "kg/m2 precipitable water"),
    ("ltng", "atmosphere", None, "lightning", "flashes (product-dependent)"),
    # pressure-level wind/temp for deep-layer shear
    ("u", "isobaricInhPa", 850, "u_850", "m/s"),
    ("v", "isobaricInhPa", 850, "v_850", "m/s"),
    ("u", "isobaricInhPa", 500, "u_500", "m/s"),
    ("v", "isobaricInhPa", 500, "v_500", "m/s"),
    ("t", "isobaricInhPa", 850, "t_850", "K"),
    ("t", "isobaricInhPa", 500, "t_500", "K"),
    ("dpt", "isobaricInhPa", 850, "dpt_850", "K"),
]


def read_message(f):
    """Yield (keys_dict, values_array) for each GRIB message."""
    while True:
        msg = eccodes.codes_new_from_file(f, eccodes.CODES_PRODUCT_GRIB)
        if msg is None:
            return
        try:
            keys = {}
            for k in ("shortName", "typeOfLevel", "level", "step",
                      "validityDate", "validityTime", "dataDate", "dataTime",
                      "Nx", "Ny", "DxInMetres", "DyInMetres", "gridType"):
                if eccodes.codes_is_defined(msg, k):
                    v = eccodes.codes_get(msg, k)
                    keys[k] = float(v) if isinstance(v, float) else v
            vals = eccodes.codes_get_array(msg, "values")
            latlons = None
            if eccodes.codes_is_defined(msg, "latLonValues"):
                latlons = eccodes.codes_get_array(msg, "latLonValues")
            yield keys, vals, latlons
        finally:
            eccodes.codes_release(msg)


def nearest_index(latlons, lat, lon):
    """latlons: flat [lat0, lon0, elev0, lat1, lon1, elev1, ...] in data
    scan order (NOMADS HRRR convention: 3 values per grid point)."""
    n = len(latlons) // 3
    best, bidx = None, None
    coslat = math.cos(math.radians(lat))
    for k in range(n):
        la = latlons[3 * k]
        lo = latlons[3 * k + 1]
        # wrap-safe longitude difference (grid may use 0-360 convention)
        dlo = ((lo - lon + 180.0) % 360.0) - 180.0
        d = (la - lat) ** 2 + (dlo * coslat) ** 2
        if best is None or d < best:
            best, bidx = d, k
    return bidx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grib", required=True)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--init", default=None,
                    help="cycle initialization time YYYY-MM-DDTHH:00:00Z "
                         "(default: derived from GRIB validity minus step)")
    args = ap.parse_args()

    grib_path = Path(args.grib)
    results = {}
    grid_info = None
    valid_time = None
    step_hours = None

    with open(grib_path, "rb") as f:
        for keys, vals, latlons in read_message(f):
            sn = keys.get("shortName")
            tol = keys.get("typeOfLevel")
            lvl = keys.get("level")
            for w_sn, w_tol, w_lvl, out_name, note in WANTED:
                if sn != w_sn or tol != w_tol:
                    continue
                if w_lvl is not None and lvl != float(w_lvl):
                    continue
                if latlons is None:
                    raise RuntimeError("message lacks latLonValues")
                idx = nearest_index(latlons, args.lat, args.lon)
                if grid_info is None:
                    grid_info = {
                        "gridType": str(keys.get("gridType", "?")),
                        "Nx": int(keys["Nx"]) if "Nx" in keys else None,
                        "Ny": int(keys["Ny"]) if "Ny" in keys else None,
                        "Dx_m": float(keys["DxInMetres"]) if "DxInMetres" in keys else None,
                        "sampled_lat": float(latlons[3 * idx]),
                        "sampled_lon": float(latlons[3 * idx + 1]),
                        "index": idx,
                    }
                # decode validity time and forecast step
                vd, vt = keys.get("validityDate"), keys.get("validityTime")
                if vd is not None:
                    y = int(vd // 10000)
                    mo = int((vd // 100) % 100)
                    d = int(vd % 100)
                    hh = int(vt // 100)
                    mi = int(vt % 100)
                    valid_time = f"{y:04d}-{mo:02d}-{d:02d}T{hh:02d}:{mi:02d}:00Z"
                if "step" in keys and step_hours is None:
                    step_hours = float(keys["step"])
                v = vals[idx]
                results[out_name] = {"value": float(v), "note": note,
                                     "grib": f"{sn}/{tol}/lvl={lvl}"}

    if "u_850" in results and "u_500" in results:
        du = results["u_850"]["value"] - results["u_500"]["value"]
        dv = results["v_850"]["value"] - results["v_500"]["value"]
        results["bulk_shear_850_500hPa"] = {
            "value": math.hypot(du, dv),
            "note": "m/s, |u850-v850 - (u500-v500)| magnitude (derived)",
            "grib": "derived",
        }

    # init/valid/forecast-hour bookkeeping: for f00 analyses init == valid;
    # for forecast files init = valid - step. Explicit --init overrides.
    init_time = None
    forecast_hour = None
    if args.init:
        init_time = args.init
        if valid_time and step_hours is not None:
            from datetime import datetime as _dt
            vt_ = _dt.fromisoformat(valid_time.replace("Z", "+00:00"))
            it_ = _dt.fromisoformat(init_time.replace("Z", "+00:00"))
            forecast_hour = (vt_ - it_).total_seconds() / 3600.0
    elif valid_time and step_hours is not None:
        from datetime import datetime as _dt, timedelta as _td
        vt_ = _dt.fromisoformat(valid_time.replace("Z", "+00:00"))
        it_ = vt_ - _td(hours=step_hours)
        init_time = it_.strftime("%Y-%m-%dT%H:%M:%SZ")
        forecast_hour = step_hours

    out = {
        "source_file": str(grib_path),
        "source_product": "HRRR wrfsfcf00 (NOMADS)",
        "init_time": init_time,
        "forecast_hour": forecast_hour,
        "valid_time": valid_time,
        "target_location": {"lat": args.lat, "lon": args.lon},
        "label": args.label,
        "grid": grid_info,
        "variables": results,
        "extracted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "caveats": [
            "Nearest-grid-point sample; no spatial averaging.",
            "wrfsfcf00 lacks SRH and LCL; fetch additional HRRR products for those.",
            "HRRR NOMADS archive starts 2014-07-30; 2011/2013 events need ERA5/NARR.",
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_path}")
    print(json.dumps({k: round(v["value"], 2) for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    main()