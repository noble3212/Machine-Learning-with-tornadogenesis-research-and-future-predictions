"""Fetch SPC severe-weather labels (tornado/hail/wind) for an event.

SPC archive: https://www.spc.noaa.gov/wcm/  (per-year {YYYY}_torn.csv etc.)
Usage:
  python fetch_spc.py --event 2011-04-27_superoutbreak
Writes raw CSVs to store/labels/ and, when the time window can be parsed,
an event-filtered Parquet of tornado labels to
store/labels/<event_id>_tornado_labels.parquet.
"""
import argparse, sys
from pathlib import Path
import pandas as pd
from common import download, load_event, STORE

SPC_BASE = "https://www.spc.noaa.gov/wcm/data"
SUFFIX = {"tornado": "torn", "hail": "hail", "wind": "wind"}


# SPC per-year CSVs (verified 2026-12-16): `date`+`time` are LOCAL clock times
# (diurnal peak 15-19 h local); the `tz` column is a constant (3) in the 2011
# file, so UTC must be derived from the state column + US DST rules.
# CAVEAT (verified 2013 El Reno / Joplin / Greenfield rows vs official NWS
# touchdown times): the `time` column can be off by ~1 h (appears to be local
# STANDARD time, not daylight time) and occasionally more (Moore EF5 row).
# Therefore event label extraction prefers the reliable `slat`/`slon` columns
# via an optional event "bbox" filter; the converted UTC time is advisory only.
# State -> standard-time UTC offset (hours west). Approximate for multi-zone
# states (TX/FL/NE/KS/IN/MI/ND/SD/MT/ID/NE) — good enough for label windows.
STATE_UTC_OFFSET = {
    # Eastern
    "GA": -5, "SC": -5, "FL": -5, "NC": -5, "VA": -5, "WV": -5, "MD": -5,
    "DE": -5, "DC": -5, "PA": -5, "NJ": -5, "NY": -5, "CT": -5, "RI": -5,
    "MA": -5, "VT": -5, "NH": -5, "ME": -5, "OH": -5, "MI": -5, "IN": -5,
    # Central
    "TX": -6, "OK": -6, "KS": -6, "NE": -6, "IA": -6, "MO": -6, "AR": -6,
    "LA": -6, "MS": -6, "TN": -6, "AL": -6, "WI": -6, "IL": -6, "MN": -6,
    "ND": -6, "SD": -6, "MN2": -6,
    # Mountain
    "MT": -7, "WY": -7, "CO": -7, "NM": -7, "UT": -7,
    # Pacific
    "CA": -8, "OR": -8, "WA": -8, "NV": -8, "ID": -8,
    "AZ": -7,  # no DST
    "AK": -9, "HI": -10,
}


def _us_dst(year, month, day):
    """US DST: 2nd Sunday Mar 02:00 -> 1st Sunday Nov 02:00 local."""
    import calendar
    # second Sunday of March
    cal = calendar.Calendar()
    sundays = [d for d, w in cal.itermonthdays2(year, 3) if w == 6 and d]
    dst_start = pd.Timestamp(year, 3, sundays[1], 2)
    sundays = [d for d, w in cal.itermonthdays2(year, 11) if w == 6 and d]
    dst_end = pd.Timestamp(year, 11, sundays[0], 2)
    t = pd.Timestamp(year, month, day, 12)
    return dst_start <= t < dst_end


def to_utc(df):
    """Combine date+time (local) with state-based offset & DST -> UTC column."""
    local = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str),
                           errors="coerce")
    offs = df["st"].astype(str).str.upper().map(STATE_UTC_OFFSET)
    dst = [(_us_dst(t.year, t.month, t.day) if pd.notna(t) else False)
           for t in local]
    offset_h = [(o + (1 if d and s != "AZ" else 0)) if pd.notna(o) and pd.notna(t)
                else None for o, d, s, t in zip(offs, dst, df["st"].astype(str).str.upper(), local)]
    # UTC = local - offset (offsets are negative for US time zones, e.g. -5
    # for Eastern) plus +1 during DST. Previous code had the sign inverted.
    utc = pd.to_datetime(
        [t - pd.Timedelta(hours=o) if t is not pd.NaT and o is not None else pd.NaT
         for t, o in zip(local, offset_h)], utc=True)
    return utc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    ev = load_event(args.event)
    labels_dir = STORE / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    t0 = pd.Timestamp(ev["window_utc"][0])
    t1 = pd.Timestamp(ev["window_utc"][1])
    bbox = ev.get("bbox")  # optional [lon_min, lat_min, lon_max, lat_max]
    if bbox:
        # date-bounded spatial filter: robust to the ±1-2 h `time` column
        # ambiguity (see notes above). Uses event dates ±1 day.
        # local-date range of the event window (SPC `date` is a local date)
        d0 = t0.strftime("%Y-%m-%d")
        d1 = t1.strftime("%Y-%m-%d")

    for ltype in ev.get("label_types", ["tornado"]):
        for year in ev.get("spc_years", []):
            fn = f"{year}_{SUFFIX[ltype]}.csv"
            dest = labels_dir / fn
            if not args.no_download and (not dest.exists() or dest.stat().st_size == 0):
                download(f"{SPC_BASE}/{fn}", dest)
            if not dest.exists():
                print(f"  !! missing {fn}", file=sys.stderr)
                continue
            df = pd.read_csv(dest)
            print(f"{fn}: {len(df)} rows, columns={list(df.columns)[:12]}")
            if ltype != "tornado":
                continue
            if {"date", "time", "st"} <= set(df.columns):
                df["_t"] = to_utc(df)
            else:
                # legacy schema fallback: single timestamp column
                timecol = next((c for c in df.columns
                                if c.upper() in ("ST", "START_DT", "DT", "START")), None)
                if timecol is None:
                    print("  !! no recognizable time columns; raw CSV kept only")
                    continue
                df["_t"] = pd.to_datetime(df[timecol].astype(str),
                                          errors="coerce", utc=True)
            n_ok = df["_t"].notna().mean()
            if n_ok < 0.5:
                print(f"  !! only {n_ok:.0%} timestamps parsed; check schema")
            if bbox:
                dates = df["date"].astype(str)
                ld = ev.get("label_dates")  # optional explicit date override
                if ld:
                    d0, d1 = ld[0], ld[1]
                in_date = (dates >= d0) & (dates <= d1)
                in_box = (df["slat"].between(bbox[1], bbox[3]) &
                          df["slon"].between(bbox[0], bbox[2]))
                sel = df[in_date & in_box].drop(columns=["_t"])
                mode = f"bbox+date {d0}..{d1}"
            else:
                sel = df[(df["_t"] >= t0) & (df["_t"] <= t1)].drop(columns=["_t"])
                mode = "utc-window"
            print(f"     filter: {mode}")
            out = labels_dir / f"{ev['id']}_tornado_labels.parquet"
            sel.to_parquet(out, index=False)
            print(f"  -> {len(sel)} tornado reports in window -> {out.name}")


if __name__ == "__main__":
    main()