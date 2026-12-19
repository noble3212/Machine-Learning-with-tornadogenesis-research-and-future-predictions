"""Fetch HRRR analysis/forecast grib2 files for an event's time window.

Source: public AWS bucket `noaa-hrrr-bdp-pds` (anonymous HTTPS GET; listing works
but is dominated by bufrsnd keys, so we construct keys directly instead).

Bucket layout (verified 2026-12-16, data starts 2014-07-30):
  hrrr.YYYYMMDD/conus/hrrr.tHHz.<product>.grib2
Products confirmed present (Content-Length 200):
  wrfsfcf00   surface fields, ~147 MB   (CAPE, CIN, LCL, reflectivity col., etc.)
  wrfnatf00   native (model) levels f00, ~719 MB  (w/h/q by level, reflectivity)
  wrfnatf01   native levels f01
  wrfnatf06   native levels f06
  wrfsubhf00  sub-hourly surface, ~55 MB
NOTE: pre-2014-07-30 events (e.g. 2011, 2013) have NO HRRR here; use
ERA5/NARR reanalysis or later events instead. The fetcher reports this.

Usage:
  python fetch_hrrr.py --event 2024-05-21_greenfield --list
  python fetch_hrrr.py --event 2024-05-21_greenfield --product wrfsfcf00
  python fetch_hrrr.py --event 2024-05-21_greenfield --product wrfsfcf00 --hours 6
Files land in store/hrrr/<event_id>/ with manifest entries.
"""
import argparse
import requests
from common import download, load_event

S3 = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
HRRR_START = "2014-07-30"
DEFAULT_PRODUCT = "wrfsfcf00"


def head_ok(url):
    try:
        return requests.head(url, timeout=30).status_code == 200
    except requests.RequestException:
        return False


def cycles_for_window(ev):
    """Hourly HRRR cycles (UTC hour strings) covering the event window."""
    t0, t1 = ev["window_utc"]
    from datetime import datetime, timedelta, timezone
    a = datetime.fromisoformat(t0.replace("Z", "+00:00"))
    b = datetime.fromisoformat(t1.replace("Z", "+00:00"))
    # include one cycle before t0 and the cycle containing t1
    a = a.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    out = []
    t = a
    while t <= b:
        out.append(t)
        t += timedelta(hours=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--product", default=DEFAULT_PRODUCT,
                    help="one of: wrfsfcf00 wrfnatf00 wrfnatf01 wrfnatf06 wrfsubhf00")
    ap.add_argument("--hours", type=int, default=0,
                    help="cap number of cycles (0 = all in window)")
    args = ap.parse_args()

    ev = load_event(args.event)
    day0 = ev["window_utc"][0][:10]
    if day0 < HRRR_START:
        print(f"NOTE: {args.event} ({day0}) predates HRRR availability on this bucket "
              f"({HRRR_START}). HRRR fetches will be skipped; use ERA5/NARR for this event.")

    cycles = cycles_for_window(ev)
    if args.hours:
        cycles = cycles[: args.hours]

    total_mb = {"wrfsfcf00": 147, "wrfnatf00": 719, "wrfnatf01": 719,
                "wrfnatf06": 719, "wrfsubhf00": 55}.get(args.product, 150)
    est_mb = total_mb * len(cycles)
    print(f"{args.event}: {len(cycles)} cycle(s), product={args.product}, "
          f"~{est_mb} MB estimated")

    from common import STORE
    dest_dir = STORE / "hrrr" / ev["id"]

    for t in cycles:
        ymd = t.strftime("%Y%m%d")
        key = f"hrrr.{ymd}/conus/hrrr.t{t:%H}z.{args.product}.grib2"
        dest = dest_dir / f"hrrr.{ymd}_t{t:%H}z_{args.product}.grib2"
        url = S3 + key
        if dest.exists() and dest.stat().st_size > 0:
            print("   skip (exists):", dest.name)
            continue
        if args.list:
            ok = head_ok(url)
            print(f"   {'OK ' if ok else '404'} {key}")
            continue
        if not head_ok(url):
            print(f"   404 {key} -- not in archive, skipping")
            continue
        download(url, dest)
        print("   fetched", dest.name)


if __name__ == "__main__":
    main()