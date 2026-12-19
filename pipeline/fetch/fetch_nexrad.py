"""Fetch NEXRAD Level-II base data for an event's radars/time window.

Source: public AWS bucket `unidata-nexrad-level2` (anonymous HTTPS listing + GET).
NOTE: the old `noaa-nexrad-level2` bucket was deprecated 2025-09-01 and now
returns 403; the archive moved to Unidata's bucket (Unidata blog, Aug 2025).
Object keys: `YYYY-MM-DD/RADAR/RADARyyyymmdd_hhmmss_V03.gz` (legacy, gzipped)
or `YYYY/MM/DD/RADAR/RADARyyyymmdd_hhmmss_V06` (newer, uncompressed).

The bucket's LIST endpoint is intermittently empty/degraded (2026-12-16:
identical prefix queries alternate between full results and 0 keys), so:
  * list_prefix() retries with backoff, and
  * `--probe` (or an empty listing) falls back to timestamp probing of the
    data plane via probe_day.find_day_files().

Usage:
  python fetch_nexrad.py --event 2011-04-27_superoutbreak --list          # preview
  python fetch_nexrad.py --event 2011-04-27_superoutbreak --max-files 40  # download
  python fetch_nexrad.py --event 2011-04-28_day2 --probe                  # probe+download
Files land in store/radar/<radar>/ with manifest entries.
"""
import argparse, re, sys, time
import xml.etree.ElementTree as ET
import requests
from common import download, load_event

S3 = "https://unidata-nexrad-level2.s3.amazonaws.com/"
S3_LIST = "https://s3.amazonaws.com/unidata-nexrad-level2/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
LIST_TRIES = 12          # listing retries before falling back to probing
LIST_PAUSE = 2.0


def _is_level2_key(k: str) -> bool:
    """Accept gzipped legacy archives and extensionless V05/V06 files."""
    return k.endswith(".gz") or re.search(r"_V0\d$", k) is not None


def list_prefix(prefix, tries=LIST_TRIES, pause=LIST_PAUSE, verbose=False):
    """List keys under an S3 prefix (public, anonymous) with retries.

    The endpoint intermittently returns 0 keys for valid prefixes; retry with
    backoff.  Returns [] only after `tries` attempts (caller may then probe).
    """
    for attempt in range(1, tries + 1):
        try:
            keys, token = [], None
            while True:
                params = {"prefix": prefix, "max-keys": "1000"}
                if token:
                    params["continuation-token"] = token
                r = requests.get(S3_LIST, params=params, timeout=60)
                r.raise_for_status()
                root = ET.fromstring(r.content)
                for c in root.findall(NS + "Contents"):
                    keys.append(c.find(NS + "Key").text)
                t = root.find(NS + "NextContinuationToken")
                if t is None or t.text is None:
                    if keys:
                        return keys
                    break
                token = t.text
            if keys:
                return keys
        except requests.RequestException as e:
            if verbose:
                print(f"    list attempt {attempt}: {type(e).__name__}")
        time.sleep(pause)
    return []


def filename_time(key):
    m = re.search(r"_(\d{8})_(\d{6})", key)
    return (m.group(1) + m.group(2)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-files", type=int, default=20,
                    help="per-radar download cap (smoke test: keep small)")
    ap.add_argument("--radar", help="limit to one radar")
    ap.add_argument("--probe", action="store_true",
                    help="enumerate by timestamp probing (data plane) instead of LIST")
    ap.add_argument("--list-tries", type=int, default=LIST_TRIES)
    args = ap.parse_args()

    ev = load_event(args.event)
    day = ev["window_utc"][0][:10].replace("-", "/")
    radars = [args.radar] if args.radar else ev["radars"]

    from probe_day import find_day_files

    for radar in radars:
        prefix = f"{day}/{radar}/"
        keys = [] if args.probe else list_prefix(prefix, tries=args.list_tries)
        mode = "listing"
        if args.probe or not keys:
            if not args.probe:
                print(f"{radar}: listing empty after {args.list_tries} tries -> probing data plane")
            urls = find_day_files(ev["window_utc"][0][:10], radar)
            keys = [u[len(S3):] for u in urls]
            mode = "probe"
        keys = [k for k in keys if _is_level2_key(k)]
        keys.sort(key=lambda k: filename_time(k) or k)
        print(f"{radar}: {len(keys)} Level-II files under {prefix} [{mode}]")
        if args.list:
            for k in keys[:5]:
                print("   ", k)
            if len(keys) > 5:
                print(f"    ... +{len(keys)-5} more")
            continue
        for k in keys[: args.max_files]:
            dest = STORE_RADAR / radar / k.split("/")[-1]
            if dest.exists() and dest.stat().st_size > 0:
                continue
            download(S3 + k, dest)
            print("   fetched", dest.name, flush=True)


if __name__ == "__main__":
    from common import STORE
    STORE_RADAR = STORE / "radar"
    main()