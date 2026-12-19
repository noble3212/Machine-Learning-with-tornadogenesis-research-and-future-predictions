"""Enumerate NEXRAD Level-II volume files for a radar-day by timestamp probing.

Why: the `unidata-nexrad-level2` S3 bucket's LIST endpoint is intermittently
empty/degraded (observed 2026-12-16: identical prefix queries alternate between
full results and 0 keys; objects listed moments ago can 404 later — the bucket
was re-ingested 2025-07 and its frontend is flapping).  The DATA plane
(object GET) has been more reliable, so this module reconstructs the file list
by probing candidate timestamps directly.

Method:
  1. Probe the first hour of the UTC day at 1 s resolution (threaded ranged
     GETs) to find the first volume and its cadence.
  2. NEXRAD volume starts are near-regular within a VCP day.  Predict each
     subsequent volume as prev + cadence and verify in a +-WINDOW_S window.
     On a miss run, resynchronise by scanning forward at 1 s resolution
     (up to RESYNC_S) to find the next volume (handles maintenance gaps).
  3. Return sorted file URLs (no download).

Suffix candidates cover every archive generation seen in this bucket:
  *_V03.gz / *_V04.gz / *_V05.gz (gzipped legacy) and *_V05 / *_V06
  (uncompressed newer archives, no extension — e.g. 2024 KABR files).

Usage (module or CLI):
  python probe_day.py --date 2011-04-28 --radar KOHX [--suffix _V03.gz]
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import requests

S3 = "https://unidata-nexrad-level2.s3.amazonaws.com/"
SUFFIXES = ["_V03.gz", "_V06", "_V05.gz", "_V04.gz", "_V03", "_V05", "_V06.gz", ""]
WINDOW_S = 25          # +- seconds to verify a predicted volume time
RESYNC_S = 1800        # max forward scan (s) to find the next volume after a gap
THREADS = 24
TIMEOUT = 20


def _hm(t: int) -> str:
    return f"{t // 3600:02d}{(t // 60) % 60:02d}{t % 60:02d}"


def _probe(url: str, sess: requests.Session):
    try:
        r = sess.get(url, headers={"Range": "bytes=0-0"}, timeout=TIMEOUT)
        if r.status_code in (200, 206):
            return url
    except requests.RequestException:
        pass
    return None


def _probe_window(day: str, radar: str, t0: int, t1: int, suffix: str,
                  sess: requests.Session) -> list[str]:
    """Probe every second in [t0, t1); return hit URLs (suffix-aware)."""
    d = day.replace("-", "")
    urls = [f"{S3}{day}/{radar}/{radar}{d}_{_hm(t)}{suffix}" for t in range(t0, t1)]

    def one(u):
        return _probe(u, sess)

    with ThreadPoolExecutor(THREADS) as ex:
        return [r for r in ex.map(one, urls) if r]


def _first_suffix_hits(day: str, radar: str, sess: requests.Session,
                       horizon: int = 3600) -> tuple[str, list[str]]:
    """Scan the first hour; return (suffix, hits) for whichever suffix answers."""
    for suf in SUFFIXES:
        hits = _probe_window(day, radar, 0, horizon, suf, sess)
        if hits:
            return suf, sorted(hits)
    return "", []


def find_day_files(day: str, radar: str, verbose: bool = True) -> list[str]:
    """Return all volume file URLs for radar-day (UTC), or [] if none found."""
    sess = requests.Session()
    suf, hits = _first_suffix_hits(day, radar, sess)
    if not suf:
        if verbose:
            print(f"[probe] {radar} {day}: no volumes in first hour; giving up")
        return []
    if verbose:
        print(f"[probe] {radar} {day}: suffix {suf!r}; first-hour hits {len(hits)}")

    # estimate cadence from the first few volumes
    def secs(url: str) -> int:
        ts = url.split("_")[-1][:6]
        return int(ts[:2]) * 3600 + int(ts[2:4]) * 60 + int(ts[4:6])

    times = sorted(secs(u) for u in hits)
    if len(times) < 2:
        return hits
    deltas = [b - a for a, b in zip(times, times[1:]) if 0 < b - a < 1200]
    if not deltas:
        return hits
    cadence = min(deltas)  # most common tight cadence; volumes never overlap
    if verbose:
        print(f"[probe] cadence estimate {cadence}s from {len(times)} first-hour volumes")

    found = set(hits)
    last = times[-1]
    while last < 86400 - cadence:
        nxt = last + cadence
        lo, hi = max(0, nxt - WINDOW_S), min(86400, nxt + WINDOW_S + 1)
        window_hits = _probe_window(day, radar, lo, hi, suf, sess)
        if window_hits:
            for u in window_hits:
                found.add(u)
            last = max(secs(u) for u in window_hits)
        else:
            # gap (maintenance/outage): resync by scanning forward
            resync = _probe_window(day, radar, last + 1, min(86400, last + RESYNC_S), suf, sess)
            if not resync:
                break  # no more volumes today
            for u in resync:
                found.add(u)
            last = max(secs(u) for u in resync)
            if verbose:
                print(f"[probe] resynced after gap to {_hm(last)}")
    out = sorted(found)
    if verbose:
        print(f"[probe] {radar} {day}: found {len(out)} volume files")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--radar", required=True)
    args = ap.parse_args()
    for u in find_day_files(args.date, args.radar):
        print(u)


if __name__ == "__main__":
    main()