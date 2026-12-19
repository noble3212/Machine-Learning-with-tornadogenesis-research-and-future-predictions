"""Window-limited KDMX download for 2023-03-31 Iowa outbreak (third event).

fetch_nexrad.py takes keys[:max_files] in TIME order (morning first), which is
wrong for the 17Z-00Z event window. This script instead filters the already
verified LIST keys in store/scout_20230331_keys.json to the event window
(2023-03-31 17:00:00Z .. 2023-04-01 00:00:00Z) and downloads only those via
common.download (skip-if-exists, manifest recorded).

Usage: python fetch_window_kdmx_20230331.py
"""
import json, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
PIPE = HERE.parents[2]  # store/scripts/<this> -> store -> pipeline
sys.path.insert(0, str(PIPE / "fetch"))
from common import download, STORE  # noqa: E402

S3 = "https://unidata-nexrad-level2.s3.amazonaws.com/"
RADAR = "KDMX"
T0, T1 = "20230331_170000", "20230401_000000"


def vol_time(key):
    m = re.search(r"(\d{8}_\d{6})_V0\d$", key)
    return m.group(1) if m else ""


def main():
    keys = json.loads((STORE / "scout_20230331_keys.json").read_text())[RADAR]
    sel = sorted(k for k in keys if T0 <= vol_time(k) < T1 and "_MDM" not in k)
    print(f"{RADAR}: {len(sel)} volumes in window {T0}..{T1}")
    dest_dir = STORE / "radar" / RADAR
    t_start = time.time()
    n_new, n_skip, total_bytes = 0, 0, 0
    for i, k in enumerate(sel, 1):
        dest = dest_dir / k.split("/")[-1]
        if dest.exists() and dest.stat().st_size > 0:
            n_skip += 1
            print(f"[{i}/{len(sel)}] skip {dest.name}", flush=True)
            continue
        download(S3 + k, dest)
        n_new += 1
        total_bytes += dest.stat().st_size
        rate = total_bytes / max(time.time() - t_start, 1) / 1e6
        print(f"[{i}/{len(sel)}] fetched {dest.name} "
              f"({dest.stat().st_size/1e6:.1f} MB, {rate:.1f} MB/s)", flush=True)
    print(f"DONE: {n_new} new, {n_skip} skipped, "
          f"{total_bytes/1e9:.2f} GB new, {time.time()-t_start:.0f} s")


if __name__ == "__main__":
    main()