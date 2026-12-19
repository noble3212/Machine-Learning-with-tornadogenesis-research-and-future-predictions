r"""Create a compressed backup of severe-storm-project into ../backups/.

Standing user rule: backup after changes, watch disk space.

Exclusions (large / regenerable data; same rules as v1-v10 backups):
  *.gz, *.grib2, *.npz, files matching _V0\d (raw radar archives),
  viewer/, store/radar/, __pycache__/, *.pyc, model checkpoints > 5 MB
  are kept only if small (model.pt files are ~1.5 MB, so kept).

Usage:  python make_backup.py [vN]     (default: next free version)
"""
from __future__ import annotations

import fnmatch
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
BACKUPS = os.path.normpath(os.path.join(HERE, "..", "backups"))
ROOT_NAME = "severe-storm-project"

EXCLUDE_DIRS = {"viewer", "__pycache__", ".git", "venv311"}
EXCLUDE_REL_PREFIX = (os.path.join("pipeline", "store", "radar"),)
EXCLUDE_GLOBS = ("*.gz", "*.grib2", "*.npz", "*_V0[0-9]*")


def excluded(rel):
    parts = rel.replace("\\", "/").split("/")
    if any(p in EXCLUDE_DIRS for p in parts):
        return True
    if any(rel.startswith(p) or rel.replace("\\", "/").startswith(p)
           for p in EXCLUDE_REL_PREFIX):
        return True
    base = parts[-1]
    return any(fnmatch.fnmatch(base, g) for g in EXCLUDE_GLOBS)


def next_version(date_str):
    pat = re.compile(re.escape(f"{ROOT_NAME}_{date_str}") + r"_v(\d+)\.zip$")
    best = 0
    if os.path.isdir(BACKUPS):
        for f in os.listdir(BACKUPS):
            m = pat.match(f)
            if m:
                best = max(best, int(m.group(1)))
    return best + 1


def main():
    import datetime
    date_str = datetime.date.today().isoformat()
    if len(sys.argv) > 1:
        v = sys.argv[1]
    else:
        v = f"v{next_version(date_str)}"
    out = os.path.join(BACKUPS, f"{ROOT_NAME}_{date_str}_{v}.zip")
    if os.path.exists(out):
        out = out[:-4] + f"_b{datetime.datetime.now():%H%M%S}.zip"
    os.makedirs(BACKUPS, exist_ok=True)
    n, total = 0, 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for dirpath, dirnames, filenames in os.walk(HERE):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
            for f in filenames:
                full = os.path.join(dirpath, f)
                try:
                    rel = os.path.relpath(full, HERE)
                except ValueError:
                    # Windows device-name entries (e.g. a stray "NUL" file)
                    print(f"  SKIP {os.path.relpath(dirpath, HERE)}/{f}: unresolvable path")
                    continue
                if excluded(rel) or rel == os.path.basename(__file__):
                    continue
                try:
                    zf.write(full, os.path.join(ROOT_NAME, rel))
                    n += 1
                    total += os.path.getsize(full)
                except OSError as e:
                    print(f"  SKIP {rel}: {e}")
    mb = os.path.getsize(out) / 1e6
    print(f"wrote {out}: {n} files ({total / 1e6:.1f} MB raw -> {mb:.1f} MB)")
    if mb > 200:
        print("WARNING: backup larger than 200 MB - review exclusions/disk space")


if __name__ == "__main__":
    main()