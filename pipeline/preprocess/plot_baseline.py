"""Baseline QA plot for CPU radar-preprocessing outputs.

Panels:
  1. Storm detections per volume over time (UTC) vs SPC tornado-report times.
  2. Histogram of tracked-cell motion speeds.
  3. Spatial map: storm-cell centroids (colored by max dBZ) + SPC report sites.

Usage:
  python plot_baseline.py --radar KOHX --date 20110427 \
      [--event 2011-04-27_superoutbreak]
Writes baseline_sanity_<date>.png next to the derived data.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.normpath(os.path.join(HERE, "..", "store"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar", default="KOHX")
    ap.add_argument("--date", default="20110427")
    ap.add_argument("--event", default="2011-04-27_superoutbreak")
    args = ap.parse_args()

    outdir = os.path.join(STORE, "derived", args.radar)
    storms = [json.loads(l) for l in open(os.path.join(outdir, f"storms_{args.date}.jsonl"))]
    tracks = [json.loads(l) for l in open(os.path.join(outdir, f"tracks_{args.date}.jsonl"))]

    pq = os.path.join(STORE, "labels", f"{args.event}_tornado_labels.parquet")
    reports = pd.read_parquet(pq) if os.path.exists(pq) else None

    fig, axes = plt.subplots(3, 1, figsize=(11, 12), gridspec_kw={"height_ratios": [2, 1.2, 2]})

    # Panel 1: detections per volume vs SPC report times
    ax = axes[0]
    ts = [datetime.strptime(s["utc"], "%Y-%m-%dT%H:%M:%SZ") for s in storms]
    counts = [s["n_storms"] for s in storms]
    ax.plot(ts, counts, "-", lw=1, color="tab:blue", label="storm cells detected / volume")
    ax.fill_between(ts, counts, alpha=0.25, color="tab:blue")
    if reports is not None:
        for off, lbl in ((timedelta(hours=1), "as UTC+1h"), (timedelta(0), "as UTC")):
            rts = [datetime.strptime(str(d)[:10], "%Y-%m-%d") + timedelta(hours=int(t[:2]), minutes=int(t[3:5])) + off
                   for d, t in zip(reports["date"], reports["time"])]
            ax.vlines(rts, 0, ax.get_ylim()[1] * 0.0 + max(counts) * 1.05,
                      color="tab:red", alpha=0.35 if off == timedelta(0) else 0.15,
                      lw=0.8, label=f"SPC tornado reports ({lbl})" if off == timedelta(0) else None)
    ax.set_ylabel("storm cells (>=35 dBZ, >=8 km$^2$)")
    ax.set_title(f"{args.radar} {args.date}: CPU baseline detections vs SPC tornado reports (UTC)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 2: motion speed histogram
    ax = axes[1]
    speeds = [sg["speed_kmh"] for tr in tracks for sg in tr["motion"]]
    ax.hist(speeds, bins=60, color="tab:green", alpha=0.8)
    ax.axvline(np.percentile(speeds, 50), color="k", ls="--",
               label=f"median {np.percentile(speeds, 50):.0f} km/h")
    ax.set_xlabel("tracked-cell motion speed (km/h)")
    ax.set_ylabel("segments")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 3: spatial map
    ax = axes[2]
    lons = [s["lon"] for rec in storms for s in rec["storms"]]
    lats = [s["lat"] for rec in storms for s in rec["storms"]]
    mx = [s["max_dbz"] for rec in storms for s in rec["storms"]]
    sc = ax.scatter(lons, lats, c=mx, s=6, cmap="turbo", vmin=35, vmax=70)
    plt.colorbar(sc, ax=ax, label="max dBZ")
    if reports is not None:
        ax.scatter(reports["slon"], reports["slat"], marker="^", s=22,
                   c="black", label="SPC tornado reports")
        ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.set_title("storm-cell centroids over the full day (KOHX 230 km clip)")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(outdir, f"baseline_sanity_{args.date}.png")
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()