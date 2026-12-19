"""Track C deliverable — build a self-contained HTML storm-event viewer.

Plays back the full 2024-05-21 KDMX radar event: reflectivity tiles
(pre-rendered PNG, NWS-style dBZ colormap) with model-detected storm cores,
greedy centroid tracks, and SPC tornado report markers overlaid client-side.

No server needed: one HTML file with embedded base64 tiles. Clearly labeled
as an experimental research product (not NWS warnings).

Usage:
  python build_viewer.py                      # 2024-05-21 default (val split)
  python build_viewer.py --radar KDMX --date 20230331 --suffix _mc \
      --labels 2023_torn.csv --out ../viewer/storm_viewer_20230331_kdmx.html
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
from dataset_build import MLDIR, STORE, read_meta  # noqa: E402

N = 461
HALF = 230.0
KM_PER_DEG_LAT = 111.2

# NWS-style reflectivity colormap anchors: (dbz, (r,g,b))
CM = [
    (-10.0, (8, 12, 24)), (5.0, (8, 12, 24)),
    (10.0, (36, 76, 122)), (20.0, (44, 138, 82)), (30.0, (36, 108, 48)),
    (40.0, (250, 216, 40)), (50.0, (240, 120, 30)), (60.0, (220, 40, 40)),
    (70.0, (200, 60, 200)), (80.0, (250, 240, 250)),
]


def dbz_to_rgb(ref):
    img = np.zeros((N * N, 3), dtype=np.uint8)
    vals = ref.ravel()
    fin = np.isfinite(vals)
    v = np.clip(vals, -10, 80)
    xs = np.array([c[0] for c in CM])
    rs = np.array([c[1] for c in CM], dtype=float)
    idx = np.searchsorted(xs, v) - 1
    idx = np.clip(idx, 0, len(CM) - 2)
    x0, x1 = xs[idx], xs[idx + 1]
    t = np.clip((v - x0) / np.maximum(x1 - x0, 1e-6), 0, 1)[:, None]
    cols = rs[idx] * (1 - t) + rs[idx + 1] * t
    img[fin] = cols[fin].astype(np.uint8)
    return img.reshape(N, N, 3)


def png_data_url(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def centroids_km(pred, min_cells=4):
    from scipy import ndimage
    lab, n = ndimage.label(pred, structure=np.ones((3, 3), dtype=bool))
    out = []
    if n == 0:
        return out
    sizes = np.bincount(lab.ravel())
    for i in range(1, n + 1):
        if sizes[i] >= min_cells:
            ys, xs = np.nonzero(lab == i)
            out.append((float(xs.mean() - HALF), float(HALF - ys.mean())))
    return out


def track_polylines(preds, min_len=8, gate_km=15.0):
    """Greedy nearest-centroid tracking; return polylines of px coords."""
    active, tracks = [], []  # active: [kx, ky, pts]
    for t, pred in enumerate(preds):
        cur = centroids_km(pred)
        used, new_active = set(), []
        for (kx, ky) in cur:
            best, bestd = None, gate_km
            for j, tr in enumerate(active):
                d = math.hypot(kx - tr[0], ky - tr[1])
                if d < bestd:
                    best, bestd = j, d
            if best is not None:
                tr = active[best]
                tr[0], tr[1] = kx, ky
                tr[2].append((t, kx, ky))
                new_active.append(tr)
                used.add(best)
            else:
                new_active.append([kx, ky, [(t, kx, ky)]])
        for j, tr in enumerate(active):
            if j not in used and len(tr[2]) >= min_len:
                tracks.append(tr[2])
        for tr in new_active:
            if tr not in active:
                pass
        active = new_active
    for tr in active:
        if len(tr[2]) >= min_len:
            tracks.append(tr[2])
    tracks.sort(key=len, reverse=True)
    polys = []
    for pts in tracks[:60]:
        polys.append([[round(t, 1), round(kx + HALF, 1), round(HALF - ky, 1)]
                      for (t, kx, ky) in pts])
    return polys


def spc_markers(lat0, lon0, csv_path, date_str, max_km=250.0):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df = df[(df.yr == int(date_str[:4])) & (df.mo == int(date_str[4:6]))
            & (df.dy == int(date_str[6:]))]
    kmlon = 111.2 * math.cos(math.radians(lat0))
    out = []
    for _, row in df.iterrows():
        dy = (row.slat - lat0) * KM_PER_DEG_LAT
        dx = (row.slon - lon0) * kmlon
        if math.hypot(dx, dy) <= max_km:
            out.append({"x": round(float(row.slon - lon0) * kmlon + HALF, 1),
                        "y": round(HALF - float(row.slat - lat0) * KM_PER_DEG_LAT, 1),
                        "mag": int(row.get("mag", 0) or 0),
                        "time": str(row.get("time", ""))})
    return out


HTML_TMPL = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
 body{{background:#11141c;color:#dde;font:14px/1.4 system-ui;margin:0}}
 #wrap{{max-width:980px;margin:0 auto;padding:12px}}
 canvas{{background:#000;border:1px solid #333;image-rendering:pixelated;
   width:100%;max-width:720px;aspect-ratio:1;display:block}}
 .row{{display:flex;gap:10px;align-items:center;margin:8px 0;flex-wrap:wrap}}
 button,select{{background:#26304a;color:#dde;border:1px solid #445;
   border-radius:6px;padding:6px 12px;cursor:pointer}}
 input[type=range]{{flex:1;min-width:200px}}
 .note{{color:#9ab;font-size:12px;margin-top:10px}}
 label{{user-select:none}}
 h1{{font-size:17px}} .warn{{color:#fc6}}
</style></head><body><div id="wrap">
<h1>__H1__
 <span class="warn">(experimental research product — not an NWS warning)</span></h1>
<canvas id="cv" width="461" height="461"></canvas>
<div class="row"><button id="play">&#9654; Play</button>
<select id="spd"><option value="6">0.5x</option><option value="3" selected>1x</option>
<option value="1.5">2x</option><option value="0.7">4x</option></select>
<span id="tlabel"></span></div>
<div class="row"><input type="range" id="scrub" min="0" max="N" value="0" step="1"></div>
<div class="row">
<label><input type="checkbox" id="lyC" checked> detected cores</label>
<label><input type="checkbox" id="lyT" checked> tracks</label>
<label><input type="checkbox" id="lyS" checked> SPC tornado reports</label>
<label><input type="checkbox" id="lyG"> GT mask (45 dBZ label)</label>
</div>
<div class="note">__NOTE__</div>
</div>
<script>
const TILES = __TILES__;
const CORES = __CORES__;      // per volume: [[x,y],...]
const TRACKS = __TRACKS__;    // [[ [t,x,y],... ],...]
const REPORTS = __REPORTS__;  // [[x,y,mag],...]
const TIMES = __TIMES__;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const imgs = TILES.map(s => { const i = new Image(); i.src = s; return i; });
let cur = 0, timer = null;
function draw() {{
  const im = imgs[cur];
  if (im.complete) ctx.drawImage(im, 0, 0, 461, 461);
  if (document.getElementById('lyG').checked) {{
    ctx.fillStyle = 'rgba(0,255,180,0.25)';
    for (const [x, y] of CORES[cur].gt) ctx.fillRect(x, y, 1, 1);
  }}
  if (document.getElementById('lyC').checked) {{
    ctx.fillStyle = '#ffee33';
    for (const [x, y] of CORES[cur].pred) {{
      ctx.beginPath(); ctx.arc(x, y, 3, 0, 7); ctx.fill();
    }}
  }}
  if (document.getElementById('lyT').checked) {{
    ctx.lineWidth = 1.4;
    for (const tr of TRACKS) {{
      let prev = null;
      ctx.beginPath(); let started = false;
      for (const [t, x, y] of tr) {{
        if (t <= cur) {{
          if (!started) {{ ctx.moveTo(x, y); started = true; }}
          else ctx.lineTo(x, y);
          prev = [x, y];
        }}
      }}
      ctx.strokeStyle = 'rgba(120,200,255,0.55)'; ctx.stroke();
    }}
  }}
  if (document.getElementById('lyS').checked) {{
    for (const [x, y, mag] of REPORTS) {{
      ctx.beginPath(); ctx.arc(x, y, 4 + mag, 0, 7);
      ctx.strokeStyle = mag >= 4 ? '#fff' : '#ff5050'; ctx.lineWidth = 2; ctx.stroke();
    }}
  }}
  document.getElementById('tlabel').textContent =
    TIMES[cur] + '  (' + (cur + 1) + '/' + TIMES.length + ')';
  document.getElementById('scrub').value = cur;
}}
function step() {{ cur = (cur + 1) % TIMES.length; draw(); }}
document.getElementById('play').onclick = function () {{
  if (timer) {{ clearInterval(timer); timer = null; this.innerHTML = '&#9654; Play'; }}
  else {{ timer = setInterval(step, 1000 / parseFloat(document.getElementById('spd').value));
         this.innerHTML = '&#10074;&#10074; Pause'; }}
}};
document.getElementById('scrub').oninput = function () {{ cur = +this.value; draw(); }};
for (const id of ['lyC', 'lyT', 'lyS', 'lyG'])
  document.getElementById(id).onchange = draw;
imgs.forEach(i => i.onload = () => {{ if (imgs.filter(x => x.complete).length === 1) draw(); }});
draw();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "viewer",
                                                  "storm_viewer_20240521_kdmx.html"))
    ap.add_argument("--radar", default=None,
                    help="build from a volumes dir instead of the 2024 val split")
    ap.add_argument("--date", default=None)
    ap.add_argument("--suffix", default="", help="volume-dir suffix, e.g. _mc")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--labels", default="2024_torn.csv",
                    help="SPC per-year CSV name in store/labels/")
    args = ap.parse_args()

    if args.radar:
        import glob as _glob
        vdir = os.path.join(MLDIR, "volumes", args.radar,
                            args.date + args.suffix)
        files = sorted(_glob.glob(os.path.join(vdir, "*.npz")))
        if not files:
            raise SystemExit(f"no npz volumes in {vdir}")
        recs = []
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                meta = read_meta(z)
            recs.append({"file": os.path.basename(f), "path": f, **meta})
        recs.sort(key=lambda r: r["utc"])
        # GPU segmentation with the deployed mc5 model (DML device 0)
        from phase2_dataset import segment_event
        with open(os.path.join(MLDIR, "norm_stats_mc.json"), encoding="utf-8") as fh:
            mc_stats = json.load(fh)
        preds = segment_event(recs, None, args.device, mc=True,
                              mc_onnx=os.path.join(MLDIR, "unet_stormcore_mc5.onnx"),
                              mc_stats=mc_stats)
        from datetime import datetime as _dt
        utcs = np.array([_dt.strptime(r["utc"], "%Y-%m-%dT%H:%M:%SZ")
                         for r in recs])
        title = (f"{args.radar} {args.date[:4]}-{args.date[4:6]}-{args.date[6:]} "
                 f"storm-core research viewer")
        note = (f"Reflectivity (dBZ, NWS-style colors) from NEXRAD Level-II "
                f"{args.radar}; yellow dots = storm cores predicted by the "
                f"Phase-1E 5-channel U-Net (REF+VEL+ZDR+RHO, DirectML "
                f"inference); lines = centroid tracks; red/white circles = "
                f"SPC tornado reports that day. Grid 461 km, 1 km cells. "
                f"Labels are algorithmic (REF&ge;45 dBZ, &ge;9 cells), not "
                f"survey truth.")
    else:
        with open(os.path.join(MLDIR, "splits.json"), encoding="utf-8") as fh:
            splits = json.load(fh)
        recs = splits["val"]
        for r in recs:
            r["path"] = os.path.join(MLDIR, "volumes", r["radar"], r["date"], r["file"])
        rec0 = recs[0]
        with np.load(rec0["path"]) as z:
            meta = read_meta(z)
        pn = np.load(os.path.join(MLDIR, "preds_val_20240521.npz"))
        preds, utcs = pn["preds"], pn["utc"]
        assert len(preds) == len(recs), "preds/recs length mismatch"
        title = "KDMX 2024-05-21 storm-core research viewer"
        note = ("Reflectivity (dBZ, NWS-style colors) from NEXRAD Level-II "
                "KDMX; yellow dots = storm cores predicted by the Phase-1B "
                "U-Net (held-out event, val Dice 0.95); lines = centroid "
                "tracks; red/white circles = SPC tornado reports that day. "
                "Radar center: 41.73N 93.72W; grid 461 km, 1 km cells. "
                "Labels are algorithmic (REF&ge;45 dBZ, &ge;9 cells), not "
                "survey truth.")
    rec0 = recs[0]
    with np.load(rec0["path"]) as z:
        meta = read_meta(z)
    lat0, lon0 = meta["lat"], meta["lon"]

    tiles, core_list, times = [], [], []
    for i, rec in enumerate(recs):
        with np.load(rec["path"]) as z:
            ref = z["ref"]
            gt = z["mask"]
        tiles.append(png_data_url(dbz_to_rgb(ref)))
        gtp = np.argwhere(gt == 1)
        core_list.append({
            "pred": [[round(x - HALF + HALF, 1), round(HALF - y + 0.0, 1)]
                     for (x, y) in
                     [(cx + HALF, HALF - cy) for (cx, cy) in centroids_km(preds[i])]],
            "gt": [[int(x), int(y)] for (y, x) in gtp[::3]],  # subsample GT dots
        })
        times.append(utcs[i][11:16] + "Z" if isinstance(utcs[i], str) else str(utcs[i]))
    times = [str(u) for u in utcs]

    polys = track_polylines(preds)
    reports = spc_markers(lat0, lon0, os.path.join(STORE, "labels", args.labels),
                          args.date or "20240521")

    html = (HTML_TMPL
            .replace("__TILES__", json.dumps(tiles))
            .replace("__CORES__", json.dumps(core_list))
            .replace("__TRACKS__", json.dumps(polys))
            .replace("__REPORTS__", json.dumps([[r["x"], r["y"], r["mag"]] for r in reports]))
            .replace("__TIMES__", json.dumps(times))
            .replace("__TITLE__", title)
            .replace("__H1__", title)
            .replace("__NOTE__", note)
            .replace('max="N"', f'max="{len(recs) - 1}"'))
    # template uses {{ }} escaping; we substitute with .replace, not .format
    html = html.replace("{{", "{").replace("}}", "}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {args.out}  ({os.path.getsize(args.out) / 1e6:.1f} MB, "
          f"{len(recs)} volumes, {len(polys)} tracks, {len(reports)} SPC reports)")


if __name__ == "__main__":
    main()