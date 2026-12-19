"""Phase 2 — tornadic vs non-tornadic STORM-TRACK dataset.

For each event: ONNX/DirectML storm-core segmentation of every volume ->
Hungarian+IoU tracking (ml/tracking.py) -> per-track structural features ->
conservative SPC tornado-report labeling. Event-level separation is preserved
and recorded (the U-Net trained on KOHX 2011 only; KTLX 2013 and KDMX 2024
are held-out events for Phase 2).

Per-track features (all from the model's own predicted cores + raw radar):
  n_scans, duration_min, motion_kmh, area_mean/max/trend (km^2, km^2/hr),
  ref_max (dBZ) + trend, vel_max, vel_min, rotation proxy (vel_max-vel_min).

VEL CAVEAT (documented, not hidden): the stored VEL grid is a MAX-composite,
so vel_min is only meaningful where no outbound velocities were projected —
the rotation proxy is therefore a lower bound on true couplet strength.
A min-composite/dual-composite upgrade is a listed follow-up.

Labeling (conservative; SPC time column has a documented ~1 h ambiguity and
one known-bad row):
  report candidate times = {to_utc(local, tz), -1 h, 0 h, +1 h} plus, for the
  Moore-event mag-5 row, the official touchdown 2013-05-21T00:03Z (event JSON).
  report location = start, midpoint, and end of the reported tornado path.
  label  1 (tornadic):     any track point <= TORN_KM of a report point AND
                           <= LABEL_WIN_MIN of a candidate time
  label -1 (ambiguous):    spatial match (<= TORN_KM) without temporal match,
                           or temporal match but 40-80 km away (different cell?)
  label  0 (non-tornadic): no report within 80 km at any candidate time
  Ambiguous tracks are stored but excluded from class-balanced evaluation.

Outputs:
  store/ml/phase2/tracks_<RADAR><DATE>.npz   per-track features + labels
  store/ml/phase2/summary.json               counts, class medians, caveats

Usage: python phase2_dataset.py [--events KOHX20110427 ...] [--device 0]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PIPE, "fetch"))
sys.path.insert(0, os.path.join(PIPE, "gpu"))

import tracking  # noqa: E402
import dml  # noqa: E402
from dataset_build import MLDIR, read_meta  # noqa: E402
from train_segmenter import load_norm_stats, load_volume, pad8  # noqa: E402
from fetch_spc import to_utc  # noqa: E402

P2DIR = os.path.join(MLDIR, "phase2")
HALF = 230.0                      # km grid half-width (461 cells @ 1 km)
KM_LAT = 110.574                  # km per degree latitude (approx)
PROB_THRESHOLD = 0.5

# event registry: role = which side of the U-Net train/held-out boundary
EVENTS = {
    "KOHX20110427": dict(radar="KOHX", date="20110427", role="train",
                         labels="2011-04-27_superoutbreak_tornado_labels.parquet"),
    "KOHX20110428": dict(radar="KOHX", date="20110428", role="train",
                         labels="2011-04-27_superoutbreak_tornado_labels.parquet"),
    "KTLX20130520": dict(radar="KTLX", date="20130520", role="heldout",
                         labels="2013-05-20_moore_ef5_tornado_labels.parquet",
                         official_times={"2013-05-21T00:03:00Z"}),
    "KDMX20240521": dict(radar="KDMX", date="20240521", role="heldout",
                         labels="2024-05-21_greenfield_ia_tornado_labels.parquet"),
    "KDMX20230331": dict(radar="KDMX", date="20230331", role="heldout",
                         labels="2023-03-31_iowa_outbreak_tornado_labels.parquet"),
    "KOHX20211211": dict(radar="KOHX", date="20211211", role="heldout",
                         labels="2021-12-11_ky_outbreak_tornado_labels.parquet"),
    "KDGX20190418": dict(radar="KDGX", date="20190418", role="heldout",
                         labels="2019-04-18_se_outbreak_tornado_labels.parquet"),
}

TORN_KM = 40.0        # spatial match radius track-point <-> report path point
NEG_KM = 80.0         # beyond this, a track counts as non-tornadic
LABEL_WIN_MIN = 120.0  # temporal match window (covers the ~1 h time ambiguity)
TIME_OFFSET_CANDIDATES_H = (-1.0, 0.0, 1.0)

FEAT_NAMES = [
    "n_scans", "duration_min", "motion_kmh",
    "area_mean", "area_max", "area_trend",
    "ref_max_max", "ref_trend",
    "vel_max_max", "vel_min_min", "rot_max",
]
# --mc mode adds dual-pol/SW features (see volume_component_stats):
FEAT_NAMES_MC_EXTRA = [
    "sw_ring_max",      # max spectrum width in the core ring (turbulence)
    "sw_core_mean",     # mean SW inside the core
    "zdr_core_max",     # max ZDR in core (large drops / hail signature)
    "zdr_core_min",     # min ZDR in core
    "rho_core_min",     # min correlation coefficient in core (debris proxy)
]


def feat_names(mc):
    return FEAT_NAMES + (FEAT_NAMES_MC_EXTRA if mc else [])


def mc_paths(eid):
    """(_mc volume dir, mc5 onnx, mc norm stats) for --mc mode."""
    cfg = EVENTS[eid]
    vdir = os.path.join(MLDIR, "volumes", cfg["radar"], cfg["date"] + "_mc")
    onnx_path = os.path.join(MLDIR, "unet_stormcore_mc5.onnx")
    stats_path = os.path.join(MLDIR, "norm_stats_mc.json")
    return vdir, onnx_path, stats_path


def km_to_cell(kx, ky):
    return int(round(HALF - ky)), int(round(kx + HALF))


def segment_event(recs, stats, device, mc=False, mc_onnx=None, mc_stats=None):
    """Run the exported U-Net over event volumes; return list of uint8 masks.

    mc=True uses the 5-channel model (REF/VEL/SW/ZDR/RHO, norm_stats_mc).
    Chunk size 32: ORT-DML silently corrupts tail outputs for single batches
    larger than ~115 volumes (mc5_deployment_results.json / README Phase 1E).
    """
    if mc:
        onnx_path = mc_onnx
        from mc_experiment import CHANNEL_SETS, load_volume as mc_load
        chans = CHANNEL_SETS["full"]
        loader = lambda rec: mc_load(rec, chans, mc_stats)  # noqa: E731
        B = 32
    else:
        onnx_path = os.path.join(MLDIR, "unet_stormcore.onnx")
        loader = load_volume
        B = 8
    sess = dml.get_session(onnx_path, device_id=device)
    preds = []
    t0 = time.time()
    for i in range(0, len(recs), B):
        xs = []
        for rec in recs[i:i + B]:
            x, _m = loader(rec)
            xs.append(pad8(x)[None])
        x = np.concatenate(xs, axis=0).astype(np.float32)
        out = sess.run(None, {"x": x})[0]
        for j in range(len(xs)):
            prob = 1.0 / (1.0 + np.exp(-out[j, 0]))
            preds.append((prob[:461, :461] >= PROB_THRESHOLD).astype(np.uint8))
    print(f"    segmented {len(preds)} volumes in {time.time() - t0:.1f}s")
    return preds


def _finite(a):
    return a[np.isfinite(a)]


def volume_component_stats(pred, ref, vel, sw=None, zdr=None, rho=None):
    """Label predicted cores; per component:
    (area, ref_max, vel_max, vel_min, rot [, sw_ring_max, sw_core_mean,
     zdr_core_max, zdr_core_min, rho_core_min] when dual-pol arrays given).
    """
    mc = sw is not None
    lab, n = ndimage.label(pred, structure=np.ones((3, 3), dtype=bool))
    stats = {}
    if n == 0:
        return lab, stats
    st = ndimage.generate_binary_structure(2, 2)
    for cid in range(1, n + 1):
        m = lab == cid
        area = int(m.sum())
        rv = _finite(ref[m])
        ref_max = float(rv.max()) if rv.size else np.nan
        ring = ndimage.binary_dilation(m, st, iterations=2)
        wv = _finite(vel[ring])
        if wv.size:
            vmax, vmin = float(wv.max()), float(wv.min())
            rot = vmax - vmin
        else:
            vmax = vmin = rot = np.nan
        row = [area, ref_max, vmax, vmin, rot]
        if mc:
            swr = _finite(sw[ring])
            swc = _finite(sw[m])
            zc = _finite(zdr[m])
            rc = _finite(rho[m])
            row += [
                float(swr.max()) if swr.size else np.nan,
                float(swc.mean()) if swc.size else np.nan,
                float(zc.max()) if zc.size else np.nan,
                float(zc.min()) if zc.size else np.nan,
                float(rc.min()) if rc.size else np.nan,
            ]
        stats[cid] = tuple(row)
    return lab, stats


def point_features(lab, cstats, kx, ky):
    """Structural features at one track point; NaN row if no core nearby."""
    row, col = km_to_cell(kx, ky)
    cid = 0
    if 0 <= row < lab.shape[0] and 0 <= col < lab.shape[1]:
        cid = int(lab[row, col])
    if cid == 0:
        # centroid of a concave blob can fall outside it; search a small window
        found = None
        for r in range(1, 5):
            ys, xs = np.nonzero(lab[max(0, row - r):row + r + 1,
                                    max(0, col - r):col + r + 1])
            if ys.size:
                found = int(lab[max(0, row - r):row + r + 1,
                                max(0, col - r):col + r + 1][ys[0], xs[0]])
                break
        if found is None:
            w = len(next(iter(cstats.values()))) if cstats else 5
            return [np.nan] * w
        cid = found
    vals = cstats.get(cid)
    if vals is None:
        w = len(next(iter(cstats.values()))) if cstats else 5
        return [np.nan] * w
    return list(vals)


def _slope_hours(times_min, vals):
    ok = np.isfinite(vals)
    if ok.sum() < 3:
        return np.nan
    t = times_min[ok]
    t = (t - t[0]) / 60.0
    if t.max() - t.min() < 1e-9:
        return np.nan
    return float(np.polyfit(t, vals[ok], 1)[0])


def track_features(geom, lab_per_vol, cstats_per_vol, utcs):
    """Aggregate per-track structural features (length = len(FEAT_NAMES)).

    Also returns padded per-point series (Phase 2 precursor research):
      pts_feat  (n_tracks, max_pts, n_feat) float32, NaN-padded
      pts_tmin  (n_tracks, max_pts) float32, minutes from EVENT-START
                (same time origin as label_tracks / rep_dt_min), NaN-padded
    """
    rows = []
    per_pt_all, tmin_all, km_all = [], [], []
    for g in geom:
        pts = g["pts"]
        ts = g["ts"]
        births, lasts = g["birth"], g["last"]
        per_pt = [point_features(lab_per_vol[t], cstats_per_vol[t], kx, ky)
                  for (kx, ky), t in zip(pts, ts)]
        width = len(per_pt[0]) if per_pt else 5
        cols = list(zip(*per_pt)) if per_pt else [[]] * width
        tmins = np.array([(utcs[t] - utcs[0]).total_seconds() / 60.0
                          for t in ts])
        arrs = [np.array(c, float) for c in cols]
        areas, refmax, vmax, vmin, rot = arrs[:5]
        extras = arrs[5:]  # sw_ring_max, sw_core_mean, zdr_max, zdr_min, rho_min
        # motion: median point-to-point speed
        if len(pts) >= 2:
            P = np.array(pts)
            dts = np.array([(utcs[b] - utcs[a]).total_seconds() / 3600.0
                            for a, b in zip(ts[:-1], ts[1:])])
            with np.errstate(invalid="ignore", divide="ignore"):
                speeds = np.hypot(*(P[1:] - P[:-1]).T) / dts
            motion = float(np.nanmedian(speeds)) if np.isfinite(speeds).any() else np.nan
        else:
            motion = np.nan
        k = min(5, len(pts))

        def agg(a, fn):
            return fn(a) if np.isfinite(a).any() else np.nan

        row = [
            len(pts),
            (utcs[lasts] - utcs[births]).total_seconds() / 60.0,
            motion,
            agg(areas, np.nanmean),
            agg(areas, np.nanmax),
            _slope_hours(tmins[-k:], areas[-k:]) if areas.size else np.nan,
            agg(refmax, np.nanmax),
            _slope_hours(tmins, refmax) if refmax.size else np.nan,
            agg(vmax, np.nanmax),
            agg(vmin, np.nanmin),
            agg(rot, np.nanmax),
        ]
        if extras:  # dual-pol aggregates
            swr, swc, zc_max, zc_min, rc_min = extras
            row += [agg(swr, np.nanmax), agg(swc, np.nanmean),
                    agg(zc_max, np.nanmax), agg(zc_min, np.nanmin),
                    agg(rc_min, np.nanmin)]
        rows.append(row)
        per_pt_all.append(np.array(per_pt, dtype=np.float32)
                          if per_pt else np.zeros((0, width), np.float32))
        tmin_all.append(np.array(tmins, dtype=np.float32))
        km_all.append(np.array(pts, dtype=np.float32)
                      if pts else np.zeros((0, 2), np.float32))
    feat_arr = np.array(rows, dtype=np.float64)
    maxn = max((a.shape[0] for a in per_pt_all), default=1)
    # NOTE: per-point width differs from the aggregate width — the per-point
    # series carries only (area, ref_max, vel_max, vel_min, rot[, +5 dual-pol])
    width = next((a.shape[1] for a in per_pt_all if a.shape[1] > 0),
                 feat_arr.shape[1])
    pts_feat = np.full((len(geom), maxn, width), np.nan, dtype=np.float32)
    pts_tmin = np.full((len(geom), maxn), np.nan, dtype=np.float32)
    pts_km = np.full((len(geom), maxn, 2), np.nan, dtype=np.float32)
    for i, (a, t, kk) in enumerate(zip(per_pt_all, tmin_all, km_all)):
        pts_feat[i, : a.shape[0]] = a
        pts_tmin[i, : t.shape[0]] = t
        pts_km[i, : kk.shape[0]] = kk
    return feat_arr, pts_feat, pts_tmin, pts_km


def load_reports(labels_path, radar_lat, radar_lon, official_times):
    """SPC report points (km grid) + candidate UTC times."""
    import pandas as pd
    df = pd.read_parquet(labels_path)
    df["_utc"] = to_utc(df)
    kx_lon = 111.320 * np.cos(np.radians(radar_lat))
    reports = []
    for _, r in df.iterrows():
        pts_km = []
        for lat, lon in ((r["slat"], r["slon"]),
                         ((r["slat"] + r["elat"]) / 2, (r["slon"] + r["elon"]) / 2),
                         (r["elat"], r["elon"])):
            if pd.isna(lat) or pd.isna(lon):
                continue
            pts_km.append(((lon - radar_lon) * kx_lon, (lat - radar_lat) * KM_LAT))
        times = []
        if pd.notna(r["_utc"]):
            t0 = r["_utc"].to_pydatetime()
            if t0.tzinfo is not None:
                t0 = t0.replace(tzinfo=None)
            for off in TIME_OFFSET_CANDIDATES_H:
                times.append(t0 + timedelta(hours=off))
        for ot in (official_times or ()):
            times.append(datetime.fromisoformat(ot.replace("Z", "")))
        if pts_km and times:
            reports.append(dict(pts=pts_km, times=times, mag=int(r["mag"])
                                if pd.notna(r["mag"]) else 0,
                                st=str(r["st"])))
    return reports


def label_tracks(feat, geom, reports, utcs):
    """Conservative tornadic/non-tornadic/ambiguous labeling (see module doc)."""
    labels = np.zeros(len(geom), dtype=np.int8)
    rep_idx = np.full(len(geom), -1, dtype=np.int32)
    rep_d = np.full(len(geom), np.nan)
    rep_dt = np.full(len(geom), np.nan)
    for i, g in enumerate(geom):
        pts = np.array(g["pts"])
        tmins = np.array([(utcs[t] - utcs[0]).total_seconds() / 60.0
                          for t in g["ts"]])
        best = None   # (d, dt, idx)
        for j, rep in enumerate(reports):
            R = np.array(rep["pts"])                     # (3, 2) km
            # min distance track-point <-> report path point
            d = np.min(np.hypot(pts[:, None, 0] - R[None, :, 0],
                                pts[:, None, 1] - R[None, :, 1]))
            if best is None or d < best[0]:
                # temporal: min |track scan time - candidate time|
                dt = np.inf
                for tc in rep["times"]:
                    tcm = (tc - utcs[0]).total_seconds() / 60.0
                    dt = min(dt, float(np.min(np.abs(tmins - tcm))))
                if best is None or d < best[0] or (d == best[0] and dt < best[1]):
                    best = (float(d), dt, j)
        if best is None:
            continue
        d, dt, j = best
        rep_idx[i], rep_d[i], rep_dt[i] = j, d, dt
        if d <= TORN_KM and dt <= LABEL_WIN_MIN:
            labels[i] = 1
        elif d <= TORN_KM or (d <= NEG_KM and dt <= LABEL_WIN_MIN):
            labels[i] = -1
    return labels, rep_idx, rep_d, rep_dt


def run_event(eid, cfg, device, mc=False):
    print(f"[{eid}]{' [mc]' if mc else ''} loading volumes")
    if mc:
        vdir, mc_onnx, mc_stats_path = mc_paths(eid)
        with open(mc_stats_path, encoding="utf-8") as fh:
            mc_stats = json.load(fh)
    else:
        vdir = os.path.join(MLDIR, "volumes", cfg["radar"], cfg["date"])
        mc_onnx = mc_stats = None
    files = sorted(glob.glob(os.path.join(vdir, "*.npz")))
    recs = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            meta = read_meta(z)
        recs.append({"file": os.path.basename(f), "path": f, **meta})
    recs.sort(key=lambda r: r["utc"])
    utcs = [datetime.strptime(r["utc"], "%Y-%m-%dT%H:%M:%SZ") for r in recs]
    radar_lat, radar_lon = recs[0]["lat"], recs[0]["lon"]
    print(f"[{eid}] {len(recs)} volumes, radar ({radar_lat}, {radar_lon})")

    stats = load_norm_stats()
    preds = segment_event(recs, stats, device, mc=mc, mc_onnx=mc_onnx,
                          mc_stats=mc_stats)

    # per-volume component stats from RAW moments (features, not model input)
    lab_per_vol, cstats_per_vol = [], []
    for rec, pred in zip(recs, preds):
        with np.load(rec["path"]) as z:
            ref, vel = z["ref"], z["vel"]
            sw = z["sw"] if mc else None
            zdr = z["zdr"] if mc else None
            rho = z["rho"] if mc else None
        lab, cs = volume_component_stats(pred, ref, vel, sw, zdr, rho)
        lab_per_vol.append(lab)
        cstats_per_vol.append(cs)

    print(f"[{eid}] tracking")
    res = tracking.track_hungarian(preds, utcs, return_geometry=True)
    geom = res.pop("geometry")
    feat, pts_feat, pts_tmin, pts_km = track_features(
        geom, lab_per_vol, cstats_per_vol, utcs)

    labels_path = os.path.join(PIPE, "store", "labels", cfg["labels"])
    reports = load_reports(labels_path, radar_lat, radar_lon,
                           cfg.get("official_times"))
    labels, rep_idx, rep_d, rep_dt = label_tracks(feat, geom, reports, utcs)

    os.makedirs(P2DIR, exist_ok=True)
    out = os.path.join(P2DIR, f"tracks_{eid}{'_mc' if mc else ''}.npz")
    np.savez_compressed(out,
                        labels=labels, feat=feat,
                        feat_names=np.array(feat_names(mc)),
                        rep_idx=rep_idx, rep_d_km=rep_d, rep_dt_min=rep_dt,
                        births=np.array([g["birth"] for g in geom]),
                        lasts=np.array([g["last"] for g in geom]),
                        role=np.array(cfg["role"]),
                        utc=np.array([u.isoformat() for u in utcs]),
                        pts_feat=pts_feat, pts_tmin=pts_tmin,
                        pts_km=pts_km)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    n_amb = int((labels == -1).sum())
    print(f"[{eid}] tracks={len(geom)} tornadic={n_pos} non={n_neg} ambiguous={n_amb}"
          f"  reports={len(reports)}")
    return dict(event=eid, role=cfg["role"], n_volumes=len(recs),
                n_tracks=len(geom), tornadic=n_pos, nontornadic=n_neg,
                ambiguous=n_amb, n_reports=len(reports), out=os.path.basename(out))


def summarize(per_event, mc=False):
    # class-median features per event (held-out view for the summary)
    for e in per_event:
        z = np.load(os.path.join(P2DIR, e["out"]))
        labels, feat = z["labels"], z["feat"]
        names = [str(s) for s in z["feat_names"]]
        med = {}
        for cls, name in ((1, "tornadic"), (0, "nontornadic")):
            m = labels == cls
            if m.sum() == 0:
                continue
            med[name] = {names[k]: round(float(np.nanmedian(feat[m, k])), 3)
                         for k in range(feat.shape[1])}
        e["class_feature_medians"] = med
    summary = {
        "built_utc": datetime.utcnow().isoformat() + "Z",
        "labeling": {"torn_km": TORN_KM, "neg_km": NEG_KM,
                     "window_min": LABEL_WIN_MIN,
                     "time_candidates_h": list(TIME_OFFSET_CANDIDATES_H),
                     "note": "SPC time column ambiguous ~1h; Moore mag-5 row "
                             "additionally matched to official 2013-05-21T00:03Z"},
        "vel_caveat": "VEL grid is max-composite; vel_min/rotation proxy is a "
                      "lower bound on true velocity-couplet strength",
        "events": per_event,
    }
    if mc:
        summary["mc_note"] = (
            "5-channel segmentation (unet_stormcore_mc5.onnx, KTLX 2013 train); "
            "KTLX20130520 segmentation is IN-SAMPLE for that model, KDMX20240521 "
            "held-out. Extra features: sw_ring_max, sw_core_mean, zdr_core_max, "
            "zdr_core_min, rho_core_min (rho_core_min = debris proxy). "
            "No environmental (HRRR/ERA5) variables joined yet: HRRR starts "
            "2014-07-30, so 2011/2013 events need ERA5/NARR (follow-up); the "
            "2024-05-21 HRRR wrfsfcf00 file is already in store/hrrr/."
        )
    path = os.path.join(P2DIR, "summary_mc.json" if mc else "summary.json")
    # Merge with any existing summary so per-event runs don't clobber other
    # events' entries (replace same-id entries, append new ones).
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                old = json.load(fh)
            by_id = {e["event"]: e for e in old.get("events", [])}
            for e in per_event:
                by_id[e["event"]] = e
            summary["events"] = [by_id[k] for k in sorted(by_id)]
        except (ValueError, KeyError):
            pass
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="*", default=list(EVENTS))
    ap.add_argument("--device", type=int, default=dml.DML_DEVICE)
    ap.add_argument("--mc", action="store_true",
                    help="multi-channel mode: _mc volumes, 5-channel model, "
                         "dual-pol track features (KTLX/KDMX only)")
    args = ap.parse_args()
    per_event = []
    for eid in args.events:
        cfg = EVENTS[eid]
        if args.mc and not os.path.isdir(os.path.join(
                MLDIR, "volumes", cfg["radar"], cfg["date"] + "_mc")):
            print(f"[{eid}] skipped: no _mc volume build for {cfg['radar']} "
                  f"{cfg['date']}")
            continue
        per_event.append(run_event(eid, cfg, args.device, mc=args.mc))
    summarize(per_event, mc=args.mc)


if __name__ == "__main__":
    main()