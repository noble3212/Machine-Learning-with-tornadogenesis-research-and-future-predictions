"""Phase 2 (Priority 4) — tornadogenesis PRECURSOR baselines.

Question: do structural CHANGES in the ~hour before a tornado report carry
predictive information, i.e. can a model keyed on PRE-anchor data perform
close to whole-track aggregate features (which implicitly see post-anchor
structure)?

Method (simple baselines only, per the standing rule):
  For each track (mc events; ambiguous tracks excluded):
    anchor_t  = SPC report candidate time (absolute, minutes from event
                start — same origin as pts_tmin) closest to any track scan,
                recomputed from the labels parquet (the npz rep_dt_min is
                only the |dt| magnitude)
              = midpoint of the track's own time span for non-tornadic
                tracks (PSEUDO-ANCHOR; documented bias: non-tornadic tracks
                are anchored where tornadic ones are not)
    early window = track points with pts_tmin < anchor_t (>= 2 points)
  Early-window precursor features (pre-anchor only):
    rot_slope, ref_slope, area_slope   (polyfit slopes over early points)
    rot_max_jump                        (max consecutive-point rot increase)
    n_early, early_span_min
  ML: 3-event leave-one-event-out balanced logistic regression on
    (a) FEAT11 whole-track aggregates  (reference — sees post-anchor data)
    (b) early-window precursors only   (strictly pre-anchor)
    (c) FEAT11 + early precursors
  Metrics: AUC, POD/FAR/CSI, ECE, per-fold. Plus descriptive pre/post
  report deltas for tornadic tracks (rot/ref/area, +/-30 min windows).

Interpretation rule: if (b) approaches (a), pre-anchor structure carries
real lead-time signal; if (b) << (a), the aggregate advantage comes from
post-anchor (possibly tornadogenesis-already-underway) structure.

Output: store/ml/phase2/precursor_results.json
Usage: python phase2_precursors.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P2DIR = os.path.join(HERE, "..", "store", "ml", "phase2")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from phase2_baseline import prf  # noqa: E402

MC_EVENTS = ["KTLX20130520", "KDMX20240521", "KDMX20230331",
             "KOHX20211211", "KDGX20190418"]
# original 3-event training set for the replication test (Task 1)
ORIGINAL3 = ["KTLX20130520", "KDMX20240521", "KDMX20230331"]
# events added by the data-expansion cycle; tested against ORIGINAL3
NEW_EVENTS = ["KOHX20211211", "KDGX20190418"]
N_BASE = 11
# per-point column order (pts_feat[..., k]):
PP = ["area", "ref_max", "vel_max", "vel_min", "rot",
      "sw_ring_max", "sw_core_mean", "zdr_core_max", "zdr_core_min",
      "rho_core_min"]
ROT_K, REF_K, AREA_K = PP.index("rot"), PP.index("ref_max"), PP.index("area")
EARLY_NAMES = ["rot_slope", "ref_slope", "area_slope",
               "rot_max_jump", "n_early", "early_span_min"]


def _slope(t, v):
    ok = np.isfinite(t) & np.isfinite(v)
    if ok.sum() < 3:
        return np.nan
    tt = t[ok] - t[ok][0]
    if tt.max() - tt.min() < 1e-9:
        return np.nan
    return float(np.polyfit(tt, v[ok], 1)[0])


def early_features(z, i, anchor):
    """Pre-anchor structural-change features for one track."""
    t = z["pts_tmin"][i]
    f = z["pts_feat"][i]
    m = np.isfinite(t) & (t < anchor)
    t, f = t[m], f[m]
    if len(t) < 2:
        return [np.nan] * len(EARLY_NAMES)
    rot = f[:, ROT_K]
    jump = np.nan
    if len(t) >= 2:
        d = np.diff(rot)
        d = d[np.isfinite(d)]
        if d.size:
            jump = float(d.max())
    return [_slope(t, f[:, ROT_K]), _slope(t, f[:, REF_K]),
            _slope(t, f[:, AREA_K]), jump, float(len(t)),
            float(t.max() - t.min())]


def load_event(eid):
    """Anchors: for tornadic tracks the SPC report candidate time (absolute,
    minutes from event start) closest to any track scan — same selection rule
    as phase2_dataset.label_tracks. rep_dt_min in the npz is only the |dt|
    magnitude, NOT the absolute anchor, so candidate times are recomputed
    from the labels parquet via phase2_dataset.load_reports.
    Non-tornadic/ambiguous anchors: track time-span midpoint (pseudo)."""
    from datetime import datetime
    from phase2_dataset import EVENTS, load_reports
    z = np.load(os.path.join(P2DIR, f"tracks_{eid}_mc.npz"))
    labels = z["labels"]
    keep = labels != -1
    utcs = [datetime.fromisoformat(str(s)) for s in z["utc"]]
    cfg = EVENTS[eid]
    # radar lat/lon from the first built volume meta
    import glob
    vf = sorted(glob.glob(os.path.join(
        HERE, "..", "store", "ml", "volumes", cfg["radar"],
        cfg["date"] + "_mc", "*.npz")))[0]
    with np.load(vf, allow_pickle=False) as zv:
        import json as _json
        meta = zv["meta"]
        s = meta.item() if meta.size == 1 else meta
        if isinstance(s, bytes):
            s = s.decode("utf-8")
        meta = _json.loads(s)
    reports = load_reports(os.path.join(HERE, "..", "store", "labels",
                                        cfg["labels"]),
                           meta["lat"], meta["lon"], cfg.get("official_times"))
    # candidate report times in minutes from event start, per report index
    cand_min = [[(tc - utcs[0]).total_seconds() / 60.0 for tc in r["times"]]
                for r in reports]
    tmin = z["pts_tmin"]
    anchors = np.full(len(labels), np.nan)
    for i in np.nonzero(keep & (labels == 1) & (z["rep_idx"] >= 0))[0]:
        j = int(z["rep_idx"][i])
        if j >= len(cand_min):
            continue
        t = tmin[i][np.isfinite(tmin[i])]
        if t.size == 0:
            continue
        # candidate closest to ANY track scan time (labeling-consistent)
        pairs = min(((abs(a - tt), a) for a in cand_min[j] for tt in t))
        anchors[i] = pairs[1]
    # pseudo-anchor for everything else: midpoint of the track time span
    finite_t = np.isfinite(tmin)
    for i in np.nonzero(keep & ~np.isfinite(anchors))[0]:
        t = tmin[i][finite_t[i]]
        if t.size >= 2:
            anchors[i] = float(t.min() + (t.max() - t.min()) / 2.0)
    early = np.array([early_features(z, i, anchors[i])
                      if np.isfinite(anchors[i]) else [np.nan] * len(EARLY_NAMES)
                      for i in range(len(labels))])
    return dict(z=z, labels=labels, keep=keep, anchors=anchors, early=early,
                feat=z["feat"], names=[str(s) for s in z["feat_names"]])


def ece(y, prob, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, n_bins - 1)
    err, tot = 0.0, len(y)
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            err += m.sum() * abs(float(np.mean(y[m])) - float(np.mean(prob[m])))
    return round(err / tot, 4)


def build_matrix(datasets, test_eid, group):
    """Concatenated (X, y) for train/test with median imputation."""
    tr = [d for d in datasets if d_event(d) != test_eid]
    te = [d for d in datasets if d_event(d) == test_eid][0]
    def cols(d):
        f = d["feat"][d["keep"]]
        e = d["early"][d["keep"]]
        if group == "feat11":
            return f[:, :N_BASE]
        if group == "early":
            return e
        return np.hstack([f[:, :N_BASE], e])
    Xtr, ytr = cols(tr[0]), tr[0]["labels"][tr[0]["keep"]]
    for d in tr[1:]:
        Xtr = np.vstack([Xtr, cols(d)])
        ytr = np.concatenate([ytr, d["labels"][d["keep"]]])
    Xte, yte = cols(te), te["labels"][te["keep"]]
    # usable = finite anchor early features (pre-anchor data exists)
    ok_tr = np.isfinite(Xtr).all(axis=1)
    ok_te = np.isfinite(Xte).all(axis=1)
    X0 = np.vstack([Xtr[ok_tr], Xte[ok_te]])
    med = np.nanmedian(X0, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for X in (Xtr, Xte):
        bad = ~np.isfinite(X)
        for k in np.unique(np.where(bad)[1]) if bad.any() else []:
            X[bad[:, k], k] = med[k]
    return (Xtr[ok_tr], ytr[ok_tr], Xte[ok_te], yte[ok_te],
            int((~ok_tr).sum()), int((~ok_te).sum()))


def _event_of(d):
    return d["_eid"]


def d_event(d):
    return d["_eid"]


def evaluate(datasets, out, protocol="both"):
    folds = []
    if protocol in ("loeo", "both"):
        folds += [(e, [x for x in MC_EVENTS if x != e]) for e in MC_EVENTS]
    if protocol in ("newtest", "both"):
        # replication test: train on the original 3 events, test on each NEW
        # event (does the early-window signal replicate on unseen events?)
        folds += [(e, list(ORIGINAL3)) for e in NEW_EVENTS]
    for test_eid, tr_eids in folds:
        for group in ("feat11", "early", "feat11+early"):
            Xtr, ytr, Xte, yte, drop_tr, drop_te = build_matrix(
                datasets, test_eid, group)
            sc = StandardScaler().fit(Xtr)
            lr = LogisticRegression(max_iter=2000, class_weight="balanced")
            lr.fit(sc.transform(Xtr), ytr)
            prob = lr.predict_proba(sc.transform(Xte))[:, 1]
            pred = (prob >= 0.5).astype(int)
            res = {"n_train": int(len(ytr)), "n_test": int(len(yte)),
                   "n_test_pos": int((yte == 1).sum()),
                   "dropped_no_early_train": drop_tr,
                   "dropped_no_early_test": drop_te,
                   "logreg": prf(yte, pred),
                   "auc": round(float(roc_auc_score(yte, prob)), 3)
                   if len(set(yte)) > 1 else None,
                   "brier": round(float(np.mean((prob - yte) ** 2)), 4),
                   "ece": ece(yte, prob)}
            key = f"train_{'+'.join(tr_eids)}_test_{test_eid}_{group}"
            out["comparisons"][key] = res
            print(f"[{key}] AUC {res['auc']}  CSI {res['logreg']['csi']}  "
                  f"FAR {res['logreg']['far']}  ECE {res['ece']}")


def descriptive(datasets, out):
    """Pre vs post report-window deltas for tornadic tracks (+/-30 min)."""
    stats = {}
    for d in datasets:
        z, labels, anchors = d["z"], d["labels"], d["anchors"]
        rows = {k: {"pre": [], "post": []} for k in ("rot", "ref", "area")}
        for i in np.nonzero((labels == 1) & np.isfinite(anchors))[0]:
            a = anchors[i]
            t = z["pts_tmin"][i]
            f = z["pts_feat"][i]
            m0 = np.isfinite(t)
            t, f = t[m0], f[m0]
            pre = (t >= a - 30) & (t < a)
            post = (t >= a) & (t <= a + 30)
            if pre.sum() < 1 or post.sum() < 1:
                continue
            for name, k in (("rot", ROT_K), ("ref", REF_K), ("area", AREA_K)):
                pv, qv = f[pre, k], f[post, k]
                pv = pv[np.isfinite(pv)]
                qv = qv[np.isfinite(qv)]
                if pv.size and qv.size:
                    rows[name]["pre"].append(float(np.median(pv)))
                    rows[name]["post"].append(float(np.median(qv)))
        stats[d["_eid"]] = {
            n: {"n_tracks": len(v["pre"]),
                "median_pre": round(float(np.median(v["pre"])), 3) if v["pre"] else None,
                "median_post": round(float(np.median(v["post"])), 3) if v["post"] else None}
            for n, v in rows.items()}
        out[f"pre_post_report_deltas_{d['_eid']}"] = stats[d["_eid"]]
        print(f"[{d['_eid']}] pre/post medians: "
              + json.dumps(stats[d["_eid"]]))


def univariate(datasets, out):
    for d in datasets:
        y = d["labels"][d["keep"]]
        uni = {}
        for k, name in enumerate(EARLY_NAMES):
            col = d["early"][d["keep"], k]
            ok = np.isfinite(col)
            if ok.sum() > 20 and len(set(y[ok])) > 1:
                try:
                    uni[name] = round(float(roc_auc_score(y[ok], col[ok])), 3)
                except ValueError:
                    pass
        out[f"univariate_early_auc_{d['_eid']}"] = dict(
            sorted(uni.items(), key=lambda kv: -abs(kv[1] - 0.5)))
        print(f"[{d['_eid']}] early-feature univariate: "
              + json.dumps(out[f"univariate_early_auc_{d['_eid']}"]))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="both",
                    choices=["loeo", "newtest", "both"],
                    help="loeo = 5-event LOEO; newtest = train ORIGINAL3, "
                         "test each NEW event (replication)")
    ap.add_argument("--out", default="precursor_results_5event.json")
    args = ap.parse_args()
    proto_txt = (f"{args.protocol}; early-window = track points strictly "
                 "before the SPC-report anchor (pseudo-anchor = track "
                 "midpoint for non-tornadic; documented bias). feat11 "
                 "reference uses whole-track aggregates (sees post-anchor "
                 "data). newtest folds train on " + "+".join(ORIGINAL3) + ".")
    out = {"protocol": proto_txt,
           "early_names": EARLY_NAMES, "comparisons": {}}
    datasets = []
    for eid in MC_EVENTS:
        d = load_event(eid)
        d["_eid"] = eid
        datasets.append(d)
    descriptive(datasets, out)
    univariate(datasets, out)
    evaluate(datasets, out, args.protocol)
    path = os.path.join(P2DIR, args.out)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()