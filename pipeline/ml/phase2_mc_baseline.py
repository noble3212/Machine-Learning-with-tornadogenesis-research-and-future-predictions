"""Phase 2 (Priority 4) — simple baselines on the multi-channel track sets.

Controlled comparison of feature sets on the SAME mc track datasets
(KTLX 2013-05-20, KDMX 2024-05-21, KDMX 2023-03-31; same npz files,
same labels):

  FEAT11 : the original 11 two-channel track features
  FEAT14 : FEAT16 minus the two spectrum-width features
           (11 base + zdr_core_max/min + rho_core_min) — the classification
           analogue of the REF+VEL+ZDR+RHO segmentation winner
  FEAT16 : FEAT11 + sw_ring_max, sw_core_mean, zdr_core_max, zdr_core_min,
           rho_core_min  (dual-pol / spectrum-width additions)

Protocol: leave-one-event-out across the three mc events
(train 2 -> test 1, x3 folds). The earlier 2-event protocol is preserved
in mc_baseline_results.json; results here go to
mc_baseline_3event_results.json. KOHX 2011 has no mc build, so it cannot
participate (documented).

Deliberately simple baselines (univariate AUC screening + balanced
logistic regression); NO advanced precursor models yet. Segmentation
performance is NOT tornado-prediction performance — reported separately.

Metrics: POD/FAR/CSI, precision/recall, Brier score, AUC, ECE (10-bin
expected calibration error), and per-report any-track-flagged recall.

Output: store/ml/phase2/mc_baseline_3event_results.json
Usage: python phase2_mc_baseline.py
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

from phase2_baseline import prf  # reuse metric block

MC_EVENTS = ["KTLX20130520", "KDMX20240521", "KDMX20230331"]
N_BASE = 11  # first 11 columns are the two-channel features
# FEAT16 column order beyond the base 11:
#   11 sw_ring_max, 12 sw_core_mean, 13 zdr_core_max, 14 zdr_core_min,
#   15 rho_core_min
FEAT_GROUPS = {
    "feat11": list(range(0, N_BASE)),
    "feat14": list(range(0, N_BASE)) + [13, 14, 15],
    "feat16": list(range(0, 16)),
}


def load_mc(eid):
    z = np.load(os.path.join(P2DIR, f"tracks_{eid}_mc.npz"))
    labels = z["labels"]
    feat = z["feat"]
    names = [str(s) for s in z["feat_names"]]
    m = labels != -1  # drop ambiguous
    return dict(labels=labels[m], feat=feat[m], names=names,
                rep_idx=z["rep_idx"][m], rep_dt=z["rep_dt_min"][m],
                n_all=int(len(labels)))


def ece(y, prob, n_bins=10):
    """Equal-width-bin expected calibration error."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, n_bins - 1)
    err, tot = 0.0, len(y)
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        err += m.sum() * abs(float(np.mean(y[m])) - float(np.mean(prob[m])))
    return round(err / tot, 4)


def evaluate(train_eids, test_eid, cols, out):
    tr_list = [load_mc(e) for e in train_eids]
    te = load_mc(test_eid)
    y = np.concatenate([d["labels"] for d in tr_list])
    # Impute in place on the full feature matrix (list-indexed cols below
    # return copies, so imputing a copy would be lost).
    X0 = np.vstack([d["feat"] for d in tr_list] + [te["feat"]])
    med = np.nanmedian(X0, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)  # all-NaN column safety
    for d in tr_list + [te]:
        XX = d["feat"]
        bad = ~np.isfinite(XX)
        for k in np.unique(np.where(bad)[1]) if bad.any() else []:
            XX[bad[:, k], k] = med[k]
    Xtr = np.vstack([d["feat"][:, cols] for d in tr_list])
    Xte = te["feat"][:, cols]
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr.fit(sc.transform(Xtr), y)
    prob = lr.predict_proba(sc.transform(Xte))[:, 1]
    pred = (prob >= 0.5).astype(int)
    yt = te["labels"]
    res = {"n_train": int(len(y)),
           "n_train_by_event": {e: int(len(load_mc(e)["labels"]))
                                for e in train_eids},
           "n_test": int(len(yt)),
           "n_test_pos": int((yt == 1).sum()),
           "logreg": prf(yt, pred),
           "brier": round(float(np.mean((prob - yt) ** 2)), 4),
           "ece": ece(yt, prob),
           "auc": round(float(roc_auc_score(yt, prob)), 3)
           if len(set(yt)) > 1 else None}
    # per-report recall
    flagged = pred == 1
    reps = te["rep_idx"]
    rep_hit = [bool(flagged[(reps == r) & (yt == 1)].any())
               for r in np.unique(reps[yt == 1])]
    res["per_report_any_track_flagged"] = {
        "n": len(rep_hit),
        "frac": round(float(np.mean(rep_hit)), 3) if rep_hit else None}
    key = f"train_{'+'.join(train_eids)}_test_{test_eid}_{len(cols)}col"
    out[key] = res
    print(f"[{key}] AUC {res['auc']}  CSI {res['logreg']['csi']}  "
          f"FAR {res['logreg']['far']}  ECE {res['ece']}")


def univariate(eid, out):
    d = load_mc(eid)
    yt = d["labels"]
    uni = {}
    for k, name in enumerate(d["names"]):
        col = d["feat"][:, k]
        okc = np.isfinite(col)
        if okc.sum() > 20 and len(set(yt[okc])) > 1:
            try:
                uni[name] = round(float(roc_auc_score(yt[okc], col[okc])), 3)
            except ValueError:
                pass
    res = dict(sorted(uni.items(), key=lambda kv: -abs(kv[1] - 0.5)))
    out[f"univariate_auc_{eid}"] = res
    print(f"[{eid}] top univariate: "
          + ", ".join(f"{k}={v}" for k, v in list(res.items())[:6]))


def main():
    out = {"protocol": "leave-one-event-out across 3 mc events; FEAT11 vs "
                       "FEAT14 vs FEAT16 on identical npz files; baselines "
                       "only. FEAT14 = FEAT16 minus sw_ring_max/sw_core_mean "
                       "(classification analogue of REF+VEL+ZDR+RHO winner).",
           "n_base_features": N_BASE,
           "feat_groups": FEAT_GROUPS,
           "comparisons": {}}
    for te_eid in MC_EVENTS:
        tr_eids = [e for e in MC_EVENTS if e != te_eid]
        for gname, cols in FEAT_GROUPS.items():
            evaluate(tr_eids, te_eid, cols, out["comparisons"])
    for eid in MC_EVENTS:
        univariate(eid, out["comparisons"])
    path = os.path.join(P2DIR, "mc_baseline_3event_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()