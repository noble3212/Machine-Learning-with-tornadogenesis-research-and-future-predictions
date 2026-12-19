"""Phase 2 baselines — BEFORE any advanced precursor model.

Evaluates how much tornadic-vs-nontornadic signal the Phase-1D track features
carry, under strict event-level separation:

  Protocol A (primary): train on the U-Net's train events (KOHX 2011-04-27/28),
      test on each held-out event (KTLX 2013-05-20, KDMX 2024-05-21) separately.
  Protocol B (secondary): leave-one-event-out across all four events.

Models (deliberately simple — these are baselines, not the research model):
  1. Univariate: per-feature AUC (rank statistic) on the test event.
  2. Logistic regression on standardized features (balanced classes),
     trained on the training events, evaluated on held-out events.

Metrics: POD, FAR, CSI, precision, recall at p >= 0.5, Brier score, AUC.
Ambiguous tracks (label -1) are excluded from all evaluation.
Class imbalance caveat: many correlated tornadic tracks can match one report;
per-report recall is reported alongside per-track metrics.

Output: store/ml/phase2/baseline_results.json
Usage: python phase2_baseline.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MLDIR = os.path.join(HERE, "..", "store", "ml")
P2DIR = os.path.join(MLDIR, "phase2")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

EVENTS = ["KOHX20110427", "KOHX20110428", "KTLX20130520", "KDMX20240521"]
TRAIN_EVENTS = ["KOHX20110427", "KOHX20110428"]


def load(eid):
    z = np.load(os.path.join(P2DIR, f"tracks_{eid}.npz"))
    labels = z["labels"]
    feat = z["feat"]
    names = [str(s) for s in z["feat_names"]]
    m = labels != -1                     # drop ambiguous
    rep_idx = z["rep_idx"]
    return dict(labels=labels[m], feat=feat[m], names=names,
                rep_idx=rep_idx[m], n_all=int(len(labels)))


def prf(y, p):
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    pod = tp / (tp + fn) if tp + fn else float("nan")
    far = fp / (tp + fp) if tp + fp else float("nan")
    csi = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = pod
    return {"tp": tp, "fp": fp, "fn": fn,
            "pod": round(pod, 3), "far": round(far, 3), "csi": round(csi, 3),
            "precision": round(prec, 3), "recall": round(rec, 3)}


def evaluate(train_eids, test_eid, out):
    tr = [load(e) for e in train_eids]
    y = np.concatenate([d["labels"] for d in tr])
    te = load(test_eid)
    # per-feature NaN handling: fill with train medians. NOTE: vstack copies,
    # so X must be re-stacked AFTER the in-place imputation below.
    X0 = np.vstack([d["feat"] for d in tr])
    med = np.nanmedian(X0, axis=0)
    for d, XX in [(te, te["feat"])] + [(d, d["feat"]) for d in tr]:
        bad = ~np.isfinite(XX)
        for k in np.unique(np.where(bad)[1]) if bad.any() else []:
            XX[bad[:, k], k] = med[k]
    X = np.vstack([d["feat"] for d in tr])
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr.fit(sc.transform(X), y)
    prob = lr.predict_proba(sc.transform(te["feat"]))[:, 1]
    pred = (prob >= 0.5).astype(int)
    yt = te["labels"]
    res = {
        "n_train": int(len(y)), "n_test": int(len(yt)),
        "n_test_pos": int((yt == 1).sum()), "n_test_neg": int((yt == 0).sum()),
        "logreg": prf(yt, pred),
        "brier": round(float(np.mean((prob - yt) ** 2)), 4),
        "auc": round(float(roc_auc_score(yt, prob)), 3)
        if len(set(yt)) > 1 else None,
    }
    # per-report recall: did ANY track near each report get flagged?
    flagged = np.zeros(len(yt), dtype=bool)
    flagged[pred == 1] = True
    reps = te["rep_idx"]
    rep_hit = []
    for r in np.unique(reps[yt == 1]):
        m = (reps == r) & (yt == 1)
        rep_hit.append(bool(flagged[m].any()))
    res["per_report_any_track_flagged"] = {
        "n": len(rep_hit),
        "frac": round(float(np.mean(rep_hit)), 3) if rep_hit else None,
    }
    # univariate AUCs on the test event
    uni = {}
    for k, name in enumerate(te["names"]):
        col = te["feat"][:, k]
        okc = np.isfinite(col)
        if okc.sum() > 20 and len(set(yt[okc])) > 1:
            try:
                uni[name] = round(float(roc_auc_score(yt[okc], col[okc])), 3)
            except ValueError:
                pass
    res["univariate_auc_test"] = dict(sorted(uni.items(),
                                             key=lambda kv: -abs(kv[1] - 0.5)))
    out[test_eid] = res
    print(f"[{test_eid}] AUC {res['auc']}  CSI {res['logreg']['csi']}  "
          f"FAR {res['logreg']['far']}  POD {res['logreg']['pod']}")


def main():
    out = {"protocol": "baselines before advanced models; event-level separation",
           "threshold": 0.5}
    print("== Protocol A: train KOHX 2011 -> test held-out events ==")
    for te in ("KTLX20130520", "KDMX20240521"):
        evaluate(TRAIN_EVENTS, te, out)
    print("== Protocol B: leave-one-event-out ==")
    loo = {}
    for te in EVENTS:
        evaluate([e for e in EVENTS if e != te], te, loo)
    out["leave_one_event_out"] = loo
    path = os.path.join(P2DIR, "baseline_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()