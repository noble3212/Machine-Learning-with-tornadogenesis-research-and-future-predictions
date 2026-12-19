"""Phase 2 — controlled early-window signal validation (NEXT_CYCLE task 2).

Question: do early (pre-anchor) meteorological features carry predictive
information INDEPENDENT of observation count / storm duration?

Four controlled experiments per 5-event LOEO fold (train 4 -> test 1):
  E1: n_early alone (observation count)
  E2: early meteorological/structural features WITHOUT n_early
      [rot_slope, ref_slope, area_slope, rot_max_jump]
      (early_span_min excluded: it is a duration proxy, tested in E4)
  E3: E2 + n_early
  E4: E2 on DURATION-MATCHED cohorts — within each event, tornadic and
      non-tornadic tracks are balanced across n_early quantile bins
      (removes both the duration confound and class-imbalance artifacts;
      3 subsample replicates, seeds 0/1/2, reported as mean +/- std)

Validity controls:
  - event-level LOEO splits (group-aware by construction: all tracks of an
    event, including correlated tracks from one parent storm / one SPC
    report, stay in the same fold);
  - early features strictly pre-anchor (phase2_precursors.load_event);
  - stricter than prior baselines: median imputation + StandardScaler fit
    on TRAIN ONLY (prior build_matrix imputed on pooled data — mild leak);
  - per-fold cohort composition reported (n pos/neg, dropped, distinct
    matched SPC reports = effective positive count);
  - degenerate folds (single-class cohorts, e.g. KDGX2019 E-cohorts) get
    AUC=None with composition documented, not treated as failure.

Metrics: AUC, PR-AUC, ECE, Brier, POD/FAR/CSI @0.5. Per-event AND pooled.
Output: store/ml/phase2/earlywin_results.json
Usage:  python phase2_earlywin.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P2DIR = os.path.join(HERE, "..", "store", "ml", "phase2")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler  # noqa: E402

from phase2_baseline import prf  # noqa: E402
from phase2_precursors import MC_EVENTS, ece, load_event  # noqa: E402

# early-feature column indices (phase2_precursors.EARLY_NAMES order)
I_ROT, I_REF, I_AREA, I_JUMP, I_N, I_SPAN = range(6)
E2_COLS = [I_ROT, I_REF, I_AREA, I_JUMP]          # meteorological only
E1_COLS = [I_N]                                    # count alone
E3_COLS = E2_COLS + [I_N]                          # combined
METRIC_KEYS = ["auc", "pr_auc", "ece", "brier", "pod", "far", "csi"]


def _meanstd(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return None
    return [round(float(np.mean(v)), 3),
            round(float(np.std(v)), 3) if len(v) > 1 else 0.0]


def fit_eval(Xtr, ytr, Xte, yte):
    """Train-only imputation + scaling, then balanced LR."""
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for X in (Xtr, Xte):
        bad = ~np.isfinite(X)
        if bad.any():
            for k in np.unique(np.where(bad)[1]):
                X[bad[:, k], k] = med[k]
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    clf.fit(sc.transform(Xtr), ytr)
    prob = clf.predict_proba(sc.transform(Xte))[:, 1]
    out = {"n_train": int(len(ytr)), "n_test": int(len(yte)),
           "n_train_pos": int(ytr.sum()), "n_test_pos": int(yte.sum())}
    if len(np.unique(yte)) < 2 or len(np.unique(ytr)) < 2:
        out["degenerate"] = True
        out["auc"] = out["pr_auc"] = None
    else:
        out["auc"] = round(float(roc_auc_score(yte, prob)), 3)
        out["pr_auc"] = round(float(average_precision_score(yte, prob)), 3)
    out["ece"] = ece(yte, prob)
    out["brier"] = round(float(brier_score_loss(yte, prob)), 3)
    p = (prob >= 0.5).astype(int)
    out.update({k: v for k, v in prf(yte, p).items()})
    return out


def duration_matched(d, seed):
    """Per-event class balancing across n_early quantile bins.
    Returns boolean keep-mask over kept tracks."""
    rng = np.random.default_rng(seed)
    labels = d["labels"][d["keep"]]
    n_early = d["early"][d["keep"]][:, I_N]
    keep = np.ones(len(labels), bool)
    if not np.isfinite(n_early).any():
        return keep
    finite = np.isfinite(n_early)
    qs = np.quantile(n_early[finite], [0.25, 0.5, 0.75])
    bins = np.digitize(n_early, qs)  # 0..3, NaN -> 0 (documented: NaN n_early
    # cannot happen for kept tracks — early filter requires finite features —
    # but guard anyway)
    for b in np.unique(bins):
        for cls in (0, 1):
            idx = np.nonzero((bins == b) & (labels == cls) & finite)[0]
            other = np.nonzero((bins == b) & (labels == 1 - cls) & finite)[0]
            if len(idx) > len(other):
                drop = rng.choice(idx, len(idx) - len(other), replace=False)
                keep[drop] = False
    return keep


def main(replicates=3):
    datasets = []
    for eid in MC_EVENTS:
        d = load_event(eid)
        d["_eid"] = eid
        datasets.append(d)
        print(f"loaded {eid}: {len(d['labels'])} tracks, "
              f"{int(d['labels'][d['keep']].sum())} pos", flush=True)

    out = {"experiments": {
        "E1_n_early": {"cols": ["n_early"]},
        "E2_early_met": {"cols": ["rot_slope", "ref_slope", "area_slope",
                                  "rot_max_jump"]},
        "E3_met_plus_n": {"cols": ["rot_slope", "ref_slope", "area_slope",
                                   "rot_max_jump", "n_early"]},
        "E4_matched_E2": {"cols": ["rot_slope", "ref_slope", "area_slope",
                                   "rot_max_jump"],
                          "note": "per-event n_early-quantile class "
                                  f"balancing; {replicates} replicates"}},
        "controls": ["event-level LOEO (group-aware)",
                     "train-only median imputation + scaler",
                     "early features strictly pre-anchor",
                     "degenerate folds flagged, not failed"],
        "folds": {}}

    for test_eid in MC_EVENTS:
        fold = {"train": [e for e in MC_EVENTS if e != test_eid],
                "test": test_eid, "experiments": {}}
        # cohort composition + distinct-report counts (effective positives)
        comp = {}
        for d in datasets:
            lab = d["labels"][d["keep"]]
            reps = d["z"]["rep_idx"][d["keep"]]
            comp[d["_eid"]] = {
                "n_tracks": int(len(lab)), "n_pos": int(lab.sum()),
                "n_neg": int((lab == 0).sum()),
                "n_tracks_matched_reports": int((reps >= 0).sum()),
                "n_distinct_reports": int(len({int(r) for r in reps
                                               if r >= 0})),
            }
        fold["cohort_composition"] = comp

        # E1-E3 on the natural cohort
        for name, cols in (("E1_n_early", E1_COLS), ("E2_early_met", E2_COLS),
                           ("E3_met_plus_n", E3_COLS)):
            tr = [d for d in datasets if d["_eid"] != test_eid]
            te = [d for d in datasets if d["_eid"] == test_eid][0]
            Xtr = np.vstack([d["early"][d["keep"]][:, cols] for d in tr])
            ytr = np.concatenate([d["labels"][d["keep"]] for d in tr])
            ok_tr = np.isfinite(Xtr).all(axis=1)
            Xte = te["early"][te["keep"]][:, cols]
            yte = te["labels"][te["keep"]]
            ok_te = np.isfinite(Xte).all(axis=1)
            res = fit_eval(Xtr[ok_tr], ytr[ok_tr], Xte[ok_te], yte[ok_te])
            res["dropped_train_no_early"] = int((~ok_tr).sum())
            res["dropped_test_no_early"] = int((~ok_te).sum())
            fold["experiments"][name] = res
            print(f"{test_eid} {name}: {res}", flush=True)

        # E4 duration-matched, `replicates` subsample replicates
        reps_out = []
        for seed in range(replicates):
            masks = {d["_eid"]: duration_matched(d, seed) for d in datasets}
            tr = [d for d in datasets if d["_eid"] != test_eid]
            te = [d for d in datasets if d["_eid"] == test_eid][0]
            Xtr = np.vstack([d["early"][d["keep"]][masks[d["_eid"]]]
                             [:, E2_COLS] for d in tr])
            ytr = np.concatenate([d["labels"][d["keep"]][masks[d["_eid"]]]
                                  for d in tr])
            ok_tr = np.isfinite(Xtr).all(axis=1)
            Xte = te["early"][te["keep"]][masks[test_eid]][:, E2_COLS]
            yte = te["labels"][te["keep"]][masks[test_eid]]
            ok_te = np.isfinite(Xte).all(axis=1)
            reps_out.append(fit_eval(Xtr[ok_tr], ytr[ok_tr],
                                     Xte[ok_te], yte[ok_te]))
        agg = {"replicates": reps_out}
        for k in METRIC_KEYS:
            agg[k] = _meanstd([r.get(k) for r in reps_out])
        fold["experiments"]["E4_matched_E2"] = agg
        print(f"{test_eid} E4_matched_E2: auc={agg['auc']} "
              f"pr_auc={agg['pr_auc']}", flush=True)
        out["folds"][test_eid] = fold

    # cross-experiment summary: mean AUC over folds where defined
    def _scalar(x):
        # E4 folds store [mean, std]; take the mean for cross-fold summary
        if isinstance(x, (list, tuple)):
            x = x[0] if x else None
        return x

    summ = {}
    for name in ("E1_n_early", "E2_early_met", "E3_met_plus_n",
                 "E4_matched_E2"):
        aucs = [_scalar(f["experiments"][name].get("auc"))
                for f in out["folds"].values()]
        prs = [_scalar(f["experiments"][name].get("pr_auc"))
               for f in out["folds"].values()]
        summ[name] = {"auc_mean_over_defined_folds": _meanstd(aucs),
                      "pr_auc_mean_over_defined_folds": _meanstd(prs),
                      "n_folds_with_auc": sum(
                          a is not None for a in aucs)}
    out["summary"] = summ

    dst = os.path.join(P2DIR, "earlywin_results.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", dst)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=3,
                    help="E4 duration-matched subsample replicates "
                         "(seeds 0..N-1)")
    args = ap.parse_args()
    main(replicates=args.replicates)