"""Prototype cycle — fixed pre-tornado lead-time evaluation harness.

Question: at a fixed lead time L BEFORE the SPC tornado report time, do the
early-window (pre-cutoff) structural features already carry enough
information to discriminate tornadic from non-tornadic tracks?

Protocol (extends the E4 duration-matched design, phase2_earlywin.py):
  - anchors come from phase2_precursors.load_event: tornadic tracks anchor
    at the labeling-consistent SPC report candidate time; non-tornadic at
    the track time-span midpoint (documented pseudo-anchor bias).
  - for lead L in {15, 30, 60} min the per-track cutoff is
    (anchor - L); early features are recomputed from track points STRICTLY
    before the cutoff (same feature definitions, EARLY_NAMES).
  - tracks with fewer than 2 pre-cutoff points are unusable at that lead:
    counted as TIMING FAILURES per event/class, never silently dropped.
  - two usability modes, both reported:
      strict  (primary, E4-consistent): ALL 6 early features finite
              (requires >=3 pre-cutoff points for the slope features);
      relaxed (sensitivity): >=2 pre-cutoff points (n_early finite); slope
              NaNs left for train-only median imputation. The strict rule
              causes heavy attrition at long leads; the relaxed pass tests
              whether conclusions depend on it.
  - duration control: per-event class balancing across n_early quantile
    bins computed on the TRUNCATED cohort (E4 rule), 3 replicates
    (seeds 0/1/2), reported as mean +/- std.
  - model: balanced logistic regression, train-only median imputation +
    StandardScaler (same fit_eval as phase2_earlywin — no pooled leak).
  - evaluation: 5-event LOEO (group-aware; correlated tracks of one parent
    storm stay together), per-fold AND mean-over-defined-folds metrics:
    AUC, PR-AUC, ECE, Brier, POD/FAR/CSI @ 0.5.
  - baseline comparison: full-window E4 (mean AUC 0.654 +/- 0.053,
    earlywin_results.json) and feat11 GBM (0.649 +/- 0.127) quoted from
    their artifacts, NOT recomputed.

Environmental features are intentionally NOT inputs here (prototype-cycle
directive: HRRR retained as supporting context; env consistently hurt
discrimination — README "Phase 2 precursor cycle").

Outputs: store/ml/prototype/leadeval_results.json
Usage:   python prototype_leadeval.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P2DIR = os.path.join(HERE, "..", "store", "ml", "phase2")
PROTO = os.path.join(HERE, "..", "store", "ml", "prototype")

from phase2_earlywin import fit_eval  # noqa: E402
from phase2_precursors import MC_EVENTS, early_features, load_event  # noqa

LEADS = [15, 30, 60]
REPLICATE_SEEDS = [0, 1, 2]
I_N = 4  # n_early column in EARLY_NAMES order
METRIC_KEYS = ["auc", "pr_auc", "ece", "brier", "pod", "far", "csi"]


def _meanstd(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return None
    return [round(float(np.mean(v)), 3),
            round(float(np.std(v)), 3) if len(v) > 1 else 0.0]


def usable_strict(f):
    return bool(np.isfinite(f).all())


def usable_relaxed(f):
    # n_early finite <=> early_features saw >=2 pre-cutoff points
    return bool(np.isfinite(f[I_N]))


MODES = {"strict": usable_strict, "relaxed": usable_relaxed}


def truncated_early(d, lead, mode="strict"):
    """Early features strictly before (anchor - lead).

    Returns (X [n_keep, 6], usable bool mask per mode rule).
    """
    z, labels, keep, anchors = d["z"], d["labels"], d["keep"], d["anchors"]
    rows, usable = [], []
    for i in np.nonzero(keep)[0]:
        a = anchors[i]
        if not np.isfinite(a):
            rows.append([np.nan] * 6)
            usable.append(False)
            continue
        f = early_features(z, i, float(a) - lead)
        rows.append(f)
        usable.append(MODES[mode](f))
    return np.array(rows, float), np.array(usable, bool)


def duration_matched_trunc(X, usable, labels, seed):
    """E4 rule applied to a truncated cohort: per-class balancing across
    n_early quantile bins; unusable tracks dropped first."""
    rng = np.random.default_rng(seed)
    Xu, lu = X[usable], labels[usable]
    n_early = Xu[:, I_N]
    keep = np.ones(len(lu), bool)
    finite = np.isfinite(n_early)
    if finite.any():
        qs = np.quantile(n_early[finite], [0.25, 0.5, 0.75])
        bins = np.digitize(n_early, qs)
        for b in np.unique(bins):
            for cls in (0, 1):
                idx = np.nonzero((bins == b) & (lu == cls) & finite)[0]
                other = np.nonzero((bins == b) & (lu == 1 - cls) & finite)[0]
                if len(idx) > len(other):
                    drop = rng.choice(idx, len(idx) - len(other),
                                      replace=False)
                    keep[drop] = False
    return Xu[keep], lu[keep]


def main():
    datasets = {}
    for eid in MC_EVENTS:
        d = load_event(eid)
        d["_eid"] = eid
        datasets[eid] = d
        print(f"loaded {eid}: {len(d['labels'])} tracks", flush=True)

    out = {"protocol": (f"fixed pre-tornado lead times {LEADS} min; cutoff="
                        "(anchor - lead); early features strictly pre-cutoff;"
                        " truncated-cohort E4 duration balancing; "
                        f"{len(REPLICATE_SEEDS)} replicates; 5-event LOEO; "
                        "balanced LR, train-only imputation+scaling; "
                        "usability modes strict(E4-consistent)/relaxed; "
                        "env features NOT inputs (supporting context only)"),
           "leads_min": LEADS, "replicate_seeds": REPLICATE_SEEDS,
           "baselines_full_window": {
               "E4_duration_matched_early": "mean AUC 0.654 +/- 0.053 "
                                            "(earlywin_results.json)",
               "feat11_gbm": "mean AUC 0.649 +/- 0.127 "
                             "(gbm_baseline_results.json)"},
           "folds": {}}

    for test_eid in MC_EVENTS:
        fold_out = {"train": [e for e in MC_EVENTS if e != test_eid],
                    "test": test_eid, "by_lead": {}}
        # timing-failure accounting per event/class/lead/mode
        fail = {}
        for eid, d in datasets.items():
            labels = d["labels"][d["keep"]]
            for L in LEADS:
                for mode in MODES:
                    _, usable = truncated_early(d, L, mode)
                    f = {"n_kept": int(len(labels)),
                         "n_unusable": int((~usable).sum()),
                         "n_unusable_pos": int((~usable & (labels == 1)).sum()),
                         "n_unusable_neg":
                         int((~usable & (labels == 0)).sum())}
                    fail[f"{eid}_lead{L}_{mode}"] = f
        fold_out["timing_failures"] = fail
        out["folds"][test_eid] = fold_out

        for L in LEADS:
            for mode in MODES:
                reps = []
                for seed in REPLICATE_SEEDS:
                    # per-event truncated cohorts for this seed
                    coh = {}
                    for eid, d in datasets.items():
                        X, usable = truncated_early(d, L, mode)
                        labels = d["labels"][d["keep"]]
                        Xs, ys = duration_matched_trunc(X, usable, labels,
                                                        seed)
                        coh[eid] = (Xs, ys)
                    Xtr = np.vstack([coh[e][0] for e in MC_EVENTS
                                     if e != test_eid])
                    ytr = np.concatenate([coh[e][1] for e in MC_EVENTS
                                          if e != test_eid])
                    Xte, yte = coh[test_eid]
                    if len(set(ytr)) < 2 or len(set(yte)) < 2:
                        res = {"degenerate": True,
                               "n_train": int(len(ytr)),
                               "n_test": int(len(yte)),
                               "n_train_pos": int(ytr.sum()),
                               "n_test_pos": int(yte.sum())}
                    else:
                        res = fit_eval(Xtr.copy(), ytr, Xte.copy(), yte)
                    reps.append(res)
                agg = {k: _meanstd([r.get(k) for r in reps])
                       for k in METRIC_KEYS}
                agg["n_test_per_replicate"] = [r["n_test"] for r in reps]
                agg["n_test_pos_per_replicate"] = [
                    r["n_test_pos"] for r in reps]
                agg["degenerate_replicates"] = sum(
                    1 for r in reps if r.get("degenerate"))
                key = f"lead{L}min_{mode}"
                fold_out["by_lead"][key] = {
                    "aggregate_meanstd": agg, "replicates": reps}
                a = agg.get("auc")
                print(f"[{test_eid} lead{L} {mode}] AUC "
                      f"{a[0] if a else None} +/- {a[1] if a else None}  "
                      f"n_test={agg['n_test_per_replicate']}", flush=True)

    # pooled summary: mean over defined folds per lead/mode
    summary = {}
    for L in LEADS:
        for mode in MODES:
            key = f"lead{L}min_{mode}"
            aucs, pras = [], []
            for eid, fold in out["folds"].items():
                agg = fold["by_lead"][key]["aggregate_meanstd"]
                if agg.get("auc"):
                    aucs.append(agg["auc"][0])
                if agg.get("pr_auc"):
                    pras.append(agg["pr_auc"][0])
            summary[key] = {"n_defined_folds": len(aucs),
                            "mean_auc": round(float(np.mean(aucs)), 3)
                            if aucs else None,
                            "std_auc_across_folds":
                            round(float(np.std(aucs)), 3)
                            if len(aucs) > 1 else 0.0,
                            "mean_pr_auc": round(float(np.mean(pras)), 3)
                            if pras else None}
    out["pooled_summary"] = summary
    print(json.dumps(summary, indent=1))

    os.makedirs(PROTO, exist_ok=True)
    path = os.path.join(PROTO, "leadeval_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()