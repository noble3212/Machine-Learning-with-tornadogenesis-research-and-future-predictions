"""Phase 2 — gradient-boosting discriminator baselines (CPU, sklearn).

Question: with the SAME event-level LOEO protocol and feature groups as
the logistic-regression baselines (phase2_precursors.py / earlywin), does
a nonlinear tabular model extract more predictive information from the
structural features — and does per-track HRRR environment add anything?

Feature groups (per track, ambiguous tracks excluded):
  feat11            whole-track aggregates (sees post-anchor data)
  early             early-window precursors (strictly pre-anchor)
  feat11+early      combined
  early+env         early + 7 per-track env vars + missing flag
  feat11+early+env  everything available

Env (rule R6/R7): env_tracks_<eid>.npz per-track HRRR joins from
ml/env_pertrack.py via phase2_temporal.load_env_tracks (latest valid
pre-first-scan cycle at the track's OWN location). KTLX20130520 has no
HRRR coverage -> all-NaN env rows + missing flag (never substituted).

Model: HistGradientBoostingClassifier (conservative for small n:
max_iter=200, lr=0.05, max_leaf_nodes=7, min_samples_leaf=20,
l2=1.0). Median imputation identical to the LR baselines (train+test
combined median — documented, consistent with prior results).

Metrics per fold: AUC, PR-AUC, ECE, Brier, POD/FAR/CSI @0.5.
Cross-fold summaries only over folds where AUC is defined.

Output: store/ml/phase2/gbm_baseline_results.json
Usage: python phase2_gbm.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P2DIR = os.path.join(HERE, "..", "store", "ml", "phase2")

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import (average_precision_score,  # noqa: E402
                             roc_auc_score)

from phase2_baseline import prf  # noqa: E402
from phase2_precursors import (MC_EVENTS, N_BASE, build_matrix,  # noqa: E402
                               ece, load_event)
from phase2_temporal import load_env_tracks  # noqa: E402

GROUPS = ["feat11", "early", "feat11+early", "early+env",
          "feat11+early+env"]
ENV_COLS = 8  # cape, cin, hlcy01, hlcy03, shear, mslp_hpa, t2m_c, missing


def env_block(eid, n_tracks, keep):
    """Per-track env rows subset by keep; None -> NaN rows + flag=1 (R7)."""
    e = load_env_tracks(eid, keep)
    if e is None:
        out = np.full((int(keep.sum()), ENV_COLS), np.nan, dtype=np.float32)
        out[:, -1] = 1.0
        return out
    return e.astype(np.float32)


def build(datasets, envs, test_eid, group):
    """Structural X/y per build_matrix semantics + aligned env rows.

    Returns (Xtr, ytr, Xte, yte, drop_tr, drop_te).
    """
    use_env = group.endswith("+env")
    struct_group = group.split("+env")[0]
    tr = [d for d in datasets if d["_eid"] != test_eid]
    te = [d for d in datasets if d["_eid"] == test_eid][0]

    def cols(d):
        f = d["feat"][d["keep"]]
        e = d["early"][d["keep"]]
        if struct_group == "feat11":
            return f[:, :N_BASE]
        if struct_group == "early":
            return e
        return np.hstack([f[:, :N_BASE], e])

    Str = np.vstack([cols(d) for d in tr])
    Ste = cols(te)
    ytr = np.concatenate([d["labels"][d["keep"]] for d in tr])
    yte = te["labels"][te["keep"]]
    # cohort filter + median imputation on STRUCTURAL columns only
    # (consistent with the LR baselines); env NaNs are left as NaN —
    # HistGradientBoosting handles them natively (no silent substitution)
    ok_tr = np.isfinite(Str).all(axis=1)
    ok_te = np.isfinite(Ste).all(axis=1)
    X0 = np.vstack([Str[ok_tr], Ste[ok_te]])
    med = np.nanmedian(X0, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for X in (Str, Ste):
        bad = ~np.isfinite(X)
        if bad.any():
            for k in np.unique(np.where(bad)[1]):
                X[bad[:, k], k] = med[k]
    if use_env:
        Xtr = np.hstack([Str, np.vstack([envs[d["_eid"]] for d in tr])])
        Xte = np.hstack([Ste, envs[test_eid]])
    else:
        Xtr, Xte = Str, Ste
    return (Xtr[ok_tr], ytr[ok_tr], Xte[ok_te], yte[ok_te],
            int((~ok_tr).sum()), int((~ok_te).sum()))


def fit_eval(Xtr, ytr, Xte, yte):
    clf = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
        min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
        class_weight="balanced")
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)[:, 1]
    out = {"n_train": int(len(ytr)), "n_test": int(len(yte)),
           "n_test_pos": int(yte.sum())}
    if len(np.unique(yte)) < 2 or len(np.unique(ytr)) < 2:
        out["degenerate"] = True
        out["auc"] = out["pr_auc"] = None
    else:
        out["auc"] = round(float(roc_auc_score(yte, prob)), 3)
        out["pr_auc"] = round(float(average_precision_score(yte, prob)), 3)
    out["ece"] = ece(yte, prob)
    out["brier"] = round(float(np.mean((prob - yte) ** 2)), 4)
    p = (prob >= 0.5).astype(int)
    out.update(prf(yte, p))
    return out


def meanstd(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return None
    return [round(float(np.mean(v)), 3),
            round(float(np.std(v)), 3) if len(v) > 1 else 0.0]


def main():
    datasets, envs = [], {}
    for eid in MC_EVENTS:
        d = load_event(eid)
        d["_eid"] = eid
        datasets.append(d)
        envs[eid] = env_block(eid, len(d["labels"]), d["keep"])
        print(f"loaded {eid}: {int(d['keep'].sum())} tracks, "
              f"{int(d['labels'][d['keep']].sum())} pos, "
              f"env={'yes' if envs[eid][:, -1].mean() < 0.5 else 'MISSING'}",
              flush=True)

    out = {"model": "HistGradientBoostingClassifier(max_iter=200, "
                    "lr=0.05, leaves=7, min_leaf=20, l2=1.0, balanced)",
           "groups": GROUPS, "folds": {}, "summary": {}}
    for test_eid in MC_EVENTS:
        fold = {}
        for group in GROUPS:
            Xtr, ytr, Xte, yte, dtr, dte = build(datasets, envs, test_eid,
                                                 group)
            res = fit_eval(Xtr, ytr, Xte, yte)
            res["dropped_train"] = dtr
            res["dropped_test"] = dte
            fold[group] = res
            print(f"{test_eid} {group}: auc={res.get('auc')} "
                  f"pr_auc={res.get('pr_auc')} "
                  f"csi={res.get('csi')}", flush=True)
        out["folds"][test_eid] = fold

    for group in GROUPS:
        aucs = [f[group].get("auc") for f in out["folds"].values()]
        prs = [f[group].get("pr_auc") for f in out["folds"].values()]
        eces = [f[group].get("ece") for f in out["folds"].values()]
        out["summary"][group] = {
            "auc_mean_over_defined_folds": meanstd(aucs),
            "pr_auc_mean_over_defined_folds": meanstd(prs),
            "ece_mean": meanstd(eces),
            "n_folds_with_auc": sum(a is not None for a in aucs)}
    dst = os.path.join(P2DIR, "gbm_baseline_results.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", dst)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()