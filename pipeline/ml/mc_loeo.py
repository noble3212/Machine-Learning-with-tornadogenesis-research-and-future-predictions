"""Phase 2 — three-event leave-one-event-out segmentation validation.

Extends the Phase 1E controlled channel comparison to the third event
(KDMX 2023-03-31 Iowa outbreak). Trains two SmallUNet variants
(REF+VEL vs REF+VEL+ZDR+RHO — the Phase 1E winner pair) on TWO events and
validates on the held-out THIRD, for all three folds:

  train KDMX20240521+KDMX20230331 -> test KTLX20130520
  train KTLX20130520+KDMX20230331 -> test KDMX20240521
  train KTLX20130520+KDMX20240521 -> test KDMX20230331

Controlled conditions identical to Phase 1E: same SmallUNet, BCE+Dice,
AdamW lr 1e-3, batch 4, crop 256, early stopping, per-fold TRAIN-ONLY
normalization stats, 45 dBZ algorithmic core masks as labels. Single seed
(0) by design: P1 multi-seed already established config-level variance
(mc_seed_summary.json); this answers cross-event generalization, not
seed variance. Three events = preliminary validation, NOT proof of broad
generalization.

Artifacts (suffix _loeo_<test_eid> so Phase 1E files are untouched):
  model_mc_<tag>_loeo_<test_eid>_s0.pt
  mc_train_log_<tag>_loeo_<test_eid>_s0.jsonl
  store/ml/mc_loeo_results.json  (resumable: completed folds skipped)

Usage: python mc_loeo.py [--variants refvel,refvelzrhrho] [--seeds 0]
       [--epochs 30] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from argparse import Namespace

import torch

from dataset_build import MLDIR
from mc_experiment import (CHANNEL_SETS, list_recs, compute_mc_stats,
                           preload, train_variant)

EVENT_DIRS = {
    "KTLX20130520": os.path.join(MLDIR, "volumes", "KTLX", "20130520_mc"),
    "KDMX20240521": os.path.join(MLDIR, "volumes", "KDMX", "20240521_mc"),
    "KDMX20230331": os.path.join(MLDIR, "volumes", "KDMX", "20230331_mc"),
}
RESULTS_PATH = os.path.join(MLDIR, "mc_loeo_results.json")


def load_results():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {"protocol": "3-event leave-one-event-out; train-only norm "
                        "stats per fold; seed(s) recorded per run; "
                        "labels = 45 dBZ algorithmic core masks",
            "folds": {}}


def save_results(out):
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="refvel,refvelzrhrho")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--val-stride", type=int, default=3)
    ap.add_argument("--force", action="store_true",
                    help="re-run folds already in results")
    args = ap.parse_args()

    variants = [t.strip() for t in args.variants.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for t in variants:
        if t not in CHANNEL_SETS:
            raise SystemExit(f"unknown variant {t}")

    out = load_results()
    t_all = time.time()
    for test_eid in EVENT_DIRS:
        train_eids = [e for e in EVENT_DIRS if e != test_eid]
        train_recs = []
        for e in train_eids:
            train_recs.extend(list_recs(EVENT_DIRS[e]))
        val_recs = list_recs(EVENT_DIRS[test_eid])
        print(f"fold test={test_eid}: train {len(train_recs)} vols "
              f"({' + '.join(train_eids)}), val {len(val_recs)} vols",
              flush=True)
        stats = compute_mc_stats(train_recs)
        for tag in variants:
            for seed in seeds:
                suffix = f"_loeo_{test_eid}"
                key = f"{tag}_s{seed}_test_{test_eid}"
                if key in out["folds"] and not args.force:
                    print(f"[{key}] already done; skipping", flush=True)
                    continue
                torch.manual_seed(seed)
                train_data = preload(train_recs, CHANNEL_SETS[tag], stats)
                val_data = preload(val_recs, CHANNEL_SETS[tag], stats)
                t0 = time.time()
                r = train_variant(tag, seed, train_recs, val_recs, stats,
                                  args, train_data, val_data, suffix=suffix)
                r["fold"] = {"train_eids": train_eids, "test_eid": test_eid,
                             "n_train": len(train_recs), "n_val": len(val_recs),
                             "train_sec": round(time.time() - t0, 1)}
                out["folds"][key] = r
                save_results(out)
                fv = r["full_val"]
                print(f"[{key}] done: dice {fv['dice']:.4f} iou {fv['iou']:.4f} "
                      f"P {fv['precision']:.4f} R {fv['recall']:.4f} "
                      f"({r['fold']['train_sec']:.0f}s)", flush=True)
                del train_data, val_data

    # paired summary: per fold, dual-pol minus refvel
    summary = {}
    for test_eid in EVENT_DIRS:
        a = out["folds"].get(f"refvel_s0_test_{test_eid}")
        b = out["folds"].get(f"refvelzrhrho_s0_test_{test_eid}")
        if a and b:
            summary[test_eid] = {
                m: round(b["full_val"][m] - a["full_val"][m], 4)
                for m in ("dice", "iou", "precision", "recall")}
    out["paired_diff_refvelzrhrho_minus_refvel"] = summary
    out["total_sec"] = round(time.time() - t_all, 1)
    save_results(out)
    print("\n=== LOEO paired diff (refvelzrhrho - refvel) ===")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()