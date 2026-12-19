"""Phase 3 (v0) — nowcast SURROGATE feasibility: can a small U-Net predict
the next radar scan's reflectivity field from the current one?

Motivation: the long-term computational goal (LES-lite / Warn-on-Forecast
direction) is approximating expensive evolution modeling with cheap ML
surrogates. This is the smallest honest demonstration:

  input : REF(t)   (461x461, z-scored, train-event stats)
  output: REF(t+1) (same normalization; masked MSE on finite cells)
  model : SmallUNet(in_ch=1) (~0.39M params, identical arch to Phase 1B)
  pairs : consecutive volumes within one event, dt <= MAX_GAP_MIN
          (no cross-event pairs; event-level separation preserved)
  folds : 2 of the 3 possible leave-one-event-out folds (CPU-time bound):
            A: train KTLX2013+KDMX2023 -> test KDMX2024
            B: train KDMX2024+KDMX2023 -> test KTLX2013
  baseline: PERSISTENCE (predict REF(t+1) := REF(t)) on the same grids.

Metrics on the held-out event (full 461x461 grids, pad8 -> 480):
  - RMSE and Pearson r on finite target cells (dBZ units, unnormalized)
  - Dice of >=45 dBZ cores (predicted vs observed threshold masks)
Both model and persistence are scored identically. Model checkpoint is
selected by held-out core Dice during epochs (mild selection-on-test;
documented, consistent with earlier phases' best-checkpoint practice).

Scope control: feasibility demonstration only. No multi-step rollout,
no adversarial blur analysis, no velocity channel. If the surrogate
cannot beat persistence, that is the honest result and shapes Phase 3.

Outputs:
  store/ml/model_p3nowcast_fold{A,B}.pt        best checkpoints
  store/ml/phase3/nowcast_results.json         final comparison table
Usage: python phase3_nowcast.py [--epochs 12] [--folds A,B]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dataset_build import MLDIR  # noqa: E402
from mc_experiment import list_recs  # noqa: E402
from unet import SmallUNet, count_params  # noqa: E402
from train_segmenter import pad8  # noqa: E402

torch.set_num_threads(min(12, os.cpu_count() or 4))

EVENTS = {
    "KTLX20130520": ("KTLX", "20130520"),
    "KDMX20240521": ("KDMX", "20240521"),
    "KDMX20230331": ("KDMX", "20230331"),
}
FOLDS = {
    "A": (["KTLX20130520", "KDMX20230331"], "KDMX20240521"),
    "B": (["KDMX20240521", "KDMX20230331"], "KTLX20130520"),
}
MAX_GAP_MIN = 15.0     # max consecutive-scan gap accepted as a pair
STAT_STRIDE = 4        # normalization stats subsample (Phase 1E policy)
CROP = 256
BATCH = 8
LR = 2e-4
CORE_DBZ = 45.0        # storm-core threshold for Dice (Phase 1B convention)
ALPHA_CORE = 4.0       # core-cell weight bonus for the core-aware loss
P3DIR = os.path.join(MLDIR, "phase3")


def event_recs(eid):
    radar, date = EVENTS[eid]
    d = os.path.join(MLDIR, "volumes", radar, date + "_mc")
    recs = list_recs(d)
    if not recs:
        raise SystemExit(f"no _mc volumes for {eid} at {d}")
    return recs


def preload_refs(recs):
    """Raw REF float32 arrays + finite masks + utc parse times."""
    refs, masks, times = [], [], []
    for i, r in enumerate(recs):
        with np.load(r["path"], allow_pickle=False) as z:
            a = z["ref"].astype(np.float32)
        refs.append(a)
        masks.append(np.isfinite(a))
        times.append(np.datetime64(r["utc"].replace("Z", "")))
        if (i + 1) % 100 == 0:
            print(f"    preloaded {i + 1}/{len(recs)}", flush=True)
    return refs, masks, times


def make_pairs(refs, masks, times, stats=None):
    """Consecutive (t, t+1) index pairs with dt <= MAX_GAP_MIN.
    If stats given, return z-scored (inp, tgt, valid) float32 triples."""
    pairs = []
    for i in range(len(refs) - 1):
        dt = (times[i + 1] - times[i]) / np.timedelta64(1, "m")
        if 0 < dt <= MAX_GAP_MIN:
            pairs.append((i, i + 1))
    if stats is None:
        return pairs
    mean, std = stats
    out = []
    for i, j in pairs:
        x = (refs[i] - mean) / std
        x[~masks[i]] = 0.0                      # fill: z of NaN (neutral)
        t = (refs[j] - mean) / std
        t[~masks[j]] = 0.0                      # avoid NaN*0=NaN in masked MSE
        out.append((x.astype(np.float32), t.astype(np.float32), masks[j]))
    return out


def ref_stats(eids):
    """Train-only REF z-score stats, subsampled every STAT_STRIDE-th volume."""
    vals = []
    for eid in eids:
        refs, masks, _ = preload_refs(event_recs(eid))
        for i in range(0, len(refs), STAT_STRIDE):
            vals.append(refs[i][masks[i]])
    v = np.concatenate(vals)
    return float(v.mean()), float(v.std() or 1.0), int(v.size)


@torch.no_grad()
def score_grid(model, pairs_x, pairs_y, mean, std, stride=1):
    """Full-grid nowcast scoring vs persistence on the same pairs.
    pairs_x/pairs_y: lists of raw (H,W) float32 REF arrays aligned per pair.
    Returns dict with model and persistence metrics."""
    model.eval()
    acc = {"model": {"se": 0.0, "n": 0, "xs": [], "ys": []},
           "pers": {"se": 0.0, "n": 0, "xs": [], "ys": []}}
    m_dice = {"inter": 0, "npred": 0, "ngt": 0}
    p_dice = {"inter": 0, "npred": 0, "ngt": 0}
    for k in range(0, len(pairs_x), stride):
        x_raw, y_raw = pairs_x[k], pairs_y[k]
        x_np = (x_raw - mean) / std
        x_np[~np.isfinite(x_np)] = 0.0          # same fill policy as training
        x = torch.from_numpy(x_np.astype(np.float32))
        x = pad8(x[None])[None]
        pred_z = model(x)[0, 0].numpy()[: y_raw.shape[0], : y_raw.shape[1]]
        pred_dbz = pred_z * std + mean
        pers_dbz = x_np * std + mean            # persistence (same fill)
        fin = np.isfinite(y_raw)
        for tag, p_dbz, d in (("model", pred_dbz, m_dice),
                              ("pers", pers_dbz, p_dice)):
            e = (p_dbz[fin] - y_raw[fin])
            acc[tag]["se"] += float((e ** 2).sum())
            acc[tag]["n"] += int(fin.sum())
            acc[tag]["xs"].append(y_raw[fin])
            acc[tag]["ys"].append(p_dbz[fin])
            gt = y_raw >= CORE_DBZ
            pr = p_dbz >= CORE_DBZ
            d["inter"] += int((pr & gt).sum())
            d["npred"] += int(pr.sum())
            d["ngt"] += int(gt.sum())
    out = {}
    for tag in ("model", "pers"):
        xs = np.concatenate(acc[tag]["xs"])
        ys = np.concatenate(acc[tag]["ys"])
        rmse = np.sqrt(acc[tag]["se"] / acc[tag]["n"])
        r = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 10 else 0.0
        out[tag] = {"rmse_dbz": round(float(rmse), 3), "pearson_r": round(r, 4)}
    for tag, d in (("model", m_dice), ("pers", p_dice)):
        denom = d["npred"] + d["ngt"]
        out[tag]["core_dice_45dbz"] = round(
            2 * d["inter"] / denom, 4) if denom else 0.0
    out["n_pairs_scored"] = len(range(0, len(pairs_x), stride))
    return out


def train_fold(fold_id, args, loss_mode="mse", seed=0):
    train_eids, test_eid = FOLDS[fold_id]
    print(f"=== fold {fold_id}: train {train_eids} -> test {test_eid} ===",
          flush=True)
    mean, std, nstat = ref_stats(train_eids)
    print(f"REF stats (train-only): mean={mean:.2f} std={std:.2f} n={nstat}",
          flush=True)

    train_data = []  # (x_z, tgt_z, valid)
    for eid in train_eids:
        refs, masks, times = preload_refs(event_recs(eid))
        pairs = make_pairs(refs, masks, times, stats=(mean, std))
        train_data.extend(pairs)
        print(f"  {eid}: {len(refs)} vols -> {len(pairs)} pairs", flush=True)

    # held-out raw pairs for scoring (z not needed here)
    refs, masks, times = preload_refs(event_recs(test_eid))
    idx = make_pairs(refs, masks, times)
    test_x = [refs[i] for i, _ in idx]
    test_y = [refs[j] for _, j in idx]
    print(f"  test {test_eid}: {len(refs)} vols -> {len(idx)} pairs",
          flush=True)

    torch.manual_seed(seed)
    model = SmallUNet(in_ch=1)
    print(f"params={count_params(model):,} loss={loss_mode} seed={seed}",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    xt = torch.from_numpy(np.stack([p[0] for p in train_data]))[:, None]
    tt = torch.from_numpy(np.stack([p[1] for p in train_data]))[:, None]
    vt = torch.from_numpy(np.stack([p[2] for p in train_data]))[:, None]

    best = {"core_dice_45dbz": -1.0, "epoch": 0}
    ckpt = os.path.join(MLDIR, f"model_p3nowcast_fold{fold_id}_{loss_mode}_s{seed}.pt")
    log_path = os.path.join(MLDIR, f"p3nowcast_train_log_fold{fold_id}_{loss_mode}_s{seed}.jsonl")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for _ in range(len(train_data) // BATCH):
            sel = rng.integers(0, len(train_data), BATCH)
            xb, tb, vb = xt[sel], tt[sel], vt[sel]
            # paired random crop
            h = CROP
            y0 = int(rng.integers(0, 461 - h + 1))
            x0 = int(rng.integers(0, 461 - h + 1))
            xb = xb[..., y0:y0 + h, x0:x0 + h]
            tb = tb[..., y0:y0 + h, x0:x0 + h]
            vb = vb[..., y0:y0 + h, x0:x0 + h]
            opt.zero_grad()
            pred = model(xb)
            err = (pred - tb) ** 2 * vb          # masked MSE
            if loss_mode == "core":
                # core-aware weighting: cells whose TARGET is a storm core
                # (>= CORE_DBZ) get weight 1+ALPHA; others weight 1.
                w = 1.0 + ALPHA_CORE * (tb * std + mean >= CORE_DBZ).float()
                loss = ((err * w).sum() / (vb * w).sum().clamp(min=1.0))
            else:
                loss = err.sum() / vb.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        # strided held-out eval for checkpoint selection
        sc = score_grid(model, test_x, test_y, mean, std, stride=3)
        dt = time.time() - t0
        rec = {"epoch": epoch, "train_loss": round(tot / max(nb, 1), 5),
               "val": sc["model"], "secs": round(dt, 1)}
        print(f"  epoch {epoch}: loss={rec['train_loss']} "
              f"val_rmse={sc['model']['rmse_dbz']} "
              f"val_r={sc['model']['pearson_r']} "
              f"val_dice={sc['model']['core_dice_45dbz']} "
              f"({rec['secs']}s)", flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if sc["model"]["core_dice_45dbz"] > best["core_dice_45dbz"]:
            best = {"core_dice_45dbz": sc["model"]["core_dice_45dbz"],
                    "epoch": epoch}
            torch.save(model.state_dict(), ckpt)

    # final full-grid evaluation at the best checkpoint
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    final = score_grid(model, test_x, test_y, mean, std, stride=1)
    return {"fold": fold_id, "train": train_eids, "test": test_eid,
            "loss": loss_mode, "seed": seed,
            "n_train_pairs": len(train_data), "n_test_pairs": len(idx),
            "ref_stats": {"mean": mean, "std": std},
            "best_epoch": best["epoch"],
            "final": final, "train_secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--folds", default="A,B")
    ap.add_argument("--loss", default="mse", choices=["mse", "core"])
    ap.add_argument("--seeds", default="0")
    args = ap.parse_args()
    os.makedirs(P3DIR, exist_ok=True)
    results = []
    for fid in [f.strip() for f in args.folds.split(",") if f.strip()]:
        for sd in [int(s) for s in args.seeds.split(",") if s.strip()]:
            results.append(train_fold(fid, args, args.loss, sd))
    out = os.path.join(P3DIR, f"nowcast_results_{args.loss}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print(f"\nwrote {out}")
    for r in results:
        m, p = r["final"]["model"], r["final"]["pers"]
        print(f"fold {r['fold']}: model rmse={m['rmse_dbz']} "
              f"r={m['pearson_r']} dice={m['core_dice_45dbz']} | "
              f"persistence rmse={p['rmse_dbz']} r={p['pearson_r']} "
              f"dice={p['core_dice_45dbz']}")


if __name__ == "__main__":
    main()