"""Phase 2 — ONE temporal-model experiment (scoped, per directive).

Question: does a small temporal (GRU) model over the per-point storm
structure series — plus R6 environmental features where available — improve
held-out-event tornadic-vs-nontornadic discrimination over the existing
feat11 / early-window baselines (store/ml/phase2/precursor_results.json)?

Data (existing, no rebuild):
  tracks_{eid}_mc.npz for KTLX20130520, KDMX20240521, KDMX20230331:
    pts_feat (n, maxn, 10): per-scan [area, ref_max, vel_max, vel_min, rot,
      sw_ring_max, sw_core_mean, zdr_core_max, zdr_core_min, rho_core_min]
    pts_tmin (n, maxn): minutes from event start (same origin as labels)
    labels: 1 tornadic / 0 nontornadic / -1 ambiguous (excluded)
  Sequence channels: the 10 pt features + inter-scan dt (min).

Environment (rule R6: latest valid pre-prediction cycle per track):
  PER-TRACK joins from ml/env_pertrack.py (env_tracks_<EID>.npz):
  HRRR sampled at each track's OWN first-scan location; joined cycle =
  latest with valid_time <= first-scan time. Replaces the earlier
  centroid+single-cycle env jsons (documented mismatch fix, Task 2).
  KTLX20130520: NO env (HRRR bucket starts 2014-07-30) -> env-missing
  flag per rule R7, never substituted.
  Variables: cape_surface, cin_surface, hlcy_0_1km, hlcy_0_3km,
    shear_850_500 (derived), mslp (hPa), tmp_2m (C).
  Join time: the track's FIRST scan (when a discriminator would first act).

Model (small, CPU): 1-layer GRU(11 -> 32) over the masked sequence; last
hidden state concatenated with the standardized env vector (+ missing flag)
-> Linear(40->32) ReLU -> Linear(32->1). BCE with balanced pos_weight.
AdamW 1e-3, 60 epochs (train to convergence — small data), grad clip 1.0.
3 seeds per variant; LOEO over the 5 events; variants:
  radar      : sequence only
  radar+env  : sequence + env vector (KTLX tracks carry missing flag)
Reference: feat11 / early results are re-read from precursor_results.json
(same folds, same metrics helpers) — not retrained.

Metrics per fold (mean +- std over seeds): AUC, POD/FAR/CSI @0.5, ECE,
Brier. Ambiguous tracks excluded. n=3 events => preliminary only.

Output: store/ml/phase2/temporal_results.json
Usage: python phase2_temporal.py [--epochs 60] [--seeds 0,1,2]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P2DIR = os.path.join(HERE, "..", "store", "ml", "phase2")

from phase2_baseline import prf  # noqa: E402
from phase2_precursors import ece  # noqa: E402

EVENTS = ["KTLX20130520", "KDMX20240521", "KDMX20230331",
          "KOHX20211211", "KDGX20190418"]
# event -> per-track env npz from ml/env_pertrack.py (None = no env, R7)
ENV_TRACKS = {
    "KTLX20130520": None,
    "KDMX20240521": "env_tracks_KDMX20240521.npz",
    "KDMX20230331": "env_tracks_KDMX20230331.npz",
    "KOHX20211211": "env_tracks_KOHX20211211.npz",
    "KDGX20190418": "env_tracks_KDGX20190418.npz",
}
ENV_NAMES = ["cape", "cin", "hlcy01", "hlcy03", "shear850_500",
             "mslp_hpa", "t2m_c", "env_missing"]
SEQ_C = 11  # 10 pt features + dt
torch.set_num_threads(min(12, os.cpu_count() or 4))


def load_env_tracks(eid, keep):
    """Per-track env vectors (n_all, 8) subset by `keep`, unit-converted.

    env_tracks_<eid>.npz stores [cape, cin, hlcy01, hlcy03, shear, mslp_Pa,
    t2m_K, missing_flag]; convert mslp -> hPa and t2m -> C to match the
    historical ENV_NAMES convention. Rows align 1:1 with the track npz.
    Returns None when no per-track env exists for the event (R7).
    """
    fn = ENV_TRACKS.get(eid)
    if not fn:
        return None
    p = os.path.join(P2DIR, fn)
    if not os.path.exists(p):
        print(f"  NOTE: {fn} missing — run ml/env_pertrack.py (R7: no substitution)")
        return None
    with np.load(p) as z:
        f = z["feat"].astype(np.float32)
    out = f[keep].copy()
    out[:, 5] = out[:, 5] / 100.0        # mslp Pa -> hPa
    out[:, 6] = out[:, 6] - 273.15       # tmp K -> C
    return out


def load_tracks(eid):
    z = np.load(os.path.join(P2DIR, f"tracks_{eid}_mc.npz"))
    return z


def event_start_utc(eid):
    from phase2_dataset import EVENTS as PD_EVENTS
    cfg = PD_EVENTS[eid]
    vf = sorted(glob.glob(os.path.join(
        HERE, "..", "store", "ml", "volumes", cfg["radar"],
        cfg["date"] + "_mc", "*.npz")))[0]
    with np.load(vf, allow_pickle=False) as zv:
        m = zv["meta"]
        s = m.item() if m.size == 1 else m
        if isinstance(s, bytes):
            s = s.decode()
        return np.datetime64(json.loads(s)["utc"].replace("Z", "")).astype("datetime64[s]")


def build_dataset(eid):
    """Sequences + labels + env for one event. Returns dict of arrays."""
    z = load_tracks(eid)
    keep = z["labels"] != -1
    pts = z["pts_feat"][keep]                  # (n, maxn, 10)
    tmin = z["pts_tmin"][keep]
    labels = z["labels"][keep]
    n, maxn, c = pts.shape
    seq = np.zeros((n, maxn, SEQ_C), dtype=np.float32)
    seq[:, :, :c] = np.nan_to_num(pts.astype(np.float32), nan=0.0)
    ln = np.zeros(n, dtype=np.int64)
    env = load_env_tracks(eid, keep)
    if env is None:
        env = np.tile(np.array([np.nan] * 7 + [1.0], dtype=np.float32),
                      (n, 1))             # R7: missing flag, never substituted
    for i in range(n):
        m = np.isfinite(tmin[i])
        ln[i] = int(m.sum())
        tt = tmin[i][m]
        if len(tt) >= 2:
            seq[i, 1:ln[i], c] = np.diff(tt).astype(np.float32)
    return dict(seq=seq, ln=ln, labels=labels, env=env, n=n)


class ManualGRUCell(torch.nn.Module):
    """nn.GRU-equivalent cell built from Linear/sigmoid/tanh only.

    torch-directml has no kernel for aten::_thnn_fused_gru_cell (its CPU
    fallback then fails in backward), so the standard GRU recursion is
    implemented explicitly — identical math to nn.GRU:
      r = o(xW_ir + hW_hr + b),  z = o(xW_iz + hW_hz + b)
      n = tanh(xW_in + r * (hW_hn + b_hn) + b_in)
      h' = (1 - z) * n + z * h
    """

    def __init__(self, in_c, hidden):
        super().__init__()
        self.hidden = hidden
        self.w_ih = torch.nn.Linear(in_c, 3 * hidden, bias=False)  # r,z,n
        self.w_hr = torch.nn.Linear(hidden, 2 * hidden, bias=False)  # r,z rec
        self.w_hn = torch.nn.Linear(hidden, hidden, bias=False)  # n rec
        self.b = torch.nn.Parameter(torch.zeros(3 * hidden))

    def step(self, x, h):
        x_r, x_z, x_n = self.w_ih(x).chunk(3, dim=-1)
        h_r, h_z = self.w_hr(h).chunk(2, dim=-1)
        h_n = self.w_hn(h)
        r = torch.sigmoid(x_r + h_r + self.b[: self.hidden])
        z = torch.sigmoid(x_z + h_z + self.b[self.hidden: 2 * self.hidden])
        n = torch.tanh(x_n + r * (h_n + self.b[2 * self.hidden:]))
        return (1.0 - z) * n + z * h


class TemporalNet(torch.nn.Module):
    def __init__(self, use_env, hidden=32, manual_gru=False):
        super().__init__()
        self.use_env = use_env
        self.manual_gru = manual_gru
        if manual_gru:
            self.mgru = ManualGRUCell(SEQ_C, hidden)
        else:
            self.gru = torch.nn.GRU(SEQ_C, hidden, num_layers=1,
                                    batch_first=True)
        din = hidden + (len(ENV_NAMES) if use_env else 0)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(din, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))

    def forward(self, x, ln, env):
        if self.manual_gru:
            B, M, C = x.shape
            h = x.new_zeros(B, self.mgru.hidden)
            # truncate at each sample's true length (matches
            # pack_padded_sequence semantics): freeze h once t >= ln[i]
            ln_t = torch.as_tensor(np.asarray(ln), dtype=torch.long)
            if ln_t.device != x.device:
                ln_t = ln_t.to(x.device)
            steps = torch.arange(M, device=x.device)[None, :]
            active = steps < ln_t[:, None]           # (B, M)
            H = torch.zeros(B, M, self.mgru.hidden, dtype=x.dtype,
                            device=x.device)
            for t in range(M):
                h_nxt = self.mgru.step(x[:, t], h)
                h = torch.where(active[:, t:t + 1], h_nxt, h)
                H[:, t] = h
            out = (H, h.unsqueeze(0))
        else:
            out = self.gru(x)                  # (B, maxn, H), (1, B, H)
        h = out[1][-1]
        if self.use_env:
            h = torch.cat([h, env], dim=1)
        return self.head(h).squeeze(-1)


def pack(batch, manual=False):
    seq, ln, lab, env = batch
    B, M, C = seq.shape
    L = int(ln.max())
    xp = np.zeros((B, L, C), dtype=np.float32)
    for i in range(B):
        xp[i, : ln[i]] = seq[i, : ln[i]]
    if manual:
        # manual GRU path: unpacked padded tensor; the recursion freezes h
        # after ln[i] steps (equivalent to pack_padded_sequence truncation)
        return (torch.from_numpy(xp),
                torch.from_numpy(env.astype(np.float32)),
                torch.from_numpy(lab.astype(np.float32)))
    x = torch.nn.utils.rnn.pack_padded_sequence(
        torch.from_numpy(xp), torch.from_numpy(ln.astype(np.int64)),
        batch_first=True, enforce_sorted=False)
    return x, torch.from_numpy(env.astype(np.float32)), torch.from_numpy(lab.astype(np.float32))


def _to_dev(t, device):
    return t.to(device) if device is not None else t


def train_one(ds_tr, ds_te, use_env, seed, epochs, batch=32, device=None,
              manual_gru=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TemporalNet(use_env, manual_gru=manual_gru)
    if device is not None:
        model = model.to(device)
    y = ds_tr["labels"]
    pw = float((y == 0).sum() / max((y == 1).sum(), 1))
    lossf = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pw).to(device) if device is not None
        else torch.tensor(pw))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    idx = np.arange(ds_tr["n"])
    for ep in range(epochs):
        model.train()
        rng.shuffle(idx)
        for b in range(0, len(idx), batch):
            sel = idx[b:b + batch]
            xb, eb, yb = pack((ds_tr["seq"][sel], ds_tr["ln"][sel],
                               ds_tr["labels"][sel], ds_tr["env"][sel]),
                              manual=manual_gru)
            if device is not None:
                if not manual_gru:
                    xb = torch.nn.utils.rnn.PackedSequence(
                        xb.data.to(device), xb.batch_sizes)
                else:
                    xb = xb.to(device)
                eb, yb = eb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(model(xb, ds_tr["ln"][sel], eb), yb)  # noqa: E501
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for b in range(0, ds_te["n"], 64):
            sel = slice(b, min(b + 64, ds_te["n"]))
            xb, eb, _ = pack((ds_te["seq"][sel], ds_te["ln"][sel],
                              ds_te["labels"][sel], ds_te["env"][sel]),
                             manual=manual_gru)
            if device is not None:
                if not manual_gru:
                    xb = torch.nn.utils.rnn.PackedSequence(
                        xb.data.to(device), xb.batch_sizes)
                else:
                    xb = xb.to(device)
                eb = eb.to(device)
            probs.append(torch.sigmoid(model(xb, ds_te["ln"][sel], eb))
                       .detach().cpu().numpy())
    return np.concatenate(probs)


def score(y, prob):
    pred = (prob >= 0.5).astype(int)
    from sklearn.metrics import roc_auc_score
    return {"auc": round(float(roc_auc_score(y, prob)), 3)
            if len(set(y)) > 1 else None,
            **prf(y, pred),
            "ece": ece(y, prob),
            "brier": round(float(np.mean((prob - y) ** 2)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="temporal_results_pertrack.json",
                    help="output json in store/ml/phase2/")
    ap.add_argument("--device", default="cpu",
                    help="cpu | dml0 | dml1 (torch-directml, venv311)")
    ap.add_argument("--gru", default="nn", choices=["nn", "manual"],
                    help="manual = Linear/sigmoid/tanh GRU recursion "
                         "(same math; required for DML — no fused-GRU "
                         "kernel exists on torch-directml)")
    ap.add_argument("--folds", default=None,
                    help="comma-separated subset of EVENTS to run "
                         "(allows splitting across concurrent processes)")
    args = ap.parse_args()
    manual_gru = args.gru == "manual"
    global EVENTS
    if args.folds:
        EVENTS = [e.strip() for e in args.folds.split(",") if e.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    device = None
    if args.device != "cpu":
        import torch_directml
        device = torch_directml.device(int(args.device.replace("dml", "")))
    print(f"device={args.device}", flush=True)

    datasets = {e: build_dataset(e) for e in EVENTS}
    for e in EVENTS:
        d = datasets[e]
        nf = float(np.nanmean(d["env"][:, -1]))
        print(f"{e}: {d['n']} tracks "
              f"({int((d['labels']==1).sum())} pos) env_missing_frac={nf:.2f}",
              flush=True)

    # env standardization stats from train events per fold (env_missing col
    # kept raw; other cols z-scored on finite train values)
    results = {"epochs": args.epochs, "seeds": seeds, "device": args.device,
               "gru": args.gru, "folds": {}}
    for test_eid in EVENTS:
        train_eids = [e for e in EVENTS if e != test_eid]
        fold = {"train": train_eids, "test": test_eid, "variants": {}}
        for use_env in (False, True):
            name = "radar+env" if use_env else "radar"
            # env stats: finite values over all train tracks
            E = np.vstack([datasets[e]["env"] for e in train_eids])
            mu, sd = np.nanmean(E, axis=0), np.nanstd(E, axis=0)
            sd = np.where(sd > 1e-9, sd, 1.0)
            def norm_env(d):
                X = d["env"].copy()
                for k in range(len(ENV_NAMES) - 1):
                    X[:, k] = np.where(np.isfinite(X[:, k]),
                                       (X[:, k] - mu[k]) / sd[k], 0.0)
                return X
            fold_scores = []
            for seed in seeds:
                probs = []
                ys = []
                for te in [test_eid]:
                    # train on BOTH train events (concatenated; pad to
                    # global max sequence width — per-event maxn differs)
                    W = max(datasets[e]["seq"].shape[1] for e in train_eids)
                    seqs = np.concatenate([
                        np.pad(datasets[e]["seq"],
                               ((0, 0), (0, W - datasets[e]["seq"].shape[1]),
                                (0, 0)))
                        for e in train_eids])
                    lns = np.concatenate([datasets[e]["ln"] for e in train_eids])
                    labs = np.concatenate([datasets[e]["labels"] for e in train_eids])
                    envs = np.concatenate([
                        norm_env(datasets[e]) for e in train_eids])
                    dT = dict(seq=seqs, ln=lns, labels=labs, env=envs,
                              n=len(labs))
                    dE = datasets[te]
                    dE = {**dE, "env": norm_env(dE)}
                    p = train_one(dT, dE, use_env, seed, args.epochs,
                                  device=device, manual_gru=manual_gru)
                    probs.append(p)
                    ys.append(dE["labels"])
                fold_scores.append(score(ys[0], probs[0]))
            agg = {}
            for k in fold_scores[0]:
                vals = [fs[k] for fs in fold_scores if fs[k] is not None]
                agg[k] = (round(float(np.mean(vals)), 3) if vals else None,
                          round(float(np.std(vals)), 3) if vals else None)
            fold["variants"][name] = agg
            print(f"  [{name}] test {test_eid}: "
                  f"AUC {agg['auc'][0]}+-{agg['auc'][1]} "
                  f"CSI {agg['csi'][0]}+-{agg['csi'][1]} "
                  f"FAR {agg['far'][0]}+-{agg['far'][1]}", flush=True)
        results["folds"][test_eid] = fold

    # reference comparison: existing baselines (same folds) from precursors
    ref_path = os.path.join(P2DIR, "precursor_results.json")
    if os.path.exists(ref_path):
        with open(ref_path, encoding="utf-8") as fh:
            ref = json.load(fh)
        results["reference_precursors"] = ref

    out = os.path.join(P2DIR, args.out)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()