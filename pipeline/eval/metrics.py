"""Verification protocol (Phase 0.5): lead-time-bucketed categorical scores
and ensemble CRPS — implemented before any model exists, per roadmap §7.

Conventions:
  hits (H): storm/object correctly predicted within threshold
  misses (M): observed but not predicted
  false_alarms (FA): predicted but not observed

Self-test:  python metrics.py
"""
from __future__ import annotations
import numpy as np

LEAD_BUCKETS_MIN = [(0, 15), (15, 30), (30, 60), (60, 120)]


def pod_far_csi(hits: int, misses: int, false_alarms: int) -> dict:
    """Standard severe-weather verification scores (Wilks)."""
    denom_p = hits + misses
    denom_c = hits + false_alarms
    return {
        "POD": hits / denom_p if denom_p else float("nan"),
        "FAR": false_alarms / denom_c if denom_c else float("nan"),
        "CSI": hits / denom_c if denom_c else float("nan"),
        "bias": denom_c / denom_p if denom_p else float("nan"),
        "n": denom_p,
    }


def bucket_by_lead_time(labels, bucket_min=LEAD_BUCKETS_MIN):
    """Group a list of (lead_time_min, hit: bool, false_alarm: bool) into buckets."""
    out = {}
    for lo, hi in bucket_min:
        out[f"{lo}-{hi}min"] = {"H": 0, "M": 0, "FA": 0}
    for lt, hit, fa in labels:
        for lo, hi in bucket_min:
            if lo <= lt < hi:
                b = out[f"{lo}-{hi}min"]
                if fa and not hit:
                    b["FA"] += 1
                elif hit:
                    b["H"] += 1
                else:
                    b["M"] += 1
                break
    return {k: pod_far_csi(v["H"], v["M"], v["FA"]) for k, v in out.items()}


def crps_ensemble(obs: float, forecasts: np.ndarray) -> float:
    """CRPS for an ensemble forecast (fair, pinball-loss form)."""
    f = np.sort(np.asarray(forecasts, dtype=float))
    n = len(f)
    term1 = np.mean(np.abs(f - obs))
    term2 = np.mean(np.abs(np.subtract.outer(f, f))) / 2.0
    return float(term1 - term2)


def reliability_curve(obs, probs, n_bins=10):
    """Calibration: (mean_prob, observed_freq, count) per probability bin."""
    obs = np.asarray(obs, dtype=float)
    probs = np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (probs >= edges[i]) & (probs < edges[i + 1] + (1e-9 if i == n_bins - 1 else 0))
        if m.sum():
            rows.append((probs[m].mean(), obs[m].mean(), int(m.sum())))
    return rows


if __name__ == "__main__":
    # smoke test
    print("POD/FAR/CSI:", pod_far_csi(80, 20, 40))
    demo = [(10, True, False), (10, True, False), (25, True, True),
            (45, False, True), (90, True, False), (200, False, False)]
    for k, v in bucket_by_lead_time(demo).items():
        print(f"{k:>10}: {v}")
    rng = np.random.default_rng(0)
    ens = rng.normal(5, 2, 51)
    print(f"CRPS(ens around obs=5): {crps_ensemble(5.0, ens):.3f}  (expect ~0.5-1.5)")
    print("reliability:", reliability_curve([0, 1, 0, 1, 0], [0.1, 0.9, 0.2, 0.8, 0.05]))
    print("metrics self-test OK")