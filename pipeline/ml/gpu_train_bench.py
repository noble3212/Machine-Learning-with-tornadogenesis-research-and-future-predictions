"""GPU training benchmark — torch-directml on the RX 6950 XT / 6700 XT.

Runs in the isolated Python 3.11 venv (store/venv311) with
torch 2.4.1+cpu + torch-directml 0.2.5.dev240914. The 3.14 environment is
untouched (inference-only there, via ONNX Runtime DirectML).

Benchmarks SmallUNet training (synthetic data, identical seed/data across
devices) on: cpu, directml device 0 (6950 XT), directml device 1 (6700 XT).

Reports per device:
  - wall-clock ms/step (median + mean), steps completed
  - loss curve (for CPU-vs-DML consistency: agreement within tolerance,
    NOT bitwise equality — different kernels)
  - peak VRAM if queryable (best-effort; DML may not expose it)
  - speedup vs CPU

Consistency check: train cpu and dml0 with the same seed on the same
synthetic batch sequence; compare loss sequences (mean relative deviation).

Usage (from pipeline/):
  store\venv311\Scripts\python.exe ml\gpu_train_bench.py [--steps 30]
  store\venv311\Scripts\python.exe ml\gpu_train_bench.py --device dml1
Output: store/ml/gpu_train_bench.json (merged across --device runs)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "store", "ml", "gpu_train_bench.json")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, HERE)
from unet import SmallUNet  # noqa: E402


def make_device(name):
    if name == "cpu":
        torch.set_num_threads(12)
        return torch.device("cpu")
    idx = int(name.replace("dml", ""))
    import torch_directml  # noqa: E402
    return torch_directml.device(idx)


def make_data(device, steps, batch=8, seed=0):
    """Deterministic synthetic batches: (B,2,256,256) inputs, {0,1} masks."""
    g = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(steps):
        x = g.normal(0, 1, (batch, 2, 256, 256)).astype(np.float32)
        # crude 'core' mask: thresholded smooth blob -> non-trivial Dice
        yy = (g.random((batch, 1, 256, 256)) < 0.05).astype(np.float32)
        xs.append(torch.from_numpy(x).to(device))
        ys.append(torch.from_numpy(yy).to(device))
    return xs, ys


def dice_mse_loss(logits, target, eps=1.0):
    """DML-safe loss: avoids aten::log_sigmoid (unsupported on DML -> CPU
    fallback -> autograd engine device-index assert). All ops here are
    DML-supported (sigmoid, mul, sum, sub, div, pow)."""
    b = logits.shape[0]
    p = torch.sigmoid(logits).view(b, -1)
    t = target.view(b, -1)
    inter = (p * t).sum(1)
    dice = 1.0 - (2.0 * inter + eps) / (p.sum(1) + t.sum(1) + eps)
    mse = ((p - t) ** 2).mean()
    return dice.mean() + mse


def vram_mb(device):
    try:
        if device.type != "cpu" and torch.cuda.is_available():
            return round(torch.cuda.memory_allocated(device) / 1e6, 1)
    except Exception:
        pass
    return None


def bench(device_name, steps):
    device = make_device(device_name)
    xs, ys = make_data(device, steps)
    torch.manual_seed(0)
    model = SmallUNet(in_ch=2, base=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    losses = []
    times = []
    for x, y in zip(xs, ys):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = dice_mse_loss(out, y)
        loss.backward()
        opt.step()
        if device.type != "cpu":
            torch.cuda.synchronize(device) if device.type == "cuda" else None
        times.append(time.perf_counter() - t0)
        losses.append(float(loss.item()))
    res = {
        "device": device_name,
        "steps": steps,
        "ms_per_step_median": round(float(np.median(times)) * 1e3, 2),
        "ms_per_step_mean": round(float(np.mean(times)) * 1e3, 2),
        "warmup_dropped_median": round(float(np.median(times[3:])) * 1e3, 2)
        if steps > 6 else None,
        "loss_first5": [round(v, 5) for v in losses[:5]],
        "loss_last5": [round(v, 5) for v in losses[-5:]],
        "loss_mean": round(float(np.mean(losses)), 5),
        "vram_mb": vram_mb(device),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    return res


def consistency(cpu_res, dml_res):
    a = np.array(cpu_res["loss_first5"] + cpu_res["loss_last5"])
    b = np.array(dml_res["loss_first5"] + dml_res["loss_last5"])
    rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-6)
    return {"max_rel_dev": round(float(rel.max()), 4),
            "mean_rel_dev": round(float(rel.mean()), 4),
            "note": "loss-curve agreement within tolerance; NOT bitwise"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="all",
                    help="cpu | dml0 | dml1 | all")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    devices = (["cpu", "dml0", "dml1"] if args.device == "all"
               else [args.device])
    results = {}
    for d in devices:
        print(f"== benchmarking {d} ({args.steps} steps) ...", flush=True)
        results[d] = bench(d, args.steps)
        print(json.dumps(results[d], indent=1), flush=True)

    # merge into the shared output file
    out = {}
    if os.path.exists(args.out):
        try:
            out = json.load(open(args.out))
        except Exception:
            out = {}
    out.setdefault("config", {"steps": args.steps, "model": "SmallUNet(2,16)",
                              "data": "synthetic 8x2x256x256, seed 0",
                              "opt": "AdamW lr 2e-4",
                              "loss": "Dice+MSE-on-sigmoid (DML-safe)"})
    out.setdefault("runs", {}).update(results)
    if "cpu" in out["runs"] and "dml0" in out["runs"]:
        out["consistency_cpu_vs_dml0"] = consistency(
            out["runs"]["cpu"], out["runs"]["dml0"])
        c = out["runs"]["cpu"]["ms_per_step_median"]
        for k in ("dml0", "dml1"):
            if k in out["runs"]:
                out.setdefault("speedup_vs_cpu", {})[k] = round(
                    c / out["runs"][k]["ms_per_step_median"], 2)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", os.path.normpath(args.out))


if __name__ == "__main__":
    main()