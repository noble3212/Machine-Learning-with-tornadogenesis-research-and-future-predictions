"""Phase 1E deployment — export the 5-channel storm-core U-Net to ONNX and
validate the DirectML inference path (Priority 2, 2026-12-17).

Checks performed:
  1. ONNX export (IR pinned <= 13 via gpu/dml.finalize, opset 17).
  2. Preprocessing parity: mc_experiment.load_volume arrays reproduce an
     independent inline normalization of the raw npz (bitwise equal).
  3. Numerical consistency: torch (CPU) vs ORT-CPU vs ORT-DML logits on a
     subset of held-out volumes (max abs diff reported).
  4. Full-event inference: all KDMX 2024-05-21 _mc volumes through DML;
     segmentation metrics recomputed from DML predictions must match the
     torch metrics (Dice/IoU/P/R agreement), plus ms/volume, throughput,
     and process memory (psutil if available).

Outputs (store/ml/):
  unet_stormcore_mc5.onnx        the deployed model
  onnx_model_doc_mc5.json        shapes / opset / operator documentation
  mc5_deployment_results.json    all validation numbers

Usage:  python export_mc_onnx.py [--model model_mc_full.pt] [--bench-limit 32]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gpu"))
import dml  # noqa: E402
from dataset_build import MLDIR  # noqa: E402
from train_segmenter import pad8  # noqa: E402
from unet import SmallUNet  # noqa: E402
from mc_experiment import (CHANNEL_SETS, TRAIN_DIR, VAL_DIR, STATS_PATH,
                           list_recs, load_volume, preload, evaluate)

ONNX_PATH = os.path.join(MLDIR, "unet_stormcore_mc5.onnx")
DOC_PATH = os.path.join(MLDIR, "onnx_model_doc_mc5.json")
RESULTS_PATH = os.path.join(MLDIR, "mc5_deployment_results.json")
CHANS = CHANNEL_SETS["full"]  # ['ref', 'vel', 'sw', 'zdr', 'rho']


def load_model(model_name):
    model = SmallUNet(in_ch=len(CHANS))
    path = os.path.join(MLDIR, model_name)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - DML-saved checkpoints serialize
        # device tensors via a numpy-rebuild global not on the
        # weights_only allowlist; our own checkpoints are trusted.
        state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model


def export(model):
    import io
    import onnx
    buf = io.BytesIO()
    dummy = torch.randn(1, len(CHANS), 480, 480)
    torch.onnx.export(model, dummy, buf, export_params=True, opset_version=17,
                      input_names=["x"], output_names=["logit"],
                      dynamic_axes={"x": {0: "batch"}, "logit": {0: "batch"}})
    model_pb = onnx.load_from_string(buf.getvalue())
    model_pb = dml.finalize(model_pb)  # pins IR 13 + validates
    with open(ONNX_PATH, "wb") as fh:
        fh.write(model_pb.SerializeToString())
    return model_pb


def document():
    import onnx
    m = onnx.load(ONNX_PATH)
    doc = {
        "file": os.path.basename(ONNX_PATH),
        "ir_version": m.ir_version,
        "opset": [(d.domain or "ai.onnx", d.version) for d in m.opset_import],
        "inputs": [{"name": "x", "dtype": "float32",
                    "shape": ["batch", len(CHANS), 480, 480],
                    "note": "NCHW; 461x461 grids zero-padded to 480x480; "
                            "channel order: " + ",".join(CHANS) +
                            " — z-scored with train-only stats "
                            "(norm_stats_mc.json); NaN fills: ref/rho->train "
                            "min, vel/sw/zdr->0 (mc_experiment.normalize_mc)"}],
        "outputs": [{"name": "logit", "dtype": "float32",
                     "shape": ["batch", 1, 480, 480],
                     "note": "storm-core logit; sigmoid; threshold 0.5; "
                             "crop back to 461x461"}],
        "operators": sorted({n.op_type for n in m.graph.node}),
        "dml_compatibility": "same op set as the validated 2-channel export "
                             "(Conv/BN/ReLU/MaxPool/ConvTranspose/Cat/Sigmoid)",
    }
    with open(DOC_PATH, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    return doc


def preprocessing_parity(rec, stats):
    """mc_experiment.load_volume vs independent inline normalization."""
    x_pipe, m_pipe = load_volume(rec, CHANS, stats)
    with np.load(rec["path"]) as z:
        chans = []
        for k in CHANS:
            a = z[k].astype(np.float64)
            s = stats[k]
            a = (a - s["mean"]) / s["std"]
            fill = 0.0 if k in ("vel", "sw", "zdr") else s["min"]
            a[~np.isfinite(z[k])] = (fill - s["mean"]) / s["std"] \
                if k in ("ref", "rho") else fill
            chans.append(a.astype(np.float32))
        x_ref = np.stack(chans)
        m_ref = torch.from_numpy(z["mask"][None].astype(np.float32))
    return bool(np.array_equal(x_pipe.numpy(), x_ref)), \
        bool(torch.equal(m_pipe, m_ref))


@torch.no_grad()
def torch_logits(model, xs):
    return torch.cat([model(x[None]) for x in xs]).numpy()


def metrics_from_probs(probs, masks, threshold=0.5):
    tp = fp = fn = 0
    iou_sum = dice_sum = 0.0
    for prob, gt in zip(probs, masks):
        prob = prob[: gt.shape[-2], : gt.shape[-1]]  # crop pad8 back to 461
        pred = (prob >= threshold).astype(np.uint8)
        tp += int(((pred == 1) & (gt == 1)).sum())
        fp += int(((pred == 1) & (gt == 0)).sum())
        fn += int(((pred == 0) & (gt == 1)).sum())
        inter = int(((pred == 1) & (gt == 1)).sum())
        union = int(((pred == 1) | (gt == 1)).sum())
        if union:
            iou_sum += inter / union
        if pred.sum() + gt.sum():
            dice_sum += 2 * inter / (pred.sum() + gt.sum())
    n = len(masks)
    return {"dice": dice_sum / max(n, 1), "iou": iou_sum / max(n, 1),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "n_vol": n}


def mem_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_mc_full.pt")
    ap.add_argument("--bench-limit", type=int, default=32,
                    help="volumes for the CPU-vs-GPU benchmark subset")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--channels", default=None,
                    help="mc_experiment channel-set name, e.g. "
                         "refvelzrhrho (default: full)")
    ap.add_argument("--out-tag", default="mc5",
                    help="artifact name suffix; avoids clobbering the "
                         "existing mc5 deployment artifacts")
    args = ap.parse_args()

    global CHANS, ONNX_PATH, DOC_PATH, RESULTS_PATH
    if args.channels:
        CHANS = CHANNEL_SETS[args.channels]
    tag = args.out_tag
    ONNX_PATH = os.path.join(MLDIR, f"unet_stormcore_{tag}.onnx")
    DOC_PATH = os.path.join(MLDIR, f"onnx_model_doc_{tag}.json")
    RESULTS_PATH = os.path.join(MLDIR, f"{tag}_deployment_results.json")

    import onnxruntime as ort

    out = {"model": args.model, "channels": CHANS}
    val_recs = list_recs(VAL_DIR)
    with open(STATS_PATH, encoding="utf-8") as fh:
        stats = json.load(fh)

    model = load_model(args.model)

    # 2. preprocessing parity (independent reimplementation check)
    ok_x, ok_m = True, True
    for rec in val_recs[:5]:
        a, b = preprocessing_parity(rec, stats)
        ok_x, ok_m = ok_x and a, ok_m and b
    out["preprocessing_parity"] = {"channels_bitwise_equal": ok_x,
                                   "masks_equal": ok_m}
    print(f"preprocessing parity: channels={ok_x} masks={ok_m}", flush=True)

    # 1. ONNX export + documentation
    t0 = time.time()
    export(model)
    doc = document()
    out["onnx"] = {"ir_version": doc["ir_version"], "opset": doc["opset"],
                   "export_sec": round(time.time() - t0, 1),
                   "operators": doc["operators"]}
    print(f"exported {ONNX_PATH} (IR {doc['ir_version']}, "
          f"{doc['opset']}) in {out['onnx']['export_sec']}s", flush=True)

    # 3. numerical consistency: torch vs ORT-CPU vs ORT-DML (subset)
    sub = val_recs[: args.bench_limit]
    train_data = preload(sub, CHANS, stats)
    xs = [pad8(x) for x, _ in train_data]
    masks = [m[0].numpy() for _, m in train_data]
    with torch.no_grad():
        t_out = torch_logits(model, xs)
    sess_cpu = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    t_cpu = time.time()
    cpu_out = sess_cpu.run(None, {"x": np.stack(xs)})[0]
    cpu_dt = time.time() - t_cpu
    sess_dml = dml.get_session(ONNX_PATH, device_id=args.device)
    sess_dml.run(None, {"x": np.stack(xs[:1])})  # warm-up
    t0 = time.time()
    dml_out = sess_dml.run(None, {"x": np.stack(xs)})[0]
    dml_dt = time.time() - t0
    out["consistency"] = {
        "n": len(xs),
        "torch_vs_ortcpu_maxabs": float(np.abs(t_out - cpu_out).max()),
        "torch_vs_ortdml_maxabs": float(np.abs(t_out - dml_out).max()),
        "ortcpu_vs_ortdml_maxabs": float(np.abs(cpu_out - dml_out).max()),
    }
    print(f"consistency: {out['consistency']}", flush=True)

    # 4. full-event DML inference: performance + metric agreement.
    # NOTE: a single 261-volume batch silently corrupts outputs from volume
    # ~115 onward on ORT-DML (deterministic; max logit diff ~53 vs chunked
    # runs) - a large-tensor limitation. Chunked batches of 32 match torch
    # on every volume, so chunking is mandatory for full-event runs.
    CHUNK = 32
    all_data = preload(val_recs, CHANS, stats)
    x_all = np.stack([pad8(x) for x, _ in all_data])
    m_all = [m[0].numpy() for _, m in all_data]
    mem_before = mem_mb()
    sess_dml.run(None, {"x": x_all[:1]})  # warm-up
    t0 = time.time()
    chunks = [sess_dml.run(None, {"x": x_all[i:i + CHUNK]})[0]
              for i in range(0, len(val_recs), CHUNK)]
    logits_all = np.concatenate(chunks)[:, 0]
    probs_all = 1.0 / (1.0 + np.exp(-logits_all))
    dml_total = time.time() - t0
    n = len(val_recs)
    out["full_event"] = {
        "n_vol": n, "dml_chunk": CHUNK,
        "dml_total_sec": round(dml_total, 1),
        "dml_ms_per_vol": round(dml_total / n * 1000, 1),
        "dml_vol_per_min": round(n / dml_total * 60, 1),
        "cpu_ms_per_vol_bench": round(cpu_dt / len(xs) * 1000, 1),
        "process_rss_mb": mem_mb(), "rss_before_mb": mem_before,
        "large_batch_note": "single batch >~115 volumes corrupts tail "
                            "outputs on ORT-DML; chunk at 32",
    }
    dml_met = metrics_from_probs(probs_all, m_all)
    with torch.no_grad():
        t_logits = np.stack([model(pad8(x)[None]).numpy()[0, 0]
                             for x, _ in all_data])
        t_probs = 1.0 / (1.0 + np.exp(-t_logits))
    torch_met = metrics_from_probs(t_probs, m_all)
    out["full_event"]["dml_vs_torch_logit_maxabs_all"] = float(
        np.abs(logits_all - t_logits).max())
    out["full_event"]["dml_vs_torch_prob_maxabs_all"] = float(
        np.abs(probs_all - t_probs).max())
    out["full_event"]["metrics_dml"] = {k: round(v, 4) if isinstance(v, float)
                                        else v for k, v in dml_met.items()}
    out["full_event"]["metrics_torch"] = {k: round(v, 4) if isinstance(v, float)
                                          else v for k, v in torch_met.items()}
    print(f"full event: {out['full_event']}", flush=True)
    print(f"metrics DML  : {out['full_event']['metrics_dml']}", flush=True)
    print(f"metrics torch: {out['full_event']['metrics_torch']}", flush=True)

    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()