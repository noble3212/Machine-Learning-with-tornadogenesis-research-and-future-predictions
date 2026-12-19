"""Phase 1B — export the trained storm-core U-Net to ONNX (IR <= 13) and
run inference on DirectML (RX 6950 XT, device 0) vs CPU.

Spec compliance:
  * ONNX IR pinned to 13 via gpu/dml.finalize() (ORT 1.24 requirement).
  * Documents input/output shapes and the operator set (printed + saved JSON).
  * CPU-vs-GPU numerical consistency check on held-out volumes.
  * Timing benchmark: ms/volume on CPU vs DML device 0.

Usage:
  python export_onnx.py                 # export + consistency + benchmark
  python export_onnx.py --bench-only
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
from dataset_build import MLDIR  # noqa: E402
from train_segmenter import load_norm_stats, load_volume, pad8  # noqa: E402
from unet import SmallUNet  # noqa: E402
import dml  # noqa: E402

ONNX_PATH = os.path.join(MLDIR, "unet_stormcore.onnx")
DOC_PATH = os.path.join(MLDIR, "onnx_model_doc.json")


def export():
    model = SmallUNet()
    state = torch.load(os.path.join(MLDIR, "model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    dummy = torch.randn(1, 2, 480, 480)
    model_pb = _export_to_buffer(model, dummy)   # finalize() pins IR 13 + validates
    with open(ONNX_PATH, "wb") as fh:
        fh.write(model_pb.SerializeToString())
    return ONNX_PATH


def _export_to_buffer(model, dummy):
    """torch.onnx.export to a bytes buffer (avoid temp file), then finalize."""
    import io
    import onnx

    buf = io.BytesIO()
    torch.onnx.export(
        model, dummy, buf, export_params=True, opset_version=17,
        input_names=["x"], output_names=["logit"],
        dynamic_axes={"x": {0: "batch"}, "logit": {0: "batch"}},
    )
    model_pb = onnx.load_from_string(buf.getvalue())
    return dml.finalize(model_pb)


def document():
    """Record shapes + operators for the deliverable."""
    import onnx

    m = onnx.load(ONNX_PATH)
    ops = sorted({n.op_type for n in m.graph.node})
    doc = {
        "file": os.path.basename(ONNX_PATH),
        "ir_version": m.ir_version,
        "opset": [(d.domain or "ai.onnx", d.version) for d in m.opset_import],
        "inputs": [{"name": "x", "dtype": "float32", "shape": ["batch", 2, 480, 480],
                    "note": "NCHW; 461x461 grids zero-padded to 480x480 (divisible by 32); "
                            "channels = z-scored REF, VEL (train stats); NaN fills applied"}],
        "outputs": [{"name": "logit", "dtype": "float32", "shape": ["batch", 1, 480, 480],
                     "note": "storm-core logit; apply sigmoid; threshold 0.5; crop back to 461"}],
        "operators": ops,
        "dml_compatibility": "Conv/BN/ReLU/MaxPool/ConvTranspose/Cat/Sigmoid all supported "
                             "by onnxruntime-directml (validated in Phase 1 dml.py self-test)",
    }
    with open(DOC_PATH, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps(doc, indent=1))
    return doc


def run_inference(device_id=None, limit=8):
    """Run the ONNX model on DML device_id (or CPU if None); return probs + timing."""
    import onnxruntime as ort

    with open(os.path.join(MLDIR, "splits.json"), encoding="utf-8") as fh:
        splits = json.load(fh)
    val_recs = splits["val"]
    for r in val_recs:
        r["path"] = os.path.join(MLDIR, "volumes", r["radar"], r["date"], r["file"])
    stats = load_norm_stats()

    if device_id is None:
        sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        tag = "cpu"
    else:
        sess = dml.get_session(ONNX_PATH, device_id=device_id)
        tag = f"dml{device_id}"
    xs = []
    for rec in val_recs[:limit]:
        x, _ = load_volume(rec, stats)
        xs.append(pad8(x)[None])
    x = np.concatenate(xs, axis=0).astype(np.float32)
    # warm-up
    sess.run(None, {"x": x[:1]})
    t0 = time.time()
    out = sess.run(None, {"x": x})[0]
    dt = (time.time() - t0) / len(xs)
    print(f"{tag}: {len(xs)} volumes in {dt * len(xs):.2f}s -> {dt * 1000:.0f} ms/volume "
          f"(output {out.shape})")
    return out, dt, tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--limit", type=int, default=8)
    args = ap.parse_args()

    if not args.bench_only:
        export()
        import onnx
        m = onnx.load(ONNX_PATH)
        print(f"exported {ONNX_PATH}  IR={m.ir_version}  "
              f"nodes={len(m.graph.node)}")
        document()

    cpu_out, cpu_dt, _ = run_inference(device_id=None, limit=args.limit)
    gpu_out, gpu_dt, tag = run_inference(device_id=dml.DML_DEVICE, limit=args.limit)
    diff = float(np.abs(cpu_out - gpu_out).max())
    # thresholded-mask agreement
    a = (cpu_out > 0).astype(np.uint8)
    b = (gpu_out > 0).astype(np.uint8)
    agree = float((a == b).mean())
    print(f"CPU vs {tag}: max|diff| = {diff:.2e}  mask agreement = {agree:.4f}  "
          f"speedup = {cpu_dt / gpu_dt:.1f}x")
    result = {"cpu_ms_per_vol": round(cpu_dt * 1000, 1),
              "gpu_ms_per_vol": round(gpu_dt * 1000, 1),
              "speedup": round(cpu_dt / gpu_dt, 1),
              "max_abs_diff": diff, "mask_agreement": agree,
              "gpu_device": tag}
    with open(os.path.join(MLDIR, "cpu_gpu_benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result))


if __name__ == "__main__":
    main()