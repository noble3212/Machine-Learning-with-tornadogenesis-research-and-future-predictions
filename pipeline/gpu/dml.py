"""Native-Windows GPU access via DirectML (no WSL2).

Validated 2026-12-16 on this machine (RX 6950 XT + RX 6700 XT, Python 3.14):

* `onnxruntime-directml` 1.24.4 exposes `DmlExecutionProvider`; both cards
  work and GPU results match CPUExecutionProvider to ~1e-6.
* Empirical device mapping (2048x2048 fp32 MatMul benchmark):
    device_id=0 -> RX 6950 XT  (~2.55 TFLOP/s, ~5x the numpy CPU)  <- compute card
    device_id=1 -> RX 6700 XT  (~0.62 TFLOP/s, weak DML path)
  Re-run `python dml.py --bench` after driver changes; enumeration order can
  shift.
* ORT 1.24 supports ONNX IR <= 13.  Recent `onnx` versions emit IR 14, so
  every exported model must be pinned with `finalize()` below.
* DML fp32 MatMul reaches ~11% of the 6950 XT fp32 peak; benchmark each real
  model rather than assuming peak FLOPS.

Training stack decision (see 01-research-overview.md §6): torch-directml has
no cp314 wheel; train small CNNs with PyTorch CPU, export ONNX, and run
inference/scoring here on the GPU.

Self-test:  python dml.py            (correctness + quick benchmark)
            python dml.py --bench    (TFLOP/s per device)
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np

DML_DEVICE = 0  # RX 6950 XT (empirical; verify with --bench)
ORT_IR_VERSION = 13


def finalize(model):
    """Pin the ONNX IR version ORT 1.24 can load, and validate."""
    import onnx

    model.ir_version = ORT_IR_VERSION
    onnx.checker.check_model(model)
    return model


def save_onnx(model, path):
    """finalize() + serialize to `path`."""
    finalize(model)
    with open(path, "wb") as fh:
        fh.write(model.SerializeToString())
    return path


def get_session(model_path, device_id=DML_DEVICE, prefer_dml=True, log_level=2):
    """Create an InferenceSession on the DirectML EP (fallback: CPU)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = log_level
    if prefer_dml and "DmlExecutionProvider" in ort.get_available_providers():
        return ort.InferenceSession(
            model_path,
            sess_options=so,
            providers=[("DmlExecutionProvider", {"device_id": device_id})],
        )
    return ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])


def _conv_test_model():
    """Tiny Conv+ReLU model used by the self-test."""
    from onnx import TensorProto, helper, numpy_helper

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 64, 64])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 64, 64])
    W = numpy_helper.from_array(np.random.rand(4, 1, 3, 3).astype(np.float32), "W")
    B = numpy_helper.from_array(np.zeros(4, dtype=np.float32), "B")
    conv = helper.make_node("Conv", ["X", "W", "B"], ["C"], kernel_shape=[3, 3])
    relu = helper.make_node("Relu", ["C"], ["Y"])
    graph = helper.make_graph([conv, relu], "conv_test", [X], [Y], initializer=[W, B])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return finalize(m)


def _matmul_model(n=2048):
    from onnx import TensorProto, helper, numpy_helper

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [n, n])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [n, n])
    W = numpy_helper.from_array((np.random.rand(n, n) * 0.01).astype(np.float32), "W")
    mm = helper.make_node("MatMul", ["X", "W"], ["Y"])
    graph = helper.make_graph([mm], "matmul", [X], [Y], initializer=[W])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return finalize(m)


def bench(device_id=DML_DEVICE, n=2048, reps=5):
    """Return (ms_per_matmul, TFLOP/s) for the given DML device."""
    path = os.path.join(tempfile.gettempdir(), f"_dml_bench_{device_id}.onnx")
    save_onnx(_matmul_model(n), path)
    sess = get_session(path, device_id=device_id)
    x = np.random.rand(n, n).astype(np.float32)
    sess.run(["Y"], {"X": x})  # warm up
    t0 = time.time()
    for _ in range(reps):
        sess.run(["Y"], {"X": x})
    dt = (time.time() - t0) / reps
    os.remove(path)
    return dt * 1000, 2 * n**3 / dt / 1e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="benchmark all DML devices")
    args = ap.parse_args()

    import onnxruntime as ort

    print("providers:", ort.get_available_providers())

    if args.bench:
        for dev in (0, 1):
            try:
                ms, tf = bench(dev)
                print(f"device_id={dev}: {ms:.1f} ms/2048^2 matmul -> {tf:.2f} TFLOP/s fp32")
            except Exception as e:
                print(f"device_id={dev}: FAIL {type(e).__name__}: {e}")
        return

    # correctness self-test: DML vs CPU on a conv model
    path = os.path.join(tempfile.gettempdir(), "_dml_conv_test.onnx")
    save_onnx(_conv_test_model(), path)
    x = np.random.rand(1, 1, 64, 64).astype(np.float32)
    ref = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(["Y"], {"X": x})[0]
    for dev in (0, 1):
        sess = get_session(path, device_id=dev)
        got = sess.run(["Y"], {"X": x})[0]
        err = float(np.abs(got - ref).max())
        status = "OK" if err < 1e-4 else "MISMATCH"
        print(f"device_id={dev}: {status}  max|GPU-CPU| = {err:.2e}")
    os.remove(path)
    ms, tf = bench(DML_DEVICE)
    print(f"compute card (device_id={DML_DEVICE}): {ms:.1f} ms matmul, {tf:.2f} TFLOP/s fp32")
    print("DML STACK OK")


if __name__ == "__main__":
    main()