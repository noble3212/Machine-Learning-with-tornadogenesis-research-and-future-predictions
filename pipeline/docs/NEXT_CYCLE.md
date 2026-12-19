# Next Research Cycle — Prototype Consolidation (verified 2026-12-18)

## Objective
Move toward an integrated severe-weather research prototype without
expanding scope unnecessarily.

### 1. GPU training environment — Priority: Infrastructure
- Isolated Python **3.11 or 3.12** venv (3.11.9 verified installed; 3.12
  not installed — use 3.11). torch-directml 0.2.5.dev240914 ships cp311
  and cp312 Windows wheels only; it pins torch==2.4.1, torchvision==0.19.1
  (verified on PyPI 2026-12-18; no cp313/cp314).
- Leave Python 3.14 and existing ONNX/DirectML inference untouched.
- One small training benchmark vs CPU: epoch time, VRAM, loss-curve
  agreement. **Numerical consistency = loss curves + final metrics within
  tolerance over a few epochs — NOT bitwise equality** (different kernels;
  the prior 1e-6 agreement was inference-only).
- Do not assume the ~15x inference improvement applies to training.
  PyTorch-DirectML training is supported (Microsoft preview; scoped CNN
  op support — our U-Net is conv-only) but realistic speedups are
  model-dependent and often modest for sub-1M-param models. Success =
  measured speedup, no assumed multiplier.
  Source: devblogs.microsoft.com/windowsai/introducing-pytorch-directml-
  train-your-machine-learning-models-on-any-gpu/

### 2. Early-window signal validation — Priority: Scientific validity
Use the existing five-event dataset. No new event downloads.
Four controlled experiments:
1. `n_early` alone.
2. Early meteorological features WITHOUT `n_early`.
3. Early features combined with `n_early`.
4. Early features using matched observation durations (duration-matched
   cohorts: equalize n_early / early_span_min between classes).

Requirements:
- Preserve event-level LOEO splits.
- **Group-aware folds:** all tracks from one parent storm / report stay
  in the same fold (no track-level leakage of correlated positives).
- Check temporal + label leakage (early features strictly pre-anchor).
- Report AUC, PR-AUC, calibration (ECE/Brier), POD, FAR.
- **Report per-fold cohort composition; handle degenerate folds explicitly
  (KDGX2019 early cohort is 93/93 positive → AUC undefined; report
  composition, not "failure").**
- Compare results across events, not just pooled averages.

Goal: determine whether early features carry predictive information
independent of observation count and storm duration.

### 3. Integrated prototype — verify, do not rebuild
The prototype ALREADY EXISTS and runs end-to-end
(`ml/prototype_pipeline.py`, 5 events, streams separate, 15-110 s/event,
`store/ml/prototype/prototype_<EID>.json`). This cycle: verify it still
runs after any code changes, and document component outputs. Keep stream
outputs separate; do not assume combination improves predictions.

### 4. Final evaluation
- Performance on unseen events; prediction at defined pre-tornado lead
  times (**reuse `eval/metrics.py` POD/FAR/CSI-by-lead-time-bucket,
  CRPS, reliability**); false alarms / missed events; probability
  calibration; missing-data robustness (KTLX env-missing fold).
- Preserve existing baselines; document limitations.

### 5. Concurrency (user goal: run more simulations concurrently)
| worker | device | role |
|---|---|---|
| GPU 0 (RX 6950 XT, 16 GB) | DirectML/torch-directml | training benchmarks + retraining |
| GPU 1 (RX 6700 XT, 12 GB) | DirectML | secondary worker (measured 0.6 TFLOP/s — backup only) |
| CPU (capped threads) | torch CPU | early-window LOEO folds, logistic baselines |

Rules: one experiment per OS process; pin DML device per process;
`torch.set_num_threads` capped so concurrent CPU jobs do not oversubscribe;
VRAM is a non-issue (<1M-param models). torch-directml training and
ORT-DML inference are separate stacks — the <=32-volume inference chunking
rule applies to inference only.

### Scope restrictions
- No transformers or larger GRUs. No architecture searches.
- No extensive loss-function tuning. No unnecessary dataset expansion.
- No operational deployment claims.

### Definition of done
1. Isolated GPU training environment validated (benchmark logged).
2. Early-window signal independently evaluated (4 experiments, 5 events).
3. Prototype verified end-to-end after changes.
4. Evaluation report updated + backup taken (v26+) — check disk (~29 GB).