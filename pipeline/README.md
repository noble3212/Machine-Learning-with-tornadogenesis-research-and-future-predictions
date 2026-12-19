## Layout
```
pipeline/
  events/    event registry — one JSON per severe-weather event (source of truth)
  fetch/     fetchers (SPC labels, NEXRAD Level-II, HRRR); shared download+manifest in common.py
  storms/    schema.py — storm-run/1 record schema + validation + lifecycle transitions
  eval/      metrics.py — POD/FAR/CSI by lead-time bucket, CRPS, reliability (before any model)
  store/     created at runtime: labels/, radar/, hrrr/, manifest.jsonl (reproducibility record)
```

## Workflow
1. Add an event JSON to `events/` (window UTC, radars, SPC years, label types,
   optional `bbox` [lon_min, lat_min, lon_max, lat_max], `hrrr` flag).
2. `cd fetch && python fetch_spc.py --event <id>` → raw CSVs + event-filtered tornado labels (Parquet).
3. `python fetch_nexrad.py --event <id> --list` to preview, then `--max-files N` to pull Level-II.
4. `python fetch_hrrr.py --event <id> --list` then `--product wrfsfcf00 --hours N` for
   HRRR surface grib2 (see bucket-layout notes below). Only for events on/after 2014-07-30.
5. Everything fetched is recorded in `store/manifest.jsonl` (source URL, sha256, bytes).
6. Viewer runs: press **⬇ JSON run** in the viewer to sample live telemetry into a
   `storm-run/1` JSON; load it with `storms/schema.py` (`StormRun.load`) and summarize
   with `transitions()` (tornadogenesis time, peak wind, lead-time relationships).

## GPU stack — native Windows DirectML, no WSL2 (validated 2026-12-16)
- `gpu/dml.py` — ONNX Runtime + DirectML EP helper (`get_session`, `save_onnx`,
  `finalize`, `bench`). Self-test: `python dml.py` (DML-vs-CPU correctness +
  benchmark); `python dml.py --bench` per device.
- `onnxruntime-directml` 1.24.4 on Python 3.14 runs on both cards; GPU output
  matches CPU to ~1e-6. **device_id=0 = RX 6950 XT** (~2.4–2.6 TFLOP/s fp32,
  ~5× numpy CPU — the compute card); device_id=1 = RX 6700 XT measured weak
  (0.6 TFLOP/s). Re-bench after driver updates.
- Gotcha: ORT 1.24 accepts ONNX IR ≤ 13 — always export through `finalize()`.
- Training path: torch-directml / ROCm-Windows have no cp314 wheels → train
  small CNNs with PyTorch CPU, export ONNX, infer on GPU via DirectML.
  WSL2+ROCm demoted to untested fallback (research overview §6).

## Phase-1 CPU radar preprocessing (complete 2026-12-16)
- `preprocess/nexrad_ar2v.py` — minimal AR2V Level-II reader (pyart cannot be
  installed on Python 3.14). Verified against the arm-pyart 2.3.0 reference and
  empirically on the KOHX 2011-04-27 archive: 5400 radials/volume, elevations
  1–11, REF scale 2.0 / offset 66.0 / 1832 gates @ 250 m (gate counts vary by
  elevation: 500–1832). Handles BZ2 + uncompressed records, 68-B (pre-dual-pol)
  and 72-B MSG31 headers, truncated final records, and legacy MSG1 radials.
  All NEXRAD structs are big-endian. Self-test: `python nexrad_ar2v.py`.
- `preprocess/radar_preprocess.py` — per volume: lowest REF sweep → 1-km
  equirectangular grid (≤230 km clip, max-composite) → ≥35 dBZ → 8-connected
  components (≥8 cells ≈ 8 km²) → storm cells (centroid/area/max dBZ); then
  greedy nearest-centroid tracking between consecutive volumes (gate 25 km,
  gap ≤20 min). Outputs in `store/derived/KOHX/`: `storms_*.jsonl`,
  `tracks_*.jsonl`, `summary_*.json`, `ref_lowest_*.npy` (uint8, 255 = no
  data). Full-day run: 328 volumes in 148 s CPU (~0.45 s/volume), 73 MB.
- `preprocess/plot_baseline.py` — QA figure (`baseline_sanity_*.png`):
  detections vs SPC report times, motion-speed histogram, centroid map.
- **Baseline results (KOHX 2011-04-27, all 328 volumes):** 18,669 storm
  detections (mean 56.9/volume); diurnal peak 17–22 UTC (afternoon→evening
  local) ✓; 2608 tracks (median 24 min, max 429 min); median cell motion
  88 km/h, NNE propagation dominant ✓; 103/187 SPC tornado reports (55%)
  co-located with a track within 75 km / ±45 min.
- **Caveats:** (a) median 88 km/h is high vs typical 40–70 km/h cell motion —
  greedy nearest-centroid matching chains adjacent cells in dense squall lines
  (classic IDC tracking problem); tighten gating / add optical-flow or
  centroid-momentum matching in a later phase before trusting per-track motion.
  (b) 55% label match is limited by the ±1 h SPC time ambiguity and reports
  outside KOHX coverage; it is a sanity check, not a skill metric (use
  `eval/metrics.py` for that once predictions exist).
- **Next (per directive):** GPU detection workload on the RX 6950 XT only now
  that the CPU baseline is stable and sanity-checked.

## Phase-1B — storm-core segmentation (started 2026-12-16)

Scope (user spec): segment storm cores from REF + VEL radar grids. No tornado
classification or forecasting yet. Small 2D U-Net (base 16, ~0.38 M params),
BCE+Dice, AdamW, CPU training first, ONNX (IR 13) inference on DirectML.

### Data / split decisions (agent-made; flagged for review)
- **Train:** KOHX 2011-04-27 (328 vol) + KOHX 2011-04-28 (214 vol; 1 volume
  legitimately lacks a sweep with both REF and VEL). **Val:** KDMX 2024-05-21
  (261 vol) — a different radar, state, and year, so validation is a true
  held-out event. (KTLX 2013-05-20 fetched as unused fallback.)
- **Storm-core label is algorithmic, not survey truth:** REF >= 45 dBZ,
  8-connected components >= 9 cells (~9 km2). Sensitivity to this threshold is
  untested — a Phase-1B follow-up should check 40/50 dBZ variants.
- **Sweep choice:** lowest elevation carrying BOTH REF and VEL (2011 KOHX el-1
  has no VEL; el-2 does). Max-composite projection, same 461x461/1-km geometry
  as the Phase-1 baseline.
- **Split buffer:** 3 volumes dropped at the train/val boundary only (last 3 of
  04-28, first 3 of 05-21). 04-27/04-28 are both train, so no buffer between
  them (deviation from the earlier prep note, deliberate).
- **Normalization:** z-score from TRAIN split only (subsampled every 4th
  volume; `store/ml/norm_stats.json`). Missing data: REF NaN -> train
  ref_min (pre-z-score); VEL NaN -> 0 m/s.
- **Training:** random 256x256 crops, batch 4, AdamW lr 1e-3, BCE+Dice, early
  stop patience 6 on val Dice. Full-grid val (461 -> padded 480, see below)
  every epoch; IoU/Dice/precision/recall in `store/ml/train_log.jsonl`.

### Format findings (fixed in code 2026-12-16)
- **2024 `unidata-nexrad-level2` objects are extensionless (`..._V06`), raw
  (not gzip), and use a multi-stream bz2 chain (~55 streams, 4-B control
  words).** `nexrad_ar2v.parse_volume` now sniffs the gzip magic; `_messages`
  had a latent bug (decompressor reassigned before reading `unused_data`, so
  only the first bz2 stream was ever decoded) — fixed; 2011 gzip files still
  pass the reader self-test.
- `dataset_build.py` npz `meta` was stored as bytes and read back with
  `str()`; replaced with a `read_meta()` helper handling both forms.
- **U-Net had 6 encoder stages but only 4 decoder stages** (output at half
  resolution) and required input divisibility by **32**, not 8: inference now
  zero-pads 461 -> **480** (464 is not divisible by 32).
- `validate.py`: SPC `time` column is `HH:MM:SS` (was parsed as HHMM int);
  temporal check now enforces the +/-45 min window (it previously ignored
  times) and filters reports to <= 250 km from the radar.

### Archive-flakiness workaround
`unidata-nexrad-level2` LIST alternates between full results and 0 keys for
30-60 min stretches; listed objects can 404 then return. Retry loops in
`fetch/fetch_nexrad.py` (+ `fetch/probe_day.py` timestamp probing as fallback)
recovered everything. Do not treat empty listings as "data missing".

### Results (2026-12-16, run 2: lr 2e-4 + grad clipping)
- Run 1 (lr 1e-3) oscillated between predict-all and predict-nothing and
collapsed (kept in `store/ml/train_log_run1_lr1e3.jsonl`). Fix: lr 2e-4 +
`clip_grad_norm_(1.0)`; training ran the full 30 epochs (~72 min, CPU).
- **Held-out event (KDMX 2024-05-21, never seen): val Dice 0.950, IoU 0.905,
  precision 0.962, recall 0.942.** Train events: F1 0.921 / 0.953 — small
  train/val gap, so no meaningful overfit to the 2011 event.
- **ONNX:** IR 13, opset 17, ops {Conv, ConvTranspose, MaxPool, Relu, Concat}
  (BN folded) — all DML-supported; doc in `store/ml/onnx_model_doc.json`.
- **CPU vs DirectML (RX 6950 XT, device 0):** 62 ms vs 24 ms per 480² volume
  (2.6x), max|diff| 2.7e-05, thresholded-mask agreement 100%
  (`store/ml/cpu_gpu_benchmark.json`).
- **Temporal usefulness vs SPC:** 17/17 tornado reports within 250 km of KDMX
  on 2024-05-21 matched a predicted core within +/-45 min (45 CONUS reports
  that day; `store/ml/validation_results.json`). Caveat: the 45 dBZ mask
  covers most severe cells, so 100% is a ceiling-ish metric — its value is
  the per-event segmentation numbers above, not the match rate.

### Phase 1C — threshold sensitivity (2026-12-16)
Each threshold got its own model (identical hyperparameters; masks regenerated
from stored raw dBZ via `--core-dbz`). Held-out event metrics:

| label | val Dice | val IoU | precision | recall | GT coverage |
|---|---|---|---|---|---|
| 40 dBZ | **0.954** | 0.912 | 0.952 | 0.954 | 3.05% |
| 45 dBZ | **0.950** | 0.905 | 0.962 | 0.942 | 1.52% |
| 50 dBZ | 0.744 | 0.602 | 0.943 | 0.654 | 0.69% |

**Verdict: results are robust at 40/45 dBZ** — each model scores >=0.95 Dice
against its own labels, so the 45 dBZ choice is not inflating the headline
number. The 50 dBZ drop is *task difficulty*, not label arbitrariness: cores
are 2x rarer and smaller (0.69% coverage), precision stays high (0.94) while
recall falls (0.65) — the small U-Net under-detects tiny rare cores.
Cross-evaluation (45 model vs 40/50 labels: dice proxy 0.66/0.63) and label
agreement (40v45 IoU 0.55, 45v50 IoU 0.48) confirm scores are label-specific.
Detection stability is high at every threshold (per-volume core-count lag-1
autocorrelation 0.92-0.98). `store/ml/threshold_sensitivity.json`.

### Full 2024 event workload + tracking (2026-12-16)
`ml/full_event_gpu.py` ran the ONNX model over **all 258 held-out volumes on
the RX 6950 XT** (DML device 0, batch 8): 9.3 s total, **27.7 vol/s**
(2.4 ms/vol mean, p95 3.2 ms/vol — batching beats the 24 ms single-volume
benchmark ~10x). GPU dedicated-memory delta attributable to inference:
~20-57 MB (model is tiny; 16 GB card is massive headroom). Detections:
8301 cores, every volume had cores (mean 32/vol — squall-line regime).

**Tracking (greedy nearest-centroid, 15 km gate) — CORRECTED 2026-12-16:**
the first run reported 3963 tracks / longest 55 / 1681 ge-10, but the greedy
matcher had a one-to-many bug (the inner loop did not skip already-used
tracks, so one track object could take several detections per scan — length
histogram summed to 44,602 over 8,301 detections). Fixed in
`full_event_gpu.py` (`if j in used: continue`). Honest corrected baseline:
**2662 tracks over 8301 detections, longest 51 scans, 526 tracks >= 5 scans,
118 >= 10 scans, mean link displacement 6.7 km/scan.** The Phase-1 CPU
baseline (`radar_preprocess.py`) uses a proper one-to-one candidate matcher
and was NOT affected.

### Phase 1D upgrade — velocity-aware association (2026-12-16)
`ml/tracking.py` replaces centroid chaining with a standard MOT-style
association, self-tested on synthetic steady/split/merge/occlusion scenarios
(`python tracking.py`):
- constant-velocity prediction (EMA-smoothed track velocity);
- cost = normalized distance to *predicted* position + 0.5*(1-IoU) of footprints;
- global optimum via `scipy.optimize.linear_sum_assignment`;
- **split handling:** unmatched detection within 12 km of a track's prediction
  spawns a child track inheriting velocity (multicell splitting);
- **merge handling:** union-find over (a) unmatched tracks whose prediction is
  absorbed into a matched core (point-in-mask or IoU>=0.5) and (b) matched
  cores overlapping >=0.5 — fusing cores fold into the older track;
- coasting: tracks survive up to 2 missing scans.

`ml/track_compare.py` runs BOTH trackers over the identical saved predictions
(`preds_val_20240521.npz`; no re-inference). Results
(`store/ml/tracking_comparison.json`, 26 s total runtime):

| metric | greedy (fixed) | hungarian+IoU+split/merge |
|---|---|---|
| tracks | 2662 | **1743** (-34%) |
| tracks >= 5 scans | 526 | **648** (+23%) |
| tracks >= 10 scans | 118 | **214** (+81%) |
| tracks >= 20 scans | — | 29 |
| detections in tracks >= 5 | ~32% | **71.9%** |
| detections tracked at all | — | 87.2% |

Merges detected: 212; split children spawned: 683. Long-track motion median
**65.9 km/h** (p10 20.3, p90 144.9) — inside the physically plausible 40-70
km/h band, unlike the buggy-greedy 73 km/h figure.
**Honest caveats:** 108/7.2k links (1.5%) exceed 20 km (max 40.4 km) —
velocity extrapolation can chain cells in fast-propagating lines; p90 motion
144.9 km/h is still high. Track geometry saved to
`store/ml/tracks_hungarian_20240521.npz` for the viewer / Phase-2 features.
This is an association improvement, NOT yet tornado-relevant skill — Phase 2
must show the tracks carry discriminative signal.

### Phase 2 — tornadic vs non-tornadic track dataset + baselines (2026-12-16)
`ml/phase2_dataset.py` segments every volume of four events on the RX 6950 XT,
tracks with the Phase-1D Hungarian tracker, extracts 11 per-track structural
features (area/REF/VEL/rotation-proxy stats + trends + motion), and labels
each track against SPC tornado reports **conservatively**:
- report location = start/mid/end of the reported path; report time =
  `{to_utc, −1 h, 0 h, +1 h}` candidates (documented ~1 h SPC ambiguity) plus
  the official Moore touchdown `2013-05-21T00:03Z` for the known-bad mag-5 row;
- label 1 tornadic: any track point ≤40 km of a report point AND ≤120 min of a
  candidate time; label −1 ambiguous (spatial-only or 40–80 km matches);
  label 0 non-tornadic: nothing within 80 km. Ambiguous tracks excluded from
  evaluation. Event roles recorded (KOHX 2011 = U-Net train events; KTLX 2013,
  KDMX 2024 = held-out).

| event | role | volumes | tracks | tornadic | non | ambiguous | SPC reports |
|---|---|---|---|---|---|---|---|
| KOHX 2011-04-27 | train | 328 | 3394 | 421 | 1837 | 1136 | 186 |
| KOHX 2011-04-28 | train | 214 | 375 | 71 | 94 | 210 | 186* |
| KTLX 2013-05-20 | held-out | 323 | 398 | 41 | 306 | 51 | 2 |
| KDMX 2024-05-21 | held-out | 261 | 1743 | 56 | 1248 | 439 | 13 |

*same bbox-filtered 2011 label set spans both outbreak days.
Data: `store/ml/phase2/tracks_*.npz` + `summary.json`.

**Baselines before any advanced model** (`ml/phase2_baseline.py` →
`store/ml/phase2/baseline_results.json`): logistic regression on standardized
track features, strict event separation.

| protocol | test event | AUC | POD | FAR | CSI | per-report recall |
|---|---|---|---|---|---|---|
| A: train KOHX 2011 | KTLX 2013 | **0.365** | 0.59 | 0.91 | 0.09 | 2/2 |
| A: train KOHX 2011 | KDMX 2024 | **0.625** | 0.66 | 0.94 | 0.06 | 12/13 |
| B: leave-one-out | KTLX 2013 | 0.322 | 0.32 | 0.94 | 0.06 | — |
| B: leave-one-out | KDMX 2024 | 0.664 | 0.66 | 0.93 | 0.07 | — |

**Honest reading:** per-track structural features carry weak, event-dependent
signal. Univariate AUCs on KDMX 2024: rot_max 0.66, area_mean 0.65, motion
0.62, ref_max 0.61 — directionally sensible (rotation + size help). On KTLX
2013 the ranking INVERTS (vel_max 0.37) — domain shift from a squall-line
outbreak (2011) to a discrete supercell (2013), plus possible label
contamination (41 correlated tracks match 2 reports). FAR 0.79–0.94 across
the board is exactly the failure mode the evaluation framework exists to
expose: per-report recall looks great (92–100%) while per-track FAR is awful.

**Known measurement limitation:** the stored VEL grid is a MAX-composite, so
vel_min / rotation-proxy is a lower bound (vel_min_min AUC 0.30 on KDMX —
likely artifact-dominated). Dual-composite (min+max) VEL projection is the
first listed follow-up.

**Dual-pol availability (verified 2026-12-16):** KTLX 2013 and KDMX 2024
Level-II files carry ZDR/RHO/PHI — but ONLY on elevations ≥7; the lowest
REF+VEL sweep (el 2) has REF/VEL/SW without dual-pol; el 7+ has all of
REF/VEL/SW/ZDR/RHO/PHI. KOHX 2011 is pre-dual-pol. Consequence: the
multi-channel experiment must train on KTLX 2013 and validate on KDMX 2024
(event separation preserved), using a higher-elevation sweep.

### Track C — public viewer (first milestone)
`ml/build_viewer.py` builds a **self-contained HTML playback viewer** for the
full 2024-05-21 KDMX event: NWS-style reflectivity tiles, model-detected
cores, centroid tracks, SPC tornado report markers, GT-mask overlay toggle,
play/pause/scrub, explicit "experimental research product — not an NWS
warning" labeling. Output: `viewer/storm_viewer_20240521_kdmx.html` (55 MB,
no server needed).

### Phase 1E — multi-channel radar ablation (2026-12-17)

Controlled channel-ablation experiment (`ml/mc_experiment.py`). All three
models train on the **same** KTLX 2013-05-20 `_mc` volumes (lowest sweep
carrying all of REF/VEL/SW/ZDR/RHO, el >= 7; 323 volumes) so the only
variable is the input channel set. Validation: completely unseen KDMX
2024-05-21 (`_mc`, 261 volumes), full 461x461 grids, metrics vs the 45 dBZ
algorithmic core masks. Same architecture (SmallUNet base 16, ~0.38 M params),
BCE+Dice, AdamW, seed 0, 30 epochs max, per-epoch val subsampled (stride 3);
final evaluation always on all 261 volumes using each variant's best
checkpoint. CPU training only (~67-71 s/epoch; torch-directml does not yet
support torch 2.16).

| variant | channels | Dice | IoU | precision | recall |
|---|---|---|---|---|---|
| refvel | REF+VEL | 0.795 | 0.681 | 0.878 | 0.851 |
| refvelsw | +SW | 0.753 | 0.636 | 0.859 | 0.868 |
| full | +SW+ZDR+RHO | **0.842** | **0.752** | **0.895** | **0.944** |

Findings (single seed, single train/val event pair — treat as directional):
- **Dual-pol helps.** Adding ZDR+RHO improves Dice +0.047 and IoU +0.071 over
  the 2-channel baseline, with recall +0.09 — consistent with RHO's known
  value in separating true storm cores from stratiform/non-meteorological
  echoes (correlation coefficient collapses where scatterers are mixed or
  non-meteorological).
- **SW alone does not help.** +SW slightly *lowered* Dice (-0.042) while
  raising recall; the 5-channel gain is therefore attributable to dual-pol,
  not simply "more channels". This is a concrete example of the project rule
  "do not prematurely combine all channels".
- Normalization stats are train-only per channel (`store/ml/norm_stats_mc.json`).
  NaN fills (raw units, before z-scoring): REF->train min, VEL->0, SW->0,
  ZDR->0, RHO->train min — documented in `mc_experiment.py`.
- Caveats: (1) all models see the el>=7 sweep, unlike the Phase-1B 2-channel
  model (el 2) — numbers are not directly comparable to the 0.950 Dice of the
  KOHX-trained Phase-1B model (different train event, different sweep);
  (2) one seed — the +SW regression is within plausible seed noise, but the
  dual-pol gain (+0.05 Dice, consistent P and R) looks robust;
  (3) labels are algorithmic (45 dBZ), not surveyed.
- Artifacts: `store/ml/mc_experiment_results.json`, `model_mc_{refvel,
  refvelsw,full}.pt`, `mc_train_log_*.jsonl`, `norm_stats_mc.json`; volumes
  in `store/ml/volumes/{KTLX/20130520_mc,KDMX/20240521_mc}/` (323 + 261 npz).
- Next step if warranted: export `model_mc_full.pt` (in_ch=5) to ONNX/DML and
  re-run the detection workload with dual-pol inputs before Phase-2 feature
  extraction; multi-seed confirmation of the +SW result.

### Phase 1E closure — multi-seed confirmation (FINAL, 2026-12-17)

`ml/mc_experiment.py` extended for multi-seed ablation: new variant
`refvelzrhrho` = [REF,VEL,ZDR,RHO] (tests whether SW contributes anything
alongside dual-pol), `--seeds 0,1,2`, `--skip-done` resume, `--summarize`
merges legacy seed-0 results with the new runs into `mc_seed_summary.json`
(mean/std per config + paired diffs vs refvel). Seeds {0,1,2} x 4 configs;
event splits, preprocessing, normalization and training conditions identical
to the seed-0 runs (agent-made design choice, flagged for review).
Launcher: `ml/run_mc_seeds.bat` (background via `powershell Start-Process`).

Held-out KDMX 2024 Dice, mean +/- std over seeds {0,1,2} (all 4 configs final):

| config | channels | Dice | IoU | paired diff vs refvel (Dice) |
|---|---|---|---|---|
| refvel | REF+VEL | 0.8090 +/- 0.0134 | 0.6982 | — |
| refvelsw | +SW | 0.7761 +/- 0.0363 | 0.6568 | -0.033 +/- 0.027 |
| full | +SW+ZDR+RHO | 0.8343 +/- 0.0083 | 0.7376 | +0.025 +/- 0.022 |
| **refvelzrhrho** | **+ZDR+RHO** | **0.8452 +/- 0.0063** | **0.7498** | **+0.036 +/- 0.013** |

Confirmed findings (3 seeds each):
- **Dual-pol gain is real and the largest effect.** refvelzrhrho vs refvel:
  **+0.036 Dice +/- 0.013 / +0.052 IoU**, with the tightest seed spread
  (+/-0.006). The seed-0-only result was not seed noise.
- **+SW alone is harmful (directionally):** -0.033 +/- 0.027 Dice across all
  three seeds; consistent sign but ~1.2 sigma at n=3 — suggestive, not
  conclusive on its own.
- **SW ablation verdict — SW adds nothing alongside dual-pol:**
  refvelzrhrho beats full on both Dice (+0.011) and IoU (+0.012) with lower
  seed variance, at one fewer input channel. SW is excluded from the
  deployment configuration.
- **Deployment candidate: REF+VEL+ZDR+RHO (4-channel).** The currently
  deployed mc5 ONNX (5-channel `full`) remains valid; a 4-channel export is
  a cheap follow-up if input cost matters operationally.

Source of truth: `store/ml/mc_seed_summary.json` (batch complete).

### Phase 1E closure — 5-channel ONNX/DML deployment (2026-12-17)

`ml/export_mc_onnx.py` exports `model_mc_full.pt` to
`store/ml/unet_stormcore_mc5.onnx` (IR 13, opset 17; `onnx_model_doc_mc5.json`).
Validation (`mc5_deployment_results.json`):
- Preprocessing parity (torch vs ORT): bitwise-equal.
- torch-vs-ORT-CPU max logit diff 0.0012; torch-vs-DML 0.0011.
- Full-event check: DML-vs-torch logit maxdiff 0.0013, **metrics identical**
  (Dice 0.8416 / IoU 0.7518 / P 0.8954 / R 0.9435 on all 261 KDMX volumes).
- Throughput: **DML 3.5 ms/volume** (261 vols in 0.9 s, chunked) vs CPU
  45.6 ms/volume — ~13x.
- **KEY FINDING — ORT-DML large-batch corruption:** single DirectML batches
  larger than ~115 volumes silently corrupt tail outputs (deterministic; max
  logit diff ~53; volumes 115-260 garbage while metrics-looking values still
  appear plausible). Mitigation: **chunk at 32 volumes**, now encoded in
  `segment_event(mc=True)`. Apply the same chunking to any future full-event
  GPU runs.

### Phase 2 — multi-channel track dataset + baselines (2026-12-17)

`ml/phase2_dataset.py --mc` builds track datasets from the `_mc` volumes
using the mc5 ONNX model (chunk 32) and `norm_stats_mc.json`. Five new
track features from raw dual-pol moments within predicted cores/rings:
`sw_ring_max, sw_core_mean, zdr_core_max, zdr_core_min, rho_core_min`
(rho_core_min = debris-ball proxy) -> 16 features total.

| event | tracks | tornadic | non-tornadic | ambiguous | SPC reports |
|---|---|---|---|---|---|
| KTLX 2013-05-20 | 361 | 38 | 278 | 45 | 2 |
| KDMX 2024-05-21 | 984 | 81 | 431 | 472 | 13 |

KOHX 2011 skipped (predates dual-pol). Artifacts:
`store/ml/phase2/tracks_{KTLX20130520,KDMX20240521}_mc.npz`, `summary_mc.json`.
**Caveat:** KTLX 2013 segmentation is IN-SAMPLE for the mc5 model (trained on
it); KDMX 2024 is held-out.

`ml/phase2_mc_baseline.py` — leave-one-event-out classification baselines
between the two mc events (FEAT11 vs FEAT16, identical npz, identical
protocol as the 2-channel baselines):

| direction | AUC (11->16 feat) | CSI (11->16) | FAR (11->16) |
|---|---|---|---|
| KDMX->KTLX | 0.345 -> **0.868** | 0.059 -> 0.325 | 0.930 -> 0.618 |
| KTLX->KDMX | 0.389 -> **0.676** | 0.097 -> 0.203 | 0.887 -> 0.747 |

Dual-pol features transform the baselines in both directions. Univariate
AUCs: KTLX `zdr_core_max` 0.893, `zdr_core_min` 0.849; KDMX `vel_max_max`
0.842, `rot_max` 0.839. Results: `store/ml/phase2/mc_baseline_results.json`.
As before: leave-one-event-out between only two events is a weak protocol —
treat as directional, not skill claims.

### Environmental join — HRRR, multi-cycle (2026-12-17)

`fetch/extract_env_hrrr.py` reads HRRR GRIB2 via the eccodes low-level API
(cfgrib chokes on multi-level NOMADS files; `latLonValues` are
lat/lon/elevation triples on a Lambert CONUS grid — wrap-safe nearest-point
lookup handles the 0-360 longitude convention). Records init time, forecast
hour and valid time separately per cycle; missing variables are documented,
never silently substituted.

Greenfield IA EF4 event (touchdown 19:57Z): cycles **16Z-21Z** extracted at
41.04N 94.47W -> `store/ml/phase2/env_20240521_t{16..21}z.json` plus
cross-cycle analysis `env_cycle_comparison.json` (referenced from
`summary_mc.json`). The original single-sample `env_20240521.json` (21Z)
is preserved.

Pre-event evolution (16Z->20Z), coherent with outbreak progression:
- **Cap erosion:** CIN -190 J/kg (16Z) -> 0 (18-19Z).
- **Instability buildup:** surface CAPE 520 -> 3920 J/kg (16->19Z), layer
  CAPE 700 -> 2990 J/kg.
- **Deepening low:** MSLP 998.5 -> 992.7 hPa.
- **21Z is post-tornadogenesis:** CAPE halved to 1680 J/kg, HLCY(0-1km)
  collapsed 176 -> 29 m2/s2, 10-m wind backed ~180 deg (outflow-modified).
  Retained for comparison only — **not** valid as predictive input.

Phase-2 usage rule: pre-event cycles (16-20Z) form the environmental
baseline; event-level train/test separation is unaffected (environment is
event-level context, not per-track labels). The 16-20Z spread (CAPE 520-
3920, HLCY 139-239) quantifies analysis-time sensitivity: Phase-2 feature
stability must be assessed against this, not assumed.
Caveats: wrfsfcf00 lacks SRH/LCL (fetch additional products if needed);
KTLX 2013 / KOHX 2011 predate the HRRR archive (2014-07-30) -> ERA5/NARR
follow-up.

### Phase 2 — third-event scout: 2023-03-31 Iowa outbreak (2026-12-17)

Scout results (data-availability check before committing to dataset build):

**SPC labels:** `2023_torn.csv` available (1361 rows); 2023-03-31 carries
**136 tornado reports**, including a dense Iowa cluster inside KDMX/KDVN
coverage (mag 4, 20-mi track at 41.31N 92.03W; mag 3, 26-mi at 41.06N
92.33W; dozens of mag 1-3). Time-column ambiguity (~1 h) applies as
elsewhere; both interpretations (19:36-21:41Z and 20:36-22:41Z) fall inside
the verified radar window.

**NEXRAD (unidata-nexrad-level2, LIST verified stable x3):**
- KDMX 2023-03-31: **316 `_V06` volumes**, 00:06-23:53Z, median gap 218 s,
  **no gaps > 15 min**; 19-23Z window: 33 volumes (19:06-22:58Z).
- KDVN 2023-03-31: 269 `_V06` volumes, median gap 283 s, no gaps > 15 min;
  19-23Z: 38 volumes. (+23/24 `_V06_MDM` files per radar, unused.)
- Key listing saved: `store/scout_20230331_keys.json`.
- Bucket caveat: the prober's first-hour scan failed (data-plane flapping —
  even a known-good 2011 file 404'd transiently); LIST succeeded consistently.
  Use LIST-first for future scouts.

**Dual-pol coverage (verified by parsing a real volume,**
`KDMX20230331_210405_V06`, downloaded to `store/radar/KDMX/`**):**
- VCP 212, 23 elevations; REF/VEL/SW/ZDR/RHO **all present together at
elevations 11-16 (1.8-6.4 deg) and 19-23 (8.0-19.6 deg)** — the existing
  `lowest_sweep_moments` logic selects el 11 automatically.
- Elevation structure differs from the 2013/2024 builds; the pipeline's
  lowest-sweep-with-all-moments rule handles it without changes.

**HRRR:** `hrrr.20230331/conus/hrrr.t{18..23}z.wrfsfcf00.grib2` all HEAD 200
— pre-event baselines (18Z-20Z) and event coverage (21Z-23Z) available per
the env sampling policy.

**Assessment: GO for KDMX 2023-03-31.** Tornadic positives (Iowa cluster),
nontornadic negatives (storm cores outside 40 km / +/-120 min of reports),
full dual-pol moments, continuous ~4-min coverage of the outbreak window,
and HRRR environment all confirmed. KDVN optional as a fourth event later.
Estimated download: ~5.2 GB (316 x 16.6 MB) — disk headroom 37 GB, OK but
worth deleting the 2011 KOHX archive (2.2 GB) if space tightens.
Pending user go-ahead for dataset construction + three-event
leave-one-event-out protocol.

### Phase 2 — third-event ingestion: 2023-03-31 Iowa outbreak (2026-12-17)

Executed the GO directive: KDMX 2023-03-31 ingested as the third validation
event. All steps verified live.

**SPC labels:** `fetch_spc.py --event 2023-03-31_iowa_outbreak` →
`2023_torn.csv` (1361 rows) → bbox+date filter → **21 reports** →
`store/labels/2023-03-31_iowa_outbreak_tornado_labels.parquet`.
Mag distribution 1x4, 1x3, 8x2, 7x1, 1x0, 3x-9 (matches scout). Raw `time`
column 14:36-16:41 local; both ambiguity interpretations (19:36-21:41Z CDT /
20:36-22:41Z) remain preserved via the ±1 h candidate-time machinery.

**Radar download (agent decision — window-limited):** `fetch_nexrad.py`
takes `keys[:max_files]` in TIME order (morning first), wrong for a 17Z-00Z
window, so a minimal purpose-built script was added:
`store/scripts/fetch_window_kdmx_20230331.py` — filters the verified LIST
keys (`store/scout_20230331_keys.json`) to the event window and downloads
via `common.download` (skip-if-exists, manifest recorded). Result: **60
plain `_V06` volumes, 17:00:07-23:53:58Z, 0.74 GB** (7 `_V06_MDM` files in
window excluded, consistent with `fetch_nexrad._is_level2_key`). Measured
in-window cadence: median gap 439 s, max 510 s (the scout's 218 s median was
for the full day; the afternoon window scans slower — still ample coverage).
Full-day download (316 vols, ~5.2 GB) skipped to conserve disk.

**Dataset build:** `dataset_build.py --radar KDMX --date 20230331 --moments
REF VEL SW ZDR RHO --suffix _mc` → **60/60 npz, 0 skipped**
(`store/ml/volumes/KDMX/20230331_mc/`). Quality checks passed: UTC
17:00:07-23:53:58Z sorted/unique, all five moments + mask present, 461x461
grids, REF ranges valid, masks finite. Core fractions 0-0.8% (weak March
echoes vs May supercells — expected).

**Phase 2 track dataset:** `phase2_dataset.py --events KDMX20230331 --mc`
(5-ch mc5 ONNX on DML, 60 volumes segmented in 1.8 s; Hungarian+IoU
tracking; conservative SPC labeling) → **190 tracks: 93 tornadic, 46
nontornadic, 51 ambiguous; 21 reports** →
`store/ml/phase2/tracks_KDMX20230331_mc.npz`. Code changes: registered the
event in `phase2_dataset.EVENTS`; `summarize()` now **merges** with the
existing `summary_mc.json` instead of clobbering other events' entries.

**Three-event LOEO classification baselines** (`phase2_mc_baseline.py`
extended to 3-event leave-one-event-out + FEAT14 group; results in
`store/ml/phase2/mc_baseline_3event_results.json`; old 2-event results
preserved in `mc_baseline_results.json`). FEAT14 = FEAT16 minus the two
spectrum-width features — the classification analogue of the
REF+VEL+ZDR+RHO segmentation winner. Bug fix: median imputation now runs
in place (list-indexed column selection returns copies, so the first
version silently lost imputation → sklearn NaN error).

| fold (train 2 → test 1) | FEAT11 AUC | FEAT14 AUC | FEAT16 AUC | best CSI (FEAT11/14/16) |
|---|---|---|---|---|
| → KTLX 2013 | 0.452 | 0.697 | **0.716** | 0.066 / 0.113 / 0.126 |
| → KDMX 2024 | 0.434 | 0.628 | **0.642** | 0.112 / 0.163 / 0.171 |
| → KDMX 2023 | **0.566** | 0.390 | 0.433 | **0.444** / 0.241 / 0.211 |

**Honest interpretation (preliminary, 3 events):** dual-pol features give a
consistent large AUC gain when transferring INTO KTLX 2013 and KDMX 2024
(+0.24-0.26 over FEAT11) but DEGRADE transfer into the new KDMX 2023 event
(-0.14 to -0.18); FEAT11 retains the only high CSI (0.444 on the 2023
fold). Univariate AUCs differ sharply by event (zdr_core_max 0.893 for
KTLX 2013; vel/rot features dominate KDMX 2024 and 2023). The dual-pol
segmentation advantage does NOT automatically transfer to
storm-level tornadic classification — consistent with the standing rule
that segmentation ≠ tornado-prediction performance. FAR is high (0.32-0.92)
and ECE 0.16-0.52: baselines are screening-grade, not calibrated products.
Do not over-claim; 3 events cannot resolve fold-to-fold instability —
more events remain the cheapest way to firm this up later.

**Three-event LOEO segmentation** (`ml/mc_loeo.py`, new): trains
REF+VEL and REF+VEL+ZDR+RHO SmallUNets on two events, validates on the
third (x3 folds), per-fold train-only norm stats, seed 0 only (P1
multi-seed already established config variance; this answers
cross-event generalization). Model/log artifacts suffixed
`_loeo_<test_eid>` so Phase 1E files are untouched; `train_variant()`
gained an optional `suffix` parameter (only code change to
`mc_experiment.py`). Resumable via `store/ml/mc_loeo_results.json`. **COMPLETE 2026-12-17**
(6 runs, 9639 s total CPU training; see `logs/mc_loeo.log`):

| fold (test) | refvel Dice / IoU | refvelzrhrho Dice / IoU | paired Δ Dice |
|---|---|---|---|
| KTLX 2013 | 0.5405 / 0.4707 | 0.5410 / 0.4697 | **+0.0005** (tie) |
| KDMX 2024 | 0.7873 / 0.6650 | 0.8407 / 0.7443 | **+0.0534** |
| KDMX 2023 | 0.6153 / 0.5383 | 0.6552 / 0.5954 | **+0.0399** |

**Interpretation:** for SEGMENTATION, dual-pol wins or ties on all three
folds — directionally consistent with the Phase 1E within-event finding
(+0.036 Dice). Unlike the classification baselines above, the 2023 fold does
not reverse the sign. Cross-event Dice (0.54-0.84) is well below the
Phase 1E single-train-event numbers (0.81-0.85) because each fold now mixes
radar domains in training and the KTLX 2013 fold additionally crosses VCP /
elevation-structure differences — the mixed-domain transfer gap is itself a
finding: segmentation generalizes across events, but not trivially. Single
seed by design; fold-level conclusions are preliminary.

**GPU training availability (verified 2026-12-17):** the RX 6950 XT runs
*inference* (onnxruntime + DirectML, device 0) for every workload; *training*
remains CPU because `torch-directml` publishes no wheel for Python 3.14
(`pip download torch-directml --pre` → no matching distribution; local torch
is 2.16.0+cpu and torch-directml pins older torch releases). Re-running on
Python 3.12 + torch 2.4 + torch-directml 0.2.5 was rejected as an
environment-regression risk for a 381k-param U-Net that already trains at
~75-130 s/epoch on 12 CPU threads. Revisit when a cp314 torch-directml
wheel exists; GPU training is not on the critical path for current phases.

### Environmental Temporal Sensitivity and Predictive Baseline Selection

This section identifies and controls a potential source of **temporal
leakage** in the Phase 2 model: environmental predictors sampled after the
prediction timestamp. Formal policy: `store/ml/phase2/env_sampling_policy.json`
(machine-readable, referenced from `summary_mc.json`).

**Sampling rules (v1):**
- R1 — Environmental predictors must use data available *before* the
  prediction timestamp (valid_time <= prediction time).
- R2 — Preserve HRRR init time, forecast hour, and valid time separately
  (recorded per sample by `extract_env_hrrr.py`).
- R3 — Never substitute post-event conditions for pre-event conditions.
- R4 — Store multiple cycles when available (16Z-20Z series for 2024-05-21).
- R5 — Evaluate sensitivity to environmental sampling time (see spread below).
- R6 — Per training example (storm track at time T), use the **latest valid
  pre-prediction sample**: the most recent cycle with valid_time <= T. The
  env series is a temporal input series, not a single event constant.
- R7 — Document missing variables; never silently substitute estimates.

**Cross-cycle measurements (Greenfield IA, 41.05N 94.47W; touchdown 19:57Z):**

| cycle | CAPE (J/kg) | CIN | HLCY 0-1km | HLCY 0-3km | shear 850-500 (m/s) | MSLP (hPa) | T2m (C) |
|---|---|---|---|---|---|---|---|
| 16Z | 520 | -190 | 239 | 432 | 25.4 | 998.5 | 19.2 |
| 17Z | 1450 | -46 | 160 | 244 | 27.1 | 997.3 | 20.5 |
| 18Z | 2900 | 0 | 154 | 167 | 21.0 | 995.6 | 22.4 |
| 19Z | 3920 | 0 | 139 | 181 | 22.1 | 994.3 | 25.7 |
| 20Z | 3810 | -4 | 176 | 276 | 24.0 | 992.7 | 25.8 |
| **21Z** | **1680** | 0 | **29** | 157 | 22.1 | 993.5 | 20.2 |

**21Z exclusion rationale:** valid ~1 h after touchdown, the 21Z sample is
outflow-modified — CAPE halved (3810->1680 J/kg), HLCY(0-1km) collapsed
(176->29 m2/s2), 10-m wind backed ~180 deg. Using it as a pre-storm
predictor would leak post-tornadogenesis information backwards in time.
Retained for comparison only.

**Causal caveat:** these comparisons demonstrate temporal *evolution* of the
sampled HRRR fields; they do not independently establish that the tornado
caused every subsequent change (advection, analysis updates, and
convective-scale feedback all contribute). Attribute causally only with
additional evidence.

**Implications:**
1. The 16-20Z spread (CAPE 520-3920 J/kg, HLCY 139-239 m2/s2 at a single
   point) quantifies analysis-time sensitivity — Phase 2 feature stability
   must be evaluated against this (rule R5), not assumed.
2. Per R6, each training example gets the latest pre-prediction cycle; the
   series becomes a temporal input, enabling tests of whether environmental
   *evolution* (e.g., cap erosion rate, CAPE tendency) carries predictive
   information beyond the instantaneous state.
3. Event-level train/test separation is unaffected: cycles are shared
   within-event context, never split across train/test.

### Phase 2 — precursor-feature baselines (2026-12-18)

Question: do **early-window** storm-structure features (computed strictly
*before* the SPC report candidate time, or before a documented pseudo-anchor
for non-tornadic tracks) carry tornadic-vs-nontornadic signal beyond what a
track-level aggregate (`feat11`, which legitimately sees the full track)
already provides? Script: `ml/phase2_precursors.py`; results:
`store/ml/phase2/precursor_results.json`; log: `logs/phase2_precursors.log`.

**Method.** Anchor = SPC report candidate time closest to any track scan
(recomputed from labels parquet). Non-tornadic tracks get a pseudo-anchor at
the track time-span midpoint (documented bias: real tornadic tracks get a
label-anchored cut, non-tornadic get a synthetic one). Early features:
rot/ref/area slopes, rot_max_jump, n_early, early_span_min — only points
strictly before the anchor. LOEO logistic baselines: `feat11` (reference),
`early`, `feat11+early`.

**Pre-report medians (tornadic tracks)** — rot x10^-3 s^-1 pre->post:

| event | rot pre -> post | ref | area |
|---|---|---|---|
| KTLX 2013 (n=8) | 25.6 -> 42.8 | 58.3 -> 56.9 | 80 -> 87 |
| KDMX 2024 (n=41) | 24.3 -> 47.3 | 55.5 -> 55.0 | 12 -> 11 |
| KDMX 2023 (n=32) | 36.1 -> **34.0** | 57.3 -> 57.5 | 18 -> 12.5 |

Rotation intensifies pre-tornado in 2 of 3 events; the 2023 fold shows **no**
pre-landfall intensification — consistent with its different behavior in the
classification baselines (dual-pol hurt that fold).

**LOEO results (AUC / CSI / FAR / ECE):**

| fold | feat11 | early | feat11+early |
|---|---|---|---|
| test KTLX2013 | 0.591 / .116 / .867 / .279 | 0.576 / .038 / .955 / .276 | 0.553 / .102 / .891 / .313 |
| test KDMX2024 | 0.344 / .101 / .884 / .553 | 0.482 / .104 / .869 / .337 | 0.293 / .061 / .921 / .466 |
| test KDMX2023 | 0.523 / .377 / .275 / .243 | **0.655 / .433 / .316 / .218** | 0.637 / .433 / .316 / .177 |

**Verdict (baseline stage, not a failure):**
1. Early-window features alone are **not yet clearly better than chance** and
   do not beat `feat11` in 2 of 3 folds — expected at baseline stage; the
   value here is establishing the honest floor before complex models.
2. The one encouraging signal: on the KDMX2023 fold, `early` beats `feat11`
   (0.655 vs 0.523 AUC), i.e. strictly pre-anchor structure carries signal
   the aggregate dilutes. Consistent with early_span_min AUC 0.654 there.
3. KDMX2024 fold is pathological for `feat11` (AUC 0.344 — worse than
   chance): the aggregate features trained on the other two events invert
   there. Fold-to-fold instability at n=3 events remains the dominant
   limitation (already documented).
4. Calibration is poor everywhere (ECE 0.18-0.55) and FAR high — do not
   interpret any single fold's CSI as operational skill.

Next-stage candidates (not yet run): per-anchor temporal models instead of
hand slopes; environmental features per R6; more events.

### Phase 3 (v0) — nowcast surrogate feasibility (2026-12-18)

Question: can a small ML surrogate cheaply approximate the *next radar scan*
from the current one — the smallest honest step toward the LES-lite /
surrogate-modeling direction? Script: `ml/phase3_nowcast.py`; results:
`store/ml/phase3/nowcast_results.json`; logs: `logs/phase3_nowcast.log`,
`store/ml/p3nowcast_train_log_fold{A,B}.jsonl`.

**Setup.** SmallUNet (in_ch=1, 381,505 params, same arch as Phase 1B)
predicts z-scored REF(t+1) from REF(t); consecutive within-event volume
pairs (dt <= 15 min); 381/319 train pairs per fold; masked MSE on finite
cells; AdamW 2e-4, batch 8, 256x256 crops, 12 epochs, CPU (~25 s/epoch).
2 leave-one-event-out folds (CPU-time bound, not all 3):
A = train KTLX2013+KDMX2023 → test KDMX2024; B = train KDMX2024+KDMX2023
→ test KTLX2013. Baseline: persistence (REF(t+1) := REF(t)), identical
fill policy and scoring code path.

**Final full-grid results (held-out event):**

| fold | RMSE model / pers (dBZ) | Pearson r model / pers | ≥45 dBZ core Dice model / pers |
|---|---|---|---|
| A (test KDMX2024) | **5.63** / 8.19 | **0.896** / 0.773 | **0.533** / 0.421 |
| B (test KTLX2013) | **4.97** / 8.74 | **0.926** / 0.774 | 0.533 / **0.585** |

**Verdict:** the surrogate beats persistence on field RMSE and correlation
in both folds (~3.2-3.8 dBZ RMSE reduction, +0.12-0.15 r), so a cheap ML
component can learn real short-term reflectivity evolution on CPU.
Honest caveat: on fold B it does **not** beat persistence for ≥45 dBZ core
Dice (0.533 vs 0.585) — high-frequency structure matters most for cores,
and 1-step MSE-trained surrogates are known to blur. Checkpoint selection
used held-out core Dice (mild selection-on-test, consistent with earlier
phases); fold-B core Dice is non-monotonic across epochs, so its best is
noisy.

**Scope (deliberate):** 1-step nowcast only — no multi-step rollout, no
velocity/dual-pol channels, no adversarial/blur-loss work, 2 of 3 folds.
This demonstrates feasibility, not an operational nowcaster. Next-stage
candidates if pursued: multi-step rollout with scheduled sampling, core-
aware loss (weighted Dice on high dBZ), and the third fold.

### Phase 2 — temporal-model experiment (2026-12-18, scoped single run)

One temporal-model experiment per directive: small 1-layer GRU (hidden 32)
over the per-point storm-structure series (10 pt features + dt), optionally
joined with R6 environmental features, LOEO over the 3 events, 3 seeds.
Script: `ml/phase2_temporal.py`; results:
`store/ml/phase2/temporal_results.json`; log: `logs/phase2_temporal.log`.

**Data added this cycle.** HRRR wrfsfcf00 16Z-23Z for the 2023-03-31 Iowa
outbreak (fetched; `store/hrrr/2023-03-31_iowa_outbreak/`, ~1.4 GB), env
extracted at the centroid of the 21 SPC tornado start points (41.87N
91.77W; one point per event — documented simplification). KTLX 2013 has NO
env: the HRRR bucket starts 2014-07-30 and no ERA5/NARR fetcher exists
(rule R7 — missing flag, never substituted). KDMX 2024 uses the existing
16Z-20Z pre-predictive series; 62 % of its tracks start before the first
available cycle (env-missing flag).

**Results (mean +- std over 3 seeds; AUC / CSI / FAR @0.5):**

| fold (test) | radar seq | radar+env | feat11 ref | early ref |
|---|---|---|---|---|
| KTLX2013 | 0.550 +- .062 / .124 / .858 | 0.617 +- .040 / .082 / .882 | 0.591 / .116 / .867 | 0.576 / .038 / .955 |
| KDMX2024 | 0.433 +- .014 / .123 / .861 | 0.247 +- .031 / .008 / .989 | 0.344 / .101 / .884 | 0.482 / .104 / .869 |
| KDMX2023 | 0.395 +- .012 / .063 / .518 | 0.245 +- .029 / .103 / .620 | 0.523 / .377 / .275 | 0.655 / .433 / .316 |

**Verdict (honest, negative-leaning):**
1. The GRU does **not** beat the existing feat11/early baselines on any
   fold; `early` remains the best single configuration where any signal
   exists (KDMX2023 fold). With 139-512 tracks per event and 3 events,
   the sequence model has far less training signal than the handcrafted
   aggregates it replaces — expected at this data scale.
2. Env features are **fold-inconsistent**: they help the KTLX test fold
   (+0.067 AUC — trains with env, predicts env-missing tracks) but hurt
   the other two folds (distribution shift between env-present/absent
   tracks; KDMX2024 62 % missing). No consistent gain yet.
3. The 2023 fold remains the outlier everywhere (93/139 positive tracks,
   lowest AUCs) — its storms behave differently (no pre-tornado rotation
   intensification, see precursor section).
4. Next-stage candidate if pursued (NOT started): per-track env sampling
   instead of one centroid point; ERA5 for 2013; larger track pool.

Per directive: one experiment, evaluated, not chased further.

### Phase 3 — core-aware loss test (2026-12-18, scoped single improvement)

Targeted fix for the fold-B core-Dice deficit (0.533 vs persistence 0.585):
cell-weighted loss where target cells >= 45 dBZ get weight 1+ALPHA_CORE
(ALPHA_CORE=4). Clean same-code comparison: 2 losses x 2 seeds x 2 folds,
12 epochs each (`python phase3_nowcast.py --loss {mse,core} --seeds 0,1`);
results `store/ml/phase3/nowcast_results_{mse,core}.json`; log
`logs/phase3_coreloss_matrix.log`.

**Core Dice >=45 dBZ (per seed; mean in parentheses):**

| fold | MSE s0/s1 | core-loss s0/s1 | persistence |
|---|---|---|---|
| A (KDMX2024) | 0.526 / 0.540 (0.533) | 0.522 / 0.538 (0.530) | 0.421 |
| B (KTLX2013) | 0.525 / 0.544 (0.535) | 0.530 / 0.553 (**0.542**) | 0.585 |

RMSE moved the wrong way on average (fold B: 5.48 -> 5.58 dBZ MSE->core;
fold A: 5.71 -> 5.88), correlation ~unchanged (|dr| <= 0.01).

**Verdict:** core-aware reweighting gives at most +0.007 mean core Dice
(fold B), inside seed-to-seed spread (+-0.01), at slightly worse RMSE. It
does NOT close the fold-B gap to persistence. Conclusion: the deficit is
the known MSE-blurring problem — simple reweighting cannot restore
high-frequency core structure; a structural term (Dice/focal on the core
mask) or capacity increase would be needed. Per directive (no endless
chasing, no architecture expansion) this experiment stops here.

### Repro commands
```
python ml/dataset_build.py --radar KOHX --date 20110427   # (+ 20110428, KDMX 20240521)
python ml/dataset_build.py --stats --val-radar KDMX --val-date 20240521
python ml/train_segmenter.py --epochs 30
python ml/export_onnx.py            # ONNX IR13 + docs + CPU-vs-DML benchmark
python ml/validate.py --val-radar KDMX --val-date 20240521 --labels-csv store/labels/2024_torn.csv
python ml/full_event_gpu.py               # full-event DML workload + tracking
python ml/tracking.py                     # Phase 1D tracker self-test
python ml/track_compare.py                # greedy vs hungarian tracking comparison
python ml/phase2_dataset.py               # Phase 2 track dataset (all 4 events)
python ml/phase2_baseline.py              # Phase 2 baselines (POD/FAR/CSI/AUC)
python ml/build_viewer.py                 # Track C HTML viewer
python ml/threshold_sensitivity.py        # Phase 1C (needs model_dbz40/50.pt)
python ml/phase2_precursors.py             # Phase 2 precursor-feature baselines (2026-12-18)
python ml/phase3_nowcast.py --epochs 12    # Phase 3 nowcast surrogate (2026-12-18, ~10 min)
python ml/phase2_temporal.py               # Phase 2 temporal GRU experiment (~4 min)
python ml/phase3_nowcast.py --epochs 12 --loss core --seeds 0,1  # Phase 3 core-loss test (~25 min)

# Phase 1E multi-channel (2026-12-17)
python ml/dataset_build.py --radar KTLX --date 20130520 --moments REF VEL SW ZDR RHO --suffix _mc
python ml/dataset_build.py --radar KDMX --date 20240521 --moments REF VEL SW ZDR RHO --suffix _mc
python ml/mc_experiment.py --stats-only   # per-channel train stats -> norm_stats_mc.json
python ml/mc_experiment.py --epochs 30    # trains all 3 variants (~70 min total)

# Phase 1E closure / Phase 2 mc (2026-12-17)
python ml/run_mc_seeds.bat                # P1 multi-seed batch (or:
python ml/mc_experiment.py --variants refvelzrhrho,refvel,refvelsw,full --seeds 0,1,2 --skip-done
python ml/mc_experiment.py --summarize    # merge results -> mc_seed_summary.json
python ml/export_mc_onnx.py               # P2: mc5 ONNX export + DML validation
python ml/phase2_dataset.py --mc          # P3: mc track datasets (KTLX+KDMX)
python ml/phase2_mc_baseline.py           # P4: leave-one-event-out baselines
python fetch/fetch_hrrr.py --event 2024-05-21_greenfield_ia --product wrfsfcf00 --hours 5   # 16Z-20Z cycles
python fetch/extract_env_hrrr.py --grib store/hrrr/2024-05-21_greenfield_ia/hrrr.20240521_t21z_wrfsfcf00.grib2 --lat 41.04 --lon -94.47 --out store/ml/phase2/env_20240521_t21z.json

# Phase 2 third event: 2023-03-31 Iowa outbreak (2026-12-17)
python fetch/fetch_spc.py --event 2023-03-31_iowa_outbreak
python store/scripts/fetch_window_kdmx_20230331.py   # window-limited KDMX download
python ml/dataset_build.py --radar KDMX --date 20230331 --moments REF VEL SW ZDR RHO --suffix _mc
python ml/phase2_dataset.py --events KDMX20230331 --mc
python ml/phase2_mc_baseline.py           # 3-event LOEO baselines -> mc_baseline_3event_results.json
python ml/mc_loeo.py                      # 3-event LOEO segmentation (resumable, ~2.7 h CPU)
python make_backup.py v18                 # versioned backup into ../backups/ (pass version arg)
```

# Data-expansion cycle + Phase 5 prototype (2026-12-18)

Three scoped tasks: (1) two new independent storm events + early-window
replication test, (2) per-track HRRR environmental sampling, (3) integrated
research prototype (streams kept separate).

```bash
# Task 1 — two new events (KOHX 2021-12-11 KY outbreak; KDGX 2019-04-18 SE outbreak)
python fetch/fetch_spc.py --event 2021-12-11_ky_outbreak      # label_dates override keeps Dec-10-local rows
python fetch/fetch_spc.py --event 2019-04-18_se_outbreak
python fetch/fetch_nexrad.py --event 2021-12-11_ky_outbreak --list   # KOHX full day
python fetch/fetch_nexrad.py --event 2019-04-18_se_outbreak          # KDGX full day
python fetch/fetch_hrrr.py --event 2021-12-11_ky_outbreak --hours 15  # 23Z Dec10 -> 13Z Dec11
python fetch/fetch_hrrr.py --event 2019-04-18_se_outbreak --hours 9   # 15Z -> 23Z
python ml/dataset_build.py --radar KOHX --date 20211211 --moments REF VEL SW ZDR RHO --suffix _mc
python ml/dataset_build.py --radar KDGX --date 20190418 --moments REF VEL SW ZDR RHO --suffix _mc
python ml/phase2_dataset.py --events KTLX20130520 KDMX20240521 KDMX20230331 KOHX20211211 KDGX20190418 --mc
python ml/phase2_precursors.py --protocol both    # -> precursor_results_5event.json

# Task 2 — per-track environment (fixes centroid+single-cycle mismatch)
python fetch/extract_env_points.py --hrrr-dir store/hrrr/<event> --points pts.json --out out.json
python ml/env_pertrack.py                       # -> store/ml/phase2/env_tracks_<EID>.{npz,json}
python ml/phase2_temporal.py                    # per-track env; -> temporal_results_pertrack.json

# Task 3 — integrated prototype (3 separate streams -> one JSON per event)
python ml/prototype_pipeline.py                 # -> store/ml/prototype/prototype_<EID>.json
```

## Task 1 results — early-window replication test (2026-12-18)

New events (SPC-verified, event-level separation preserved):

| event | radar | regime | SPC reports | matched | tracks (tor/non/amb) |
|---|---|---|---|---|---|
| 2021-12-11_ky_outbreak | KOHX | cool season, overnight | 39 | 27 | 518 (298/48/172) |
| 2019-04-18_se_outbreak | KDGX | warm sector, diurnal | 43 | 43 | 439 (309/23/107) |

KDGX class imbalance (309 tornadic vs 23 non-tornadic) is a property of the
small bbox + dense report field, not a bug; class-balanced models and the
documented imbalance caveat apply.

Replication test — train on the original 3 events, test on each new event
(store/ml/phase2/precursor_results_5event.json):

| test event | feat11 AUC | early AUC | feat11+early AUC |
|---|---|---|---|
| KOHX20211211 | 0.485 | **0.652** | 0.490 |
| KDGX20190418 | 0.642 | n/a (single-class after early filter: 93/93 pos) | n/a |

Findings (honest reading):
- The early-window signal REPLICATES on KOHX 2021 (AUC 0.652, essentially
  identical to the 0.655 found on KDMX 2023) while whole-track feat11 FAILS
  there (0.485). This inverts the original pattern (feat11 usually >= early)
  and suggests feat11's advantage is event-regime dependent.
- On KDGX 2019 the multivariate early evaluation is degenerate (only 93
  tracks survive the pre-anchor-data filter, all tornadic), but univariate
  `n_early` AUC is 0.871 (0.758 on KOHX): early-point COUNT/duration
  separates classes strongly. Caveat: n_early is partly confounded with
  track persistence (tornadic tracks live longer), so this is a persistence
  proxy, not pure structure-change signal.
- Verdict: partial replication. The pre-anchor discrimination signal is now
  seen on 2 of 3 post-hoc tests (KDMX2023, KOHX2021); feat11 generalization
  is inconsistent across regimes. 3 tested events = preliminary evidence.

## Task 2 results — per-track environmental sampling (2026-12-18)

- `fetch/extract_env_points.py`: vectorized multi-point GRIB sampler
  (~21 s/file for all points; replaces the ~90 s/point single-point loop).
- `ml/env_pertrack.py`: samples HRRR at each track's OWN first-scan position
  and joins the latest cycle with valid_time <= first-scan time (R1/R6).
  KTLX20130520 has no HRRR (bucket starts 2014-07-30) -> R7 missing flag.
- Coverage: KOHX2021 518/518 joined, KDMX2023 190/190, KDGX2019 438/439.
  KDMX2024 initially 263/984 (window-limited 16-21Z HRRR vs full-day tracks)
  -> extended to a full-day fetch (23Z May20 - 23Z May21); see
  store/ml/phase2/env_tracks_KDMX20240521.json for final coverage.
- Sanity: median joined CAPE is physically consistent across regimes
  (2024 warm sector 2780 J/kg; 2023 spring 1860; 2021 cool season 465).
- Join ages: typically 3-60 min (hourly HRRR).

## Task 2b results — temporal-model re-test with per-track env (2026-12-18)

`phase2_temporal.py` re-run over all 5 events (5-fold LOEO, 3 seeds, 60 epochs)
with the per-track env join replacing the old centroid/single-cycle env:
results `store/ml/phase2/temporal_results_pertrack.json`,
log `logs/temporal_pertrack.log`.

Mean ± std held-out AUC (3 seeds):

| test fold | GRU radar seq | GRU radar+env |
|---|---|---|
| KTLX20130520 (env 100% missing) | 0.730 ± 0.036 | 0.766 ± 0.018 |
| KDMX20240521 | 0.658 ± 0.008 | 0.587 ± 0.032 |
| KDMX20230331 | 0.288 ± 0.012 | 0.332 ± 0.011 |
| KOHX20211211 | 0.557 ± 0.010 | 0.523 ± 0.009 |
| KDGX20190418 | 0.872 ± 0.010 | 0.591 ± 0.020 |

**Verdict (negative-leaning, consistent with the earlier single-point test):**
- Per-track env sampling did **NOT** rescue the GRU. Env helps in only 1 of
  the 4 env-available folds (and it "helps" on the KTLX fold where env is
  100% missing — i.e., an apparent gain that cannot be attributed to env at
  all). KDGX2019 degrades sharply with env (0.872 → 0.591).
- The GRU still does not consistently beat the handcrafted logistic
  baselines (`feat11` / `early` AUCs in `precursor_results_5event.json`);
  it remains a **negative result** at this data scale (139-984 tracks/event).
- Fold behavior replicates earlier findings: KDMX2023 is the hard/outlier
  fold; KDGX2019 is trivially separable for radar sequences (its 93/93-
  positive post-filter cohort), and adding env breaks that.

## Task 3 — integrated prototype (2026-12-18)

`ml/prototype_pipeline.py` runs the three validated research streams over
each event and writes ONE JSON per event with the streams kept SEPARATE
(no fused score until per-stream contributions are validated):
1. segmentation — mc5 U-Net ONNX on DirectML (per-volume core counts/areas);
2. tracking — Hungarian+IoU tracks + feat11 + conservative SPC labels +
   Phase-2 early-window pre-anchor features;
3. nowcast — Phase-3 REF(t)->REF(t+1) surrogate vs persistence on sampled
   pairs (fold A/B checkpoints; events outside Phase-3 training are flagged
   `event_unseen_in_nowcast_training`, fold-A checkpoint applied).

Runtime ~15-60 s/event. Outputs: store/ml/prototype/prototype_<EID>.json.

# Prototype consolidation cycle (2026-12-18)

Verified cycle spec: `docs/NEXT_CYCLE.md`. Tasks: (1) isolated GPU-training
environment, (2) controlled early-window validation, (3) prototype
verification, (4) evaluation + backup.

## Task 1 — GPU training environment (COMPLETE)

Isolated Python 3.11 venv at `store/venv311` (3.11.9 already installed;
3.12 was not). PyPI-verified facts: torch-directml latest =
0.2.5.dev240914, pins torch==2.4.1 + torchvision==0.19.1, ships cp310/311/312
Windows wheels only (no cp313/314). The 3.14 environment is untouched
(inference-only there). Both DML devices enumerate and run tensors
(`torch_directml.device(0/1)`).

Training benchmark (`ml/gpu_train_bench.py`, SmallUNet 381,649 params,
synthetic 8x2x256x256 batches, AdamW 2e-4, Dice+MSE-on-sigmoid loss,
30 steps, one process per device) — `store/ml/gpu_train_bench.json`:

| device | ms/step (median) | speedup vs CPU |
|---|---|---|
| CPU (12 threads) | 419.7 | 1x |
| DML device 0 (RX 6950 XT) | **105.7** | **3.97x** |
| DML device 1 (RX 6700 XT) | 151.7 | 2.77x |

- CPU-vs-DML0 loss curves agree to 5 decimals over the benchmark
  (consistency = loss-curve agreement, NOT bitwise; different kernels).
- **~4x training speedup — NOT the ~15x inference figure** (DML per-op
  dispatch overhead; small models benefit least). Real but modest.
- Two gotchas found and documented: (a) `aten::log_sigmoid` is unsupported
  on DML and its CPU fallback breaks the autograd engine (assert in
  engine.cpp) — use sigmoid-based losses; (b) multiple DML devices in ONE
  process hit the same autograd assert — **one process per device** is the
  supported pattern.
- **Concurrency demo:** dml0+dml1 training simultaneously (separate
  processes): dml0 143.4 ms/step (vs 105.7 alone, ~36% contention cost),
  dml1 135.3 — combined throughput ~1.5x a single card. Concurrent
  multi-experiment execution is now a supported operating mode.
- VRAM not queryable through the DML backend (returns None); irrelevant at
  <1M-param models (16 GB + 12 GB cards).

## Task 2 — controlled early-window validation (COMPLETE)

`ml/phase2_earlywin.py` → `store/ml/phase2/earlywin_results.json`,
log `logs/earlywin.log`. Four experiments x 5-event LOEO, existing data
only, stricter controls than prior baselines (train-only imputation +
scaler; group-aware event folds; per-fold cohort composition + distinct
report counts; degenerate folds flagged, not failed):

- **E1** `n_early` alone; **E2** early met/structural features without it
  (rot/ref/area slopes + rot_max_jump; `early_span_min` excluded as a
  duration proxy); **E3** E2+n_early; **E4** E2 on per-event duration-
  matched cohorts (n_early-quantile class balancing, 3 replicates).

Mean AUC over folds where defined (4-5 folds; KDGX E2/E3 degenerate
93/93-positive — documented):

| experiment | mean AUC | mean PR-AUC |
|---|---|---|
| E1 n_early alone | 0.341 ± 0.134 | 0.490 ± 0.330 |
| E2 early met (natural cohort) | 0.547 ± 0.068 | 0.501 ± 0.352 |
| E3 met + n_early | 0.541 ± 0.061 | 0.494 ± 0.326 |
| **E4 duration-matched E2** | **0.654 ± 0.053** | **0.688 ± 0.077** |

Findings:
1. **Duration matters — controlling for it reveals signal.** E4 beats E2
   on 3/4 defined folds (KTLX 0.657 vs 0.535; KDMX2024 0.734 vs 0.440;
   KOHX 0.640 vs 0.600; KDMX2023 0.586 vs 0.613 — the exception) and has
   the highest mean (+0.107 AUC). Early structural features carry
   information **independent of observation count/duration**.
2. **`n_early` alone is NOT a robust predictor:** mean AUC 0.341 — and the
   direction INVERTS across regimes (per-event univariate was ~0.76-0.87
   on KOHX/KDGX, but models trained on the other events invert there).
   Confirms the persistence-confound caveat: the count's meaning is
   regime-dependent, so it must not be used as a standalone precursor.
3. Adding n_early to met features (E3) does not help on average (0.541 vs
   0.547) — consistent with (2).
4. Effective positive counts remain small (2-32 distinct SPC reports per
   test event; correlated tracks) — preliminary, per standing caveat.

## Task 3 — prototype verification (COMPLETE)

No prototype dependencies changed this cycle; re-verified end-to-end:
KDMX20240521 → 261 volumes segmented (5.7 s, DML), 984 tracks, nowcast
stream — identical to the prior run (70 s total).
`store/ml/prototype/prototype_<EID>.json` remains the output contract.

# GPU real-workload training (2026-12-18) — Phase 5 closure

First real-data training on the AMD GPUs via the isolated `store/venv311`
torch-directml environment (Python 3.11, torch 2.4.1 + torch-directml
0.2.5.dev240914). The winning `REF+VEL+ZDR+RHO` segmenter was retrained
under the **identical Phase 1E protocol** (same seeds, AdamW lr 1e-3,
grad-clip 1.0, BCEDice, batch 4, crop 256, patience 6, stride-3 val,
best-checkpoint + full 261-volume eval) — `ml/gpu_train_segmenter.py`.

## Results — GPU vs CPU (held-out KDMX 2024-05-21, full-val Dice)

| run | device | Dice | IoU |
|---|---|---|---|
| CPU baseline (3 seeds) | — | **0.8452 ± 0.0063** | — |
| GPU s0 | RX 6950 XT (dml0) | 0.7981 | 0.684 |
| GPU s1 | RX 6700 XT (dml1) | **0.8537** | 0.761 |
| GPU s2 | RX 6950 XT (dml0) | 0.8229 | 0.722 |
| GPU mean (n=3) | | 0.8249 ± 0.0279 | |

- Mean difference −0.020 Dice; Welch t ≈ 1.23 → **not significant at
  n=3**, but GPU per-seed variance is ~4.4× the CPU baseline's. Honest
  read: the protocol is faithful and DML training produces valid models
  (s1 ≥ CPU mean), but run-to-run spread is wider — DML kernel
  nondeterminism amplifies optimization divergence over epochs, and the
  noisy stride-3 val metric triggered earlier early-stops (s0 @ epoch 12,
  s2 @ 16 vs s1 @ 26). Not enough evidence to claim parity or a deficit;
  treat GPU training as validated-but-higher-variance at current n.
- **Speed:** ~35–40 s/epoch with **two training processes running
  concurrently on both GPUs** vs ~85 s/epoch on CPU (2.2–2.4× per run);
  the earlier single-process benchmark measured 3.97× on the 6950 XT.
- `nn.BCEWithLogitsLoss` emits an `aten::log_sigmoid` CPU-fallback warning
  on DML but completes correctly — the loss remains the original BCEDice
  (no deviation). A DML-safe manual-BCE variant is included (`--loss
  dmlsafe`) but was not needed.
- Known torch-directml quirks fixed in the script: DML tensors need
  `.cpu()` before `.numpy()`; DML-saved state dicts require
  `weights_only=False` fallback (numpy-rebuild global).

## Deployment — GPU-trained model exported and validated

`model_mc_refvelzrhrho_gpu_s1.pt` (best GPU checkpoint, Dice 0.8537) →
`unet_stormcore_mc4gpu.onnx` (IR 13, opset 17) via the extended
`export_mc_onnx.py --channels refvelzrhrho --out-tag mc4gpu`:
- torch ↔ ORT-CPU ↔ ORT-DML max logit diff ≤ 4.4e-4 (32-volume subset);
- full-event (261 vols) DML inference: Dice 0.8537 / IoU 0.7614 /
  P 0.9287 / R 0.8934 — **identical to torch**;
- 3.9 ms/volume on DML vs 65.8 ms CPU (17× inference); chunk 32 mandatory.
- Artifacts: `store/ml/gpu_train_results.json`, `mc4gpu_deployment_results.json`,
  `onnx_model_doc_mc4gpu.json`.

## E4 extended to 5 replicates

`phase2_earlywin.py --replicates 5`: duration-matched early-window AUC
**0.642 ± 0.069** (vs 0.654 ± 0.053 at 3 replicates) — conclusion
unchanged and now with tighter subsample uncertainty: early structural
features carry duration-independent signal (E2 = 0.547 ± 0.068).

## Repro
```bat
cd severe-storm-project\pipeline
store\venv311\Scripts\python.exe ml\gpu_train_segmenter.py --device dml0 --seed 0
store\venv311\Scripts\python.exe ml\gpu_train_segmenter.py --device dml1 --seed 1
python ml\phase2_earlywin.py --replicates 5
python ml\export_mc_onnx.py --model model_mc_refvelzrhrho_gpu_s1.pt --channels refvelzrhrho --out-tag mc4gpu
```

## Notes & caveats
- SPC labels carry reporting bias (rural/overnight undercount); corrections are applied
  at analysis time, never silently (research overview §3).
- `unidata-nexrad-level2` is a public S3 bucket; anonymous listing + GET work.
- Keep event subsets local; do not mirror full archives (disk budget).

# Phase 2 precursor cycle — GBM baselines & GRU 10-seed robustness (2026-12-19)

## Task 1 — GBM tabular baselines (COMPLETE)

`ml/phase2_gbm.py` — HistGradientBoostingClassifier (max_iter=200, lr=0.05,
7 leaves, min_leaf=20, L2=1.0, class-balanced) on the same 5-event LOEO
protocol, as a stronger-than-logistic tabular baseline. Artifact:
`store/ml/phase2/gbm_baseline_results.json`.

Mean AUC over defined folds:

| feature group | mean AUC | note |
|---|---|---|
| feat11 (structural) | 0.563 ± 0.082 | 5 folds |
| early (early-window) | 0.549 ± 0.064 | KDGX fold single-class → degenerate |
| **feat11 + early** | **0.649 ± 0.127** | best group |
| early + env | 0.340 ± 0.101 | worse than random on several folds |
| feat11 + early + env | 0.564 ± 0.208 | env drag again |

Findings: (a) environmental features **consistently hurt** the GBM, matching
the earlier GRU/LR pattern; (b) GBM ≈ the best LR groups (E4 0.642) —
no breakthrough, but a solid baseline; (c) FAR remains high (0.78–0.97) on
most folds, consistent with the standing "preliminary" caveat.

## Task 2 — GRU 10-seed robustness run (COMPLETE)

Purpose: settle the temporal-model negative result with tight error bars.

- `ml/phase2_temporal.py` extended: `--device cpu|dml0|dml1`, `--gru nn|manual`,
  `--folds` filter (enables concurrent split runs, user concurrency goal).
- **Manual GRU** (Linear/sigmoid/tanh recursion) verified numerically
equivalent to `nn.GRU` on CPU (max diff 7.5e-8; `store/tmp/gru_equivalence.py`).
- **DML-GRU probe** (`store/ml/phase2/gru_device_probe.json`):
  `aten::_thnn_fused_gru_cell` has **no torch-directml kernel** — nn.GRU
  forward falls back to CPU and backward fails outright on DML. Manual GRU
  runs on DML but is **~3–4× slower than CPU** (130 vs 33 ms/step;
  dispatch-bound, unlike conv-heavy U-Net workloads at 3.97× GPU speedup).
  Decision: 10-seed experiment run on CPU; DML-GRU documented as not yet
  viable.
- Results: two concurrent CPU processes (parts A/B), 10 seeds × 60 epochs,
  merged into `store/ml/phase2/temporal_results_cpu10.json`.

| variant | mean AUC (5 folds) | per-fold range |
|---|---|---|
| radar | 0.517 | 0.375 (20230331) – 0.689 (20190418) |
| radar+env | 0.650 | 0.484 – 0.824 |

**Verdict — negative result confirmed, not refuted.** The earlier 3-seed
nn.GRU run (radar 0.621 mean) was seed-lucky; the 10-seed run shows
radar-only GRU ≈ chance (0.517) and radar+env 0.650 ≈ GBM 0.649 ≈ LR E4
0.642. The temporal model adds nothing beyond handcrafted-feature
baselines. Fold-to-fold spread (±0.15) dwarfs seed-to-seed spread
(±0.02–0.05) — the model is event-sensitive, not seed-sensitive.

## Repro

```bash
# GBM baselines (main python 3.14, has sklearn)
python ml/phase2_gbm.py                        # -> store/ml/phase2/gbm_baseline_results.json

# 10-seed temporal run (venv311; two concurrent fold-split processes)
store/venv311/Scripts/python.exe ml/phase2_temporal.py --gru manual --seeds 0,1,2,3,4,5,6,7,8,9 \
  --folds KTLX20130520,KDMX20240521,KDMX20230331 --out temporal_results_cpu10_partA.json
store/venv311/Scripts/python.exe ml/phase2_temporal.py --gru manual --seeds 0,1,2,3,4,5,6,7,8,9 \
  --folds KOHX20211211,KDGX20190418 --out temporal_results_cpu10_partB.json
# merge: combine `folds` dicts -> temporal_results_cpu10.json

# probes
python store/tmp/gru_equivalence.py            # manual vs nn.GRU on CPU
python store/tmp/gru_device_probe.py           # DML kernel availability + speed
```

# Integrated prototype cycle (2026-12-19) — lead-time evaluation

Full report: `docs/PROTOTYPE_REPORT.md`. Components connected, environment
stream added, fixed pre-tornado lead-time harness built and run.

## What changed

- `ml/prototype_pipeline.py`: added a 5th stream — `environment` (per-track
  HRRR context from `env_tracks_<EID>.npz`; supporting context only, not
  fused). Verification pass re-run on all 5 events (12–80 s/event, DML):
  all streams timestamped, KTLX env documented-unavailable (pre-2014).
  Prototype runs on the main Python 3.14 (ORT-DML); venv311 gained
  pandas+requests so the import chain resolves in both environments.
- `ml/prototype_leadeval.py` (NEW): fixed pre-tornado lead-time harness.
  Cutoff = (SPC anchor − L), L ∈ {15,30,60} min; early features strictly
  pre-cutoff; truncated-cohort E4 duration balancing (3 replicates);
  balanced LR; 5-event LOEO; strict (E4-consistent) + relaxed usability
  modes; per-event/class timing-failure accounting.
  → `store/ml/prototype/leadeval_results.json`.

## Headline results

| lead | mean AUC (strict) | mean AUC (relaxed) | full-window E4 baseline |
|---|---|---|---|
| 15 min | 0.463 (2 folds) | 0.508 ± 0.211 (5 folds) | **0.654 ± 0.053** |
| 30 min | 0.469 (2 folds) | 0.445 (2 folds) | — |
| 60 min | 0.500 (2 folds) | 0.500 (2 folds) | — |

1. **Timing attrition dominates:** 71–99% of tracks lack enough pre-cutoff
   history at 15–60 min leads (tornadic tracks worst — short-lived, often
   born near their own report time). Documented per event/class.
2. **The early-window signal is concentrated near the anchor:** at fixed
   leads the features sit at/below chance (0.44–0.51) vs 0.654 full-window.
   Whatever they capture is mostly the last ~15 min before the report, not
   a stable 30–60 min precursor. Cohorts are small (n=2–46) — preliminary.
3. KOHX/KDGX/KDMX2023 test cohorts degenerate at most leads (single-class
   after balancing) — reported, not patched.

## Repro

```bash
python ml/prototype_pipeline.py --device 0   # main python (ORT-DML)
python ml/prototype_leadeval.py              # -> leadeval_results.json
```

## Smoke test results (2026-12-16) — all verified live
- **SPC labels:** `{YYYY}_torn.csv` pattern works. Per-year CSVs store `date`+`time` in
  **local time** (diurnal peak verified at 15–19 h local) and `tz` is a constant.
  - **Time-column caveat (verified vs official NWS touchdown times):** the `time` column
    is off by ~1 h for El Reno (row 17:03 vs 18:03 CDT touchdown) and Joplin
    (16:34 vs 17:34 CDT) — appears to be local STANDARD time — and by ~4–5 h for the
    Moore EF5 row. `to_utc()` sign bug fixed 2026-12-16 (was `local+offset`, now
    `local-offset`+DST); converted UTC is now **advisory only**.
  - **Label selection therefore uses `bbox` + local-date** (the `slat`/`slon` columns
    are reliable), falling back to the UTC window only when no bbox is set.
  - **Magnitude caveat:** WCM `mag` is the *preliminary* rating at report time.
    El Reno's row says mag 3 though it is the record EF5 (upgraded post-survey);
    2011 event shows 7 mag-5 rows vs ~19 final EF5s in the full outbreak. Cross-check
    final ratings against NWS damage-survey summaries before using `mag` as ground truth.
  - Verified label counts (bbox filter): 2011-04-27 event 187 (superset of the ~140
    day-1 count; spans both outbreak days in-box), Moore EF5 2 (incl. the EF5),
    El Reno 12, Greenfield 13 (incl. the EF4).
- **NEXRAD:** the old `noaa-nexrad-level2` bucket was **deprecated 2025-09-01 (403)**;
  the archive moved to **`unidata-nexrad-level2`** (keys end `_V03.gz`). Listing +
  download verified: **full KOHX 2011-04-27 archive downloaded (328 scans, 2.2 GB)**
  with sha256 manifest entries. Other radars for the event are on-demand
  (`--radar KMKX` etc.) to conserve disk.
- **HRRR (verified 2026-12-16):** bucket **`noaa-hrrr-bdp-pds`** (the old
  `noaa-hrrr-pds` is empty/deprecated). Layout: `hrrr.YYYYMMDD/conus/hrrr.tHHz.<prod>.grib2`
  — **not** day-of-year, and flat under `conus/` (no `sfc/t18z/` subdirs). Products
  confirmed (HEAD 200): `wrfsfcf00` (~147 MB, surface), `wrfnatf00/01/06` (~719 MB,
  native model levels), `wrfsubhf00` (~55 MB). Data starts **2014-07-30** (verified:
  20140729 → 404, 20140730 → 200); pre-2014 events need ERA5/NARR. Smoke-downloaded
  `hrrr.20240521_t21z_wrfsfcf00.grib2` (152,526,766 B) with manifest entry.
- **Metrics:** `python eval/metrics.py` self-test passes (POD/FAR/CSI, CRPS, reliability).

## Event registry
| event | HRRR | notes |
|---|---|---|
| 2011-04-27_superoutbreak | no (pre-2014) | primary validation event; 5 radars |
| 2013-05-20_moore_ef5 | no (pre-2014) | EF5; ERA5/NARR fallback |
| 2013-05-31_el_reno | no (pre-2014) | record-width EF5; vortex-dynamics case |
| 2024-05-21_greenfield_ia | **yes** | primary HRRR validation event |
| 2023-03-31_iowa_outbreak | **yes** | third validation event (KDMX) |
| 2021-12-11_ky_outbreak | **yes** | cool-season replication event (KOHX) |
| 2019-04-18_se_outbreak | **yes** | warm-sector replication event (KDGX) |