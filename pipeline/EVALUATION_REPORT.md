# Phase 5 — Formal Evaluation Report

**Project:** ML + computational-science methods for severe-thunderstorm
structure, evolution, and tornadogenesis discrimination.
**Date:** 2026-12-18 · **Status:** research prototype; NOT an operational
tornado-prediction system.
**Living documentation:** `README.md` (per-phase detail, repro commands).
**Backups:** `workspace/backups/severe-storm-project_*_vN.zip`.

---

## 1. Objective

Establish a scientifically validated path from storm **detection** →
storm **tracking** → **tornadic-vs-nontornadic discrimination**, with a
parallel public visualization track, on native Windows (RX 6950 XT via
DirectML; CPU training). Three tracks: (A) reliable observations,
(B) earlier hazard identification, (C) public benefit.

## 2. Data foundation

Five SPC-verified severe-weather events, event-level separation preserved
throughout (an event is never split across train/test folds):

| event | radar | regime | volumes (`_mc`) | tracks (tor/non/amb) | SPC reports (matched) |
|---|---|---|---|---|---|
| 2013-05-20 Moore EF5 | KTLX | discrete supercell | 323 | 361 (38/278/45) | 2 (2) |
| 2023-03-31 Iowa outbreak | KDMX | spring squall/QLCS mix | 60 | 190 (93/46/51) | 21 (21) |
| 2024-05-21 Greenfield IA EF4 | KDMX | warm-sector supercell | 261 | 984 (81/431/472) | 13 (13) |
| 2021-12-11 KY outbreak | KOHX | cool season, overnight | 263 | 518 (298/48/172) | 39 (27) |
| 2019-04-18 SE outbreak | KDGX | warm sector, diurnal | 222 | 439 (309/23/107) | 43 (43) |

(KOHX 2011-04-27/28 also exist as 2-channel Phase-1B training/validation
data; pre-dual-pol.)

**Labels.** Conservative SPC matching (track point ≤40 km of a report
point AND ≤120 min of a ±1 h report-time candidate; ambiguous tracks
excluded from evaluation). SPC `time` carries a documented ~1 h ambiguity;
both interpretations preserved. SPC reporting bias (rural/overnight
undercount) applies.

**Radar.** NEXRAD Level-II (`unidata-nexrad-level2`), 5-moment
REF/VEL/SW/ZDR/RHO `_mc` volumes, 461×461 / 1-km max-composite grids from
the lowest sweep carrying all moments (elevation structure differs per VCP;
handled automatically).

**Environment.** HRRR wrfsfcf00 per-track join (`env_pertrack.py`,
`env_tracks_<EID>.{npz,json}`): each track sampled at its OWN first-scan
position, latest cycle with valid_time ≤ first scan (rules R1–R7).
Coverage: KOHX2021 518/518, KDMX2023 190/190, KDMX2024 984/984 (full-day
fetch), KDGX2019 438/439; **KTLX2013: none** (HRRR bucket starts
2014-07-30; R7 — flagged missing, never substituted). Join ages 3–60 min.
Sanity: median CAPE physically consistent (2024: 2780; 2023: 1860;
2021: 465 J/kg). wrfsfcf00 lacks SRH/LCL (documented gap).

## 3. Segmentation (Track A)

**Phase 1B** (REF+VEL, KOHX2011 → held-out KDMX2024): Dice 0.950 /
IoU 0.905. **Phase 1C** threshold sensitivity: robust at 40/45 dBZ
(Dice ≥0.95 each); 50 dBZ drop is task difficulty, not label arbitrariness.

**Multi-channel ablation (Phase 1E, 3 seeds, held-out KDMX2024):**

| config | Dice | IoU |
|---|---|---|
| REF+VEL | 0.8090 ± 0.0134 | 0.6982 |
| +SW | 0.7761 ± 0.0363 | 0.6568 |
| +SW+ZDR+RHO | 0.8343 ± 0.0083 | 0.7376 |
| **REF+VEL+ZDR+RHO** | **0.8452 ± 0.0063** | **0.7498** |

Dual-pol gain confirmed: **+0.036 Dice ± 0.013** vs REF+VEL, tightest seed
spread. **SW excluded** (adds nothing alongside dual-pol). Deployment:
5-channel mc5 ONNX (IR13, opset 17) on DirectML, 3.5 ms/volume, DML-vs-torch
metrics identical; **chunking ≤32 volumes/batch** mandatory (ORT-DML
large-batch corruption >~115 volumes).

**Cross-event LOEO segmentation** (3 events, seed 0): dual-pol wins or ties
all three folds (Δ Dice +0.0005 / +0.0534 / +0.0399). Cross-event Dice
(0.54–0.84) ≪ within-event (0.81–0.85): segmentation transfers, but not
trivially (mixed radar domains, VCP/elevation differences).

**Caveat:** labels are algorithmic (≥45 dBZ cores), not surveyed truth;
the stored VEL grid is a MAX-composite, so rotation proxies are lower
bounds.

## 4. Tracking (Track A)

Hungarian (linear-sum-assignment) association with constant-velocity
prediction, distance+IoU cost, explicit split (child spawn) and merge
(union-find) handling (`tracking.py`, self-tested on synthetic scenarios).
Versus fixed greedy baseline on the same 2024 predictions: tracks −34%,
tracks ≥5 scans +23%, ≥10 scans +81%, detections-in-long-tracks 32%→71.9%.
Long-track motion median 65.9 km/h (physically plausible). Remaining
caveats: 1.5% of links >20 km (fast-propagating chaining); p90 motion
144.9 km/h still high. Tracking is an association improvement, not yet
discriminative skill.

## 5. Discrimination / precursors (Track B)

### 5.1 3-event LOEO classification baselines
Dual-pol features (FEAT16/FEAT14) give large AUC gains transferring INTO
KTLX2013 (+0.26) and KDMX2024 (+0.21) but DEGRADE the KDMX2023 fold
(−0.14 to −0.18); FEAT11 keeps the only high CSI there (0.444).
**Segmentation advantage does not automatically transfer to classification.**

### 5.2 Early-window precursors — 3-event LOEO (`precursor_results.json`)
Early features = track points strictly before the SPC-report anchor
(pseudo-anchor = track midpoint for non-tornadic; documented bias).
The only encouraging fold: KDMX2023 `early` AUC 0.655 > `feat11` 0.523.

### 5.3 Replication test — 5 events (`precursor_results_5event.json`)

Train on ORIGINAL3 → test new events:

| test event | feat11 AUC | early AUC | feat11+early |
|---|---|---|---|
| KOHX20211211 | 0.485 | **0.652** | 0.490 |
| KDGX20190418 | 0.642 | n/a (93/93 positive after pre-anchor filter) | n/a |

Univariate `n_early` AUC 0.758 (KOHX), 0.871 (KDGX).

**The early-window signal REPLICATES on KOHX 2021** (0.652 vs 0.655 on
KDMX2023) while whole-track feat11 fails there — inverting the usual
pattern. Verdict: **partial replication** (2 of 3 post-hoc tests);
feat11 generalization is regime-dependent; `n_early` is partly confounded
with track persistence (tornadic tracks live longer), so it is a
persistence proxy, not pure structure-change signal.

### 5.4 5-event LOEO (`precursor_results_5event.json`, protocol=both)
AUC (feat11 / early / feat11+early): KTLX fold 0.626/0.537/0.630;
KDMX2024 0.611/0.595/0.475; KDMX2023 0.695/0.717/**0.827**; KOHX2021
0.485/**0.652**/0.490; KDGX2019 0.642/n-a/n-a. Adding a 4th training
event changed rounded results on KOHX/KDGX folds (verified, not a bug).
Calibration poor everywhere (ECE 0.18–0.55); FAR high — screening-grade
at best.

### 5.5 Temporal model (GRU) — negative result
1-layer GRU (hidden 32) over per-point series, 3 seeds:
(a) single-centroid env test — no fold beat feat11/early; env fold-
inconsistent. (b) Per-track env re-test (5-fold LOEO,
`temporal_results_pertrack.json`): AUC radar/radar+env = KTLX
0.730±0.036/0.766±0.018; KDMX2024 0.658/0.587; KDMX2023 0.288/0.332;
KOHX2021 0.557/0.523; KDGX2019 0.872/0.591. **Per-track env did not
rescue the GRU**; env helps only 1/4 env-available folds and "helps" even
where env is 100% missing (KTLX) → apparent gains are noise. The GRU
remains a negative result vs handcrafted logistic baselines at this data
scale (139–984 tracks/event). Per directive: evaluated, not chased.

## 6. Environmental findings

- **Temporal leakage control (rules R1–R7):** predictors use only
  pre-prediction-time data; latest pre-prediction cycle per track; init /
  forecast-hour / valid-time recorded separately; missing documented.
  Greenfield 21Z exclusion: post-tornadogenesis, outflow-modified
  (CAPE halved, HLCY(0-1km) 176→29 m²/s²) — retained for comparison only.
- Causal caveat: cross-cycle comparisons show temporal *evolution* of HRRR
  fields, not proof the tornado caused every change.
- Per-track sampling removed the centroid/time mismatch, but the temporal
  re-test (§5.5b) shows env still adds no consistent predictive value —
  with hourly HRRR, 3–60-min join ages, and no SRH/LCL, the env signal
  available here may simply be too coarse for track-scale discrimination.

## 7. Nowcast & integrated prototype (Track A/B integration)

Phase-3 REF(t)→REF(t+1) surrogate (SmallUNet, CPU-trained, 2 LOEO folds)
beats persistence on RMSE/r in both folds; core-aware loss gave ≤+0.007
mean core Dice (stopped per directive; MSE-blurring is structural).

Integrated prototype (`prototype_pipeline.py`, 3 streams kept SEPARATE —
no fused score until per-stream contributions are validated;
`prototype_<EID>.json`). Nowcast stream vs persistence (RMSE dBZ, r,
core Dice ≥45 dBZ):

| event | fold | checkpoint status | model | persistence | model wins? |
|---|---|---|---|---|---|
| KDMX2024 | A | held-out for fold A | 5.62 / 0.897 / 0.535 | 8.17 / 0.774 / 0.422 | yes, all 3 |
| KTLX2013 | B | held-out for fold B | 4.96 / 0.927 / 0.535 | 8.72 / 0.775 / **0.584** | RMSE+r yes; core Dice NO |
| KDMX2023 | A | **in-sample** (fold A) | 6.24 / 0.874 / 0.464 | 10.23 / 0.641 / 0.251 | yes (flagged) |
| KOHX2021 | A | unseen (demo) | 5.47 / 0.905 / 0.500 | 7.73 / 0.798 / 0.392 | yes, all 3 |
| KDGX2019 | A | unseen (demo) | 5.28 / 0.926 / 0.450 | 7.59 / 0.838 / 0.329 | yes, all 3 |

Nowcast beats persistence on field RMSE and correlation for **5/5** events
and on core Dice for **4/5** (the KTLX fold-B core-Dice deficit persists,
consistent with earlier phases). Segmentation/tracking streams run
end-to-end per event (222–984 tracks) in 15–110 s total.

## 8. Limitations (read before quoting any number)

1. **5 events, 2–5 radars = preliminary.** Fold-to-fold instability
   (esp. KDMX2023 outlier; feat11 regime dependence) cannot be resolved at
   this scale. No broad-generalization claims.
2. **Algorithmic labels** (45 dBZ cores; conservative SPC matching), not
   surveyed truth. Pseudo-anchors for non-tornadic tracks bias early-
   feature comparisons (documented).
3. **SPC ~1 h time ambiguity**; preliminary WCM magnitudes; reporting bias.
4. **KDGX2019 class imbalance** (309 tor / 23 non) is a bbox/report-field
   property; its degenerate early-AUC (93/93 positive) and trivially high
   radar-seq AUC reflect cohort composition, not skill.
5. **`n_early` persistence confound** (duration proxy).
6. **KTLX2013 has no HRRR** (R7); wrfsfcf00 lacks SRH/LCL; hourly cadence.
7. **VEL MAX-composite** rotation proxies are lower bounds.
8. **Checkpoint selection on held-out core Dice** (mild selection-on-test,
   consistent across phases).
9. **Segmentation ≠ tornado-prediction performance**; detection match rates
   are ceiling-ish, not skill.
10. **No operational claims.** ECE 0.18–0.65: probabilities are not
    calibrated products yet.

## 9. Next steps

1. **GPU training** (user goal ~15× compute): blocked on torch-directml —
   no cp314 wheel (Python 3.14, torch 2.16+cpu). Options: (a) wait for a
   cp314 wheel; (b) side-by-side Python 3.12 + torch 2.4 + torch-directml
   0.2.5 env (previously rejected as regression risk for a 381k-param
   U-Net; reconsider only with user approval); (c) ONNX-export-and-DML-
   train loop (custom, higher effort). Inference on GPU is fully validated
   and unaffected.
2. **More independent events** with a fixed target (not open-ended) — the
   cheapest lever against fold instability.
3. **Early-window signal deepening:** decouple `n_early` from persistence
   (duration-matched cohorts or rate-based features); test whether
   structure-change slopes add signal beyond it.
4. **Calibration work** before any probability claims (isotonic/Platt on
   nested folds, reliability diagrams via `eval/metrics.py`).
5. **Public track:** extend the HTML viewer to the 5 prototype events
   (segmentation + tracks + SPC markers), clearly labeled experimental.

---

## 10. Addendum — prototype consolidation cycle (2026-12-18)

Spec: `docs/NEXT_CYCLE.md`; details in README "Prototype consolidation
cycle" section. Summary:

- **GPU training environment (validated).** Isolated Python 3.11 venv
  (`store/venv311`, torch 2.4.1 + torch-directml 0.2.5.dev240914; PyPI-
  verified: no cp313/314 wheels exist). SmallUNet training: **3.97x**
  faster on RX 6950 XT (105.7 vs 419.7 ms/step), 2.77x on RX 6700 XT;
  CPU-vs-DML loss-curve agreement exact at benchmark precision. The ~15x
  *inference* figure does NOT carry to training. One-process-per-device
  is required (multi-device single process hits an autograd engine
  assert); concurrent dual-GPU training costs ~36% per-device throughput
  for ~1.5x combined throughput. Artifacts: `store/ml/gpu_train_bench*.json`.
- **Early-window signal independently evaluated (Task 2).** With stricter
  controls (train-only imputation/scaling, group-aware folds, cohort
  composition reporting): duration-matched early structural features
  reach **0.654 ± 0.053 mean AUC** (beats the unmatched cohort 0.547 on
  3/4 folds) — early features carry information independent of
  observation count/duration. `n_early` alone is NOT robust (mean AUC
  0.341; direction inverts across regimes), confirming the persistence
  confound. Artifact: `store/ml/phase2/earlywin_results.json`.
- **Prototype verified end-to-end** after the cycle (no dependency
  changes; KDMX20240521 rerun identical: 984 tracks, 70 s).
- Limitations unchanged (§8); the E4 result is still 5-event preliminary
  with 2-32 effective distinct reports per test fold.

## 11. Addendum — GPU real-workload training (2026-12-18)

First real-data training on the AMD GPUs (torch-directml, isolated
`store/venv311` environment), closing the "return to GPU training after
Phase 5" milestone. Details/repro: README "GPU real-workload training"
section; artifacts `store/ml/gpu_train_results.json`,
`mc4gpu_deployment_results.json`.

- **Protocol fidelity.** The winning REF+VEL+ZDR+RHO segmenter was
  retrained with the identical Phase 1E protocol (seeds, lr, clipping,
  loss, early stopping) on DML device 0 (6950 XT) and device 1
  (6700 XT), including two concurrent training processes — the user's
  concurrency goal demonstrated on a real workload (~2.2–2.4× per run
  vs CPU while both GPUs run; 3.97× single-process in the earlier
  benchmark).
- **Accuracy vs CPU baseline (held-out KDMX 2024-05-21 full-val Dice):**
  CPU 0.8452 ± 0.0063 (n=3) vs GPU 0.8249 ± 0.0279 (n=3;
  0.7981 / 0.8537 / 0.8229). Welch t ≈ 1.23 — no significant difference,
  but GPU variance is ~4.4× higher at current n. Claimed status:
  *validated, faithful protocol, higher observed variance* — neither
  proven parity nor a demonstrated deficit. DML kernel
  nondeterminism and earlier early-stops (epochs 12/16 vs 26) are the
  likely drivers.
- **Deployment validated on a GPU-trained model:** best GPU checkpoint
  (Dice 0.8537) exported to ONNX IR 13 / opset 17; torch↔ORT-DML max
  logit diff 4.4e-4; full-event DML metrics identical to torch; 3.9
  ms/volume inference (17× vs CPU).
- **E4 extended to 5 replicates:** duration-matched early-window AUC
  0.642 ± 0.069 — conclusion unchanged (§10), tighter uncertainty.
- Limitations unchanged (§8): 3-seed GPU comparison is itself
  preliminary; segmentation performance ≠ tornado-prediction skill.

## 12. Addendum — Phase 2 precursor cycle: GBM baselines & GRU 10-seed robustness (2026-12-19)

Details/repro: README "Phase 2 precursor cycle" section. Artifacts:
`store/ml/phase2/gbm_baseline_results.json`,
`store/ml/phase2/temporal_results_cpu10.json` (merged from parts A/B),
`store/ml/phase2/gru_device_probe.json`.

- **GBM tabular baseline (5-event LOEO):** best group feat11+early
  mean AUC **0.649 ± 0.127** — statistically indistinguishable from the
  best LR groups (E4 0.642 ± 0.069, 5 replicates). Environmental features
  *hurt* the GBM (early+env 0.340; feat11+early+env 0.564), reproducing
  the env-drag pattern seen with LR and GRU. KDGX early-only fold is
  single-class (degenerate). FAR 0.78–0.97 on most folds — unchanged
  "preliminary" status.
- **GRU 10-seed robustness (CPU, manual GRU, 60 epochs):** radar mean
  AUC **0.517** (per-fold 0.375–0.689); radar+env **0.650** (0.484–0.824).
  The prior 3-seed nn.GRU negative result (radar 0.621) was seed-lucky;
  with 10 seeds, radar-only GRU is at chance and radar+env matches the
  tabular baselines (0.650 ≈ GBM 0.649 ≈ LR 0.642). **Negative result
  confirmed.** Fold-to-fold variance dwarfs seed variance — event
  sensitivity, not optimization noise.
- **DML-GRU probe:** `aten::_thnn_fused_gru_cell` has no torch-directml
  kernel (nn.GRU backward fails on DML); a numerically equivalent manual
  GRU (max diff 7.5e-8 vs nn.GRU on CPU) runs on DML but is ~3–4× slower
  than CPU (dispatch-bound; contrast U-Net convs at 3.97× GPU speedup).
  RNN-style workloads are currently a CPU advantage under DirectML.
- Implication: further temporal-architecture work is not justified by
  current evidence; handcrafted early-window features remain the strongest
  discrimination signal available. Limitations of §8 unchanged.

## 13. Addendum — integrated prototype cycle: fixed lead-time evaluation (2026-12-19)

Full report: `docs/PROTOTYPE_REPORT.md`; artifact
`store/ml/prototype/leadeval_results.json`. The prototype now carries a
5th stream (per-track HRRR environment, context-only) and was re-verified
end-to-end on all 5 events (timestamped outputs, 12–80 s/event).

New evaluation: fixed pre-tornado lead times (cutoff = SPC anchor − L,
L ∈ {15, 30, 60} min), truncated-cohort E4 duration balancing, 3
replicates, 5-event LOEO, strict + relaxed usability modes.

- **Timing attrition is the binding constraint:** 71–99% of tracks lack
  ≥2–3 pre-cutoff scans at these leads; tornadic tracks are hit hardest
  (short-lived, often born near their own report time). Accounting is
  per-event/class in the artifact.
- **Lead-time discrimination ≈ chance:** mean AUC 0.44–0.51 across leads
  and modes vs 0.654 ± 0.053 full-window E4. The early-window signal is
  concentrated in the ~15 min nearest the report; no stable 30–60 min
  precursor is demonstrated by these features. Cohorts small (n = 2–46).
- **Fold degeneracy:** KOHX/KDGX/KDMX2023 test cohorts empty or
  single-class at most leads after balancing — documented, not patched.
- Interpretation guard: this does NOT show tornadic vs nontornadic storms
  are indistinguishable at 30–60 min — it shows the CURRENT feature set
  carries no such information, under a selection effect that biases
  surviving tracks toward unusually long-lived ones.
- Limitations of §8 unchanged; no fused score; preliminary (5 events).

---
*All numbers traceable to artifacts under `store/ml/` and logs under
`logs/`; repro commands in `README.md`.*