# Integrated Severe-Weather Prototype — Final Report (2026-12-19)

Status: **working retrospective prediction prototype.** End-to-end pipeline
runs on all five validated events; component outputs are timestamped,
reproducible, and kept separate; fixed-lead-time evaluation completed.
This report is the cycle completion deliverable.

---

## 1. What the prototype is

`ml/prototype_pipeline.py` runs five streams over each radar event and
writes ONE timestamped JSON per event (`store/ml/prototype/prototype_<EID>.json`).
No fused risk score — per-stream contributions are not yet validated as a
combination (standing directive).

| stream | component | source artifact | status |
|---|---|---|---|
| segmentation | mc5 dual-pol U-Net (ONNX IR13, DirectML device 0) | Phase 1E/5 cycle; held-out Dice 0.845 ± 0.006 (3 seeds, CPU protocol) | live |
| tracking | Hungarian+IoU storm tracks + feat11 + conservative SPC labels | Phase 1D | live |
| early features | pre-anchor structural-change features (E4 design) | Phase 2 cycle; full-window E4 AUC 0.654 ± 0.053 | live |
| environment | per-track HRRR context (CAPE, CIN, HLRY, shear, MSLP, T2m) | `ml/env_pertrack.py`; **supporting context only** — env did not improve discrimination (LR/GBM/GRU cycles) | live |
| nowcast | REF(t)→REF(t+1) surrogate vs persistence (fold A/B checkpoints, unseen-event flags) | Phase 3 | live |

Verification run 2026-12-19 (`logs/prototype_verify_v5.log`), all five
events completed, 12–80 s each, timestamps asserted on every per-volume and
per-track record:

| event | volumes | tracks | tornadic | env available | elapsed |
|---|---|---|---|---|---|
| KTLX20130520 | 323 | 361 | 38 | no (pre-2014 HRRR gap — documented, not substituted) | 48.7 s |
| KDMX20240521 | 261 | 984 | 81 | yes (0 missing tracks) | 79.6 s |
| KDMX20230331 | 60 | 190 | 93 | yes (0 missing) | 12.2 s |
| KOHX20211211 | 263 | 518 | 298 | yes (0 missing) | 43.2 s |
| KDGX20190418 | 222 | 439 | 309 | yes (1 missing track) | 41.9 s |

Environment note: the prototype requires the main Python 3.14 interpreter
(ORT-DML inference chain); `store/venv311` gained pandas+requests this cycle
so the `phase2_dataset → fetch_spc` import chain resolves in both.

## 2. New result — fixed pre-tornado lead-time evaluation

`ml/prototype_leadeval.py` → `store/ml/prototype/leadeval_results.json`.
Protocol: for leads L ∈ {15, 30, 60} min, per-track cutoff = (SPC anchor − L);
early features recomputed strictly pre-cutoff; truncated-cohort E4 duration
balancing (3 replicates); balanced LR, train-only imputation+scaling;
5-event LOEO. Two usability modes: **strict** (E4-consistent, all features
finite) and **relaxed** (≥2 pre-cutoff points, median imputation).

### Pooled results (mean AUC over defined folds)

| lead | strict AUC | strict folds | relaxed AUC | relaxed folds |
|---|---|---|---|---|
| 15 min | 0.463 | 2 | 0.508 ± 0.211 | 5 |
| 30 min | 0.469 | 2 | 0.445 | 2 |
| 60 min | 0.500 | 2 | 0.500 | 2 |
| **full window (baseline E4)** | **0.654 ± 0.053** | 4–5 | — | — |

Per-fold test AUCs (strict / relaxed, n_test): KTLX 0.454/0.428 (n=12/18),
0.333/0.259 (n=6), 0.667/0.333 (n=6); KDMX2024 0.472/0.545 (n=38/46),
0.605/0.631 (n=18/22), 0.333/0.667 (n=2); KDMX2023 deg/0.900 (n=0/10);
KOHX deg/0.333 (n=0/2); KDGX deg/0.333 (n=0/2).

### Finding 1 — timing attrition is the dominant constraint

At fixed leads, most tracks simply do not have enough pre-cutoff history:

| event | unusable @15 min (strict) | @30 min | @60 min |
|---|---|---|---|
| KTLX20130520 | 225/316 (71%) | 272 (86%) | 307 (97%) |
| KDMX20240521 | 438/512 (86%) | 482 (94%) | 510/512 (99.6%) |
| KDMX20230331 | 128/139 (92%) | 133 (96%) | 137 (98%) |
| KOHX20211211 | 311/346 (90%) | 331 (96%) | 342 (99%) |
| KDGX20190418 | 285/332 (86%) | 312 (94%) | 326 (98%) |

Tornadic tracks are hit hardest (they are frequently short-lived and are
often born near their own report time), which biases every lead-time cohort
toward tracks that existed unusually early. This selection effect is
documented per event/class in the artifact (`timing_failures`).

### Finding 2 — the discrimination signal is concentrated near the anchor

Full-window E4 reaches 0.654, but at 15–60 min before the report the
pre-cutoff early features are at or below chance (0.44–0.51) on the
surviving tracks. Read honestly: **whatever the early-window features
capture is mostly information accrued in the last ~15 minutes before the
report, not a stable 30–60 minute precursor.** With n_test as small as
2–46 per fold, these means carry wide uncertainty — but no fold shows a
consistent above-chance lead-time signal, and the relaxed mode (which
doubles the cohort on 3 events) does not change the picture.

### Finding 3 — fold degeneracy pattern

KOHX/KDGX/KDMX2023 test cohorts are empty or single-class at most leads
(after duration balancing), because non-tornadic tracks in those outbreaks
rarely survive the pre-cutoff requirement. This mirrors the known
single-class KDGX degeneracy from the earlywin cycle and is reported, not
patched.

## 3. Missing-data and timing failures (systematic)

- KTLX20130520: no HRRR (pre-2014) — environment stream reports
  `available: false` with note; no substitution (R7 rule).
- KDGX20190418: 1 track missing HRRR join; single-class early cohorts.
- KDMX20230331: only 60 volumes in the event window — shortest observation
  window of the five; largest positive fraction (93/190 tracks).
- Nowcast: KDMX20230331/KOHX/KDGX flagged `event_unseen_in_nowcast_training`
  (fold-A checkpoint applied as documented surrogate demo).
- Environment sampling time sensitivity (README, "Environmental Temporal
  Sensitivity") still applies to the context stream.

## 4. Reproducibility

```bash
cd severe-storm-project/pipeline
python ml/prototype_pipeline.py --device 0     # main python 3.14 (ORT-DML)
python ml/prototype_leadeval.py                # any python with sklearn
```

Determinism: DML inference is nondeterministic at the last-bit level
(established in the GPU cycle); KDMX20240521 volume/track counts are
identical to the 2026-12-18 verification run (261 volumes / 984 tracks).
Lead-time harness is CPU/sklearn — deterministic given seeds 0/1/2.

## 5. Limitations (unchanged standing caveats)

- 5 events; correlated tracks per parent storm; 2–46 effective test tracks
  per lead-time fold → every number is preliminary.
- SPC reports are not pixel labels; segmentation performance ≠ tornado
  prediction skill.
- No fused score: the combination of streams has NOT been shown to improve
  prediction; it is reported as parallel context only.
- Pseudo-anchor bias for non-tornadic tracks (track midpoint) persists in
  the lead-time protocol; symmetric truncation mitigates but does not
  remove it.
- FAR remains high (0.78–0.97) across feature groups; the prototype is an
  evaluation instrument, not a warning product.

## 6. What this enables next

1. The lead-time harness is the evaluation backbone any future
   discrimination improvement must be measured against (fixed leads,
   duration control, timing-failure accounting).
2. If a real 30–60 min precursor exists, it is NOT in the current
   early-window feature set — candidate directions: radar-derived
   rotation-persistence metrics at longer lags, or environmental evolution
   (the one variable class never tested at fixed leads because it hurt at
   full window).
3. The public visualization track can consume the prototype JSONs directly
   (all outputs timestamped).