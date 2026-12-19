# Machine Learning with Tornadogenesis Research and Future Predictions

A research prototype for **severe thunderstorm observation and prediction**:
radar-based storm-core segmentation, storm tracking, tornadic-vs-nontornadic
discrimination features, fixed-lead-time evaluation, radar nowcasting, and a
browser-based 3D storm viewer — built and validated on consumer AMD GPUs
(RX 6950 XT will have to test more gpus later) with PyTorch-DirectML and ONNX Runtime on native
Windows.

> **Honesty note.** This is a *research prototype*, not an operational
> forecast system. Several important results below are negative results,
> and they are reported with the same prominence as the positive ones.
> Every number in this README traces to an artifact under
> `pipeline/store/ml/` and a repro command in the research log
> (`pipeline/README.md`).

## Headline results (5-event validated dataset)

| component | result | status |
|---|---|---|
| Storm-core segmentation (dual-pol U-Net, REF+VEL+ZDR+RHO) | held-out Dice **0.845 ± 0.006** (3 seeds); IoU 0.752 | validated |
| Dual-pol vs reflectivity+velocity ablation | +0.036 Dice from dual-pol channels; spectrum width adds nothing | validated |
| GPU training / inference (DirectML) | 2.2–4× training speedup; **17× inference** vs CPU; CPU↔GPU agreement verified | validated |
| Early-window tornadic discrimination (LOEO, duration-matched) | mean AUC **0.654 ± 0.053** | preliminary |
| **Fixed pre-tornado lead times (15/30/60 min)** | mean AUC **0.44–0.51 — at/below chance**; the signal is concentrated in the ~15 min nearest the report, not a stable long-lead precursor | key negative result |
| Temporal model (GRU, 10 seeds) | no improvement over handcrafted features | negative result |
| HRRR environmental features | consistently *hurt* discrimination; retained as context only | negative result |

Events: KTLX 2013-05-20 (Moore EF5), KDMX 2024-05-21 (Greenfield IA),
KDMX 2023-03-31 (Iowa outbreak), KOHX 2021-12-11 (KY outbreak),
KDGX 2019-04-18 (SE outbreak). Event-level leave-one-event-out splits
throughout; correlated tracks from one parent storm stay in one fold.

## What the pipeline does

```
NEXRAD Level-II + SPC tornado reports
        │  fetch/ + preprocess/
        ▼
461×461 km radar volumes (REF, VEL, SW, ZDR, RHOHV)
        │  train_segmenter / gpu_train_segmenter (DirectML)
        ▼
U-Net storm-core segmentation (ONNX IR13, DirectML inference)
        │
        ├─► Hungarian+IoU storm tracking ─► feat11 structural features
        ├─► early-window (pre-anchor) change features
        ├─► per-track HRRR environmental context (supporting only)
        ├─► REF(t)→REF(t+1) nowcast surrogate vs persistence
        └─► fixed pre-tornado lead-time evaluation harness
```

All streams emit **separate timestamped outputs** per event
(`pipeline/store/ml/prototype/prototype_<EID>.json`); no fused risk score
until per-stream contributions are validated.

## Repository layout

| path | contents |
|---|---|
| `01-research-overview.md` | original research survey: compute needs, open questions (established vs hypothesized), data sources, ML opportunities, feasibility |
| `viewer/` | live 3D supercell/tornadogenesis simulation (browser, recordable) — see below |
| `pipeline/fetch/` | SPC label + NEXRAD archive fetchers |
| `pipeline/preprocess/`, `pipeline/gpu/` | volume building, DML helpers |
| `pipeline/ml/` | all research scripts: segmentation, tracking, precursors, lead-time harness, prototype pipeline |
| `pipeline/store/ml/` | result JSONs, model checkpoints, ONNX models, event datasets |
| `pipeline/store/labels/` | SPC tornado label parquets (public data, included) |
| `pipeline/docs/PROTOTYPE_REPORT.md` | integrated-prototype completion report incl. lead-time evaluation |
| `pipeline/EVALUATION_REPORT.md` | full evaluation history, §1–§13 addenda |
| `pipeline/README.md` | phase-by-phase research log (the working journal of the project) |

Large raw data (15 GB radar, 7.5 GB HRRR, 295 MB built volumes) is
git-ignored and reproducible via the fetch/preprocess scripts.

## Reproducing the data (all public sources)

The repo deliberately excludes the ~23 GB of raw/processed data; every
source is public and anonymously downloadable, and the fetch scripts ship
with the repo:

```bash
cd pipeline
# 1. SPC tornado labels (per-year CSV -> event-filtered parquet)
python fetch/fetch_spc.py --event 2024-05-21_greenfield_ia
# 2. NEXRAD Level-II from the Unidata public S3 bucket
#    (adjust --max-files to the event window; see script help)
python fetch/fetch_nexrad.py --event 2024-05-21_greenfield_ia
# 3. HRRR surface fields (post-2014 events only)
python fetch/fetch_hrrr.py --event 2024-05-21_greenfield_ia
# 4. Radar -> 461x461 km multi-channel volumes
python preprocess/radar_preprocess.py --radar KDMX --date 20240521 \
    --event 2024-05-21_greenfield_ia
# 5. Per-track HRRR environmental sampling
python ml/env_pertrack.py
```

- Event IDs, radars, and observation windows are registered in
  `pipeline/ml/phase2_dataset.py` (`EVENTS`).
- `pipeline/store/manifest.jsonl` records the source URL and SHA-256 of
  every file downloaded during development — provenance for re-fetch or
  verification.
- Model checkpoints and ONNX exports **are** included, so the prototype
  (`ml/prototype_pipeline.py`) and lead-time harness run without
  retraining.
- Exact per-phase commands for every experiment are in the research log
  (`pipeline/README.md`, "Repro" sections).

## Running it

```bash
# 3D storm viewer (no build step)
python -m http.server 8765
# open http://localhost:8765/viewer/
# drag=orbit, wheel=zoom, right-drag=pan; sliders set CAPE/shear/RFD strength;
# ● Record captures the canvas to .webm

# research pipeline (native Windows, AMD GPU via DirectML)
cd pipeline
python fetch/fetch_spc.py --event 2024-05-21_greenfield_ia   # labels
python ml/prototype_pipeline.py --device 0                    # full prototype
python ml/prototype_leadeval.py                               # lead-time evaluation
```

Requirements: Python 3.10+ with numpy/scikit-learn/onnxruntime(-directml);
PyTorch 2.4 + torch-directml 0.2.5 for GPU training (isolated venv recipe
in the research log). NVIDIA-free: everything runs on AMD via DirectML.

## Known limitations (read before quoting any number)

- 5 events; 2–46 effective test tracks per lead-time fold → preliminary.
- SPC reports are not pixel-level labels; segmentation skill ≠ tornado
  prediction skill.
- High false-alarm ratios (0.78–0.97) persist across feature groups.
- The lead-time harness has a documented selection effect: at long leads,
  surviving tracks are biased toward unusually long-lived storms.
- The 3D viewer is a hypothesis-visualization instrument following the
  Markowski & Richardson tornadogenesis framework — order-of-magnitude
  rates, not a calibrated forecast model.

## License

MIT — see [LICENSE](LICENSE). Underlying observations are public-domain
NOAA/NWS data (NEXRAD, SPC, HRRR).
