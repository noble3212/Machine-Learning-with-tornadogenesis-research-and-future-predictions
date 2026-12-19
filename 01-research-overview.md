# Severe Storm Prediction & Tornadogenesis — Research Overview
*Compiled 2026-12-15. Sources gathered via Firecrawl search + scraping; all claims cited below. Uncertainty is quantified where the literature supports it.*

## 0. Executive summary

The practical path to a validated severe-storm prediction system runs in stages:
**storm detection & tracking → storm evolution (intensification/weakening) → tornadogenesis probability → explicit tornadogenesis prediction.**
Each stage has established baselines, public datasets, and ML approaches of increasing difficulty. On two GPUs, the feasible near-term program is: (1) ML storm detection/tracking on radar+satellite imagery, (2) ML nowcasting of storm evolution with probabilistic outputs, (3) tornadogenesis discrimination from radar/environment features, and (4) a lightweight LES-style vortex simulator for near-ground dynamics that doubles as the live 3D visualization engine. Full convective-allowing ensembles and Warn-on-Forecast-scale data assimilation are *reference targets*, not things we replicate from scratch; we consume their public outputs (HRRR, experimental WoF ensembles) and build ML on top.

---

## 1. Where compute is needed (and what we can actually afford)

### A. Convection-allowing ensembles (CAE)
- **What it is:** Models at 1–3 km grid spacing that resolve (rather than parameterize) deep convection. Ensembles of 20–30+ members are run to represent uncertainty; HRRRCast is an operational example joining hourly high-resolution ensemble forecasts ([NOAA EPIC](https://epic.noaa.gov/hrrrcast-ensemble-forecasts-join-project-eagle/)).
- **Cost driver:** Timestep is limited by the CFL condition (~10–20 s at 1 km); each member × 36–48 h forecast × 30 members is thousands of GPU/CPU-core-hours per cycle. This is why agencies run CAEs on supercomputers, not labs.
- **ML surrogates are the frontier:** A 2025 *Science Advances* paper demonstrated kilometer-scale convection-allowing model emulation using generative ML ([paper](https://www.science.org/doi/10.1126/sciadv.adv0423), [PMC copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC12857735/)); Acecast showed GPU-accelerated high-resolution emulation of regional modeling ([AMS abstract](https://ui.adsabs.harvard.edu/abs/2022AMS...10297119I/abstract)). **This is directly relevant to a 2-GPU budget**: emulating (not replacing) an HRRR-like model is plausible at our scale for a limited domain and short lead times.
- **Expensive components worth emulating:** microphysics schemes, radiation, boundary-layer physics, and the convection itself.

### B. Warn-on-Forecast (WoF)
- **What it is:** Storm-scale NWP (0.5–3 km) with explicit radar assimilation, aiming for 30–60 min probabilistic warnings on *storm* objects rather than counties ([WoF: From Vision to Reality, Wea. Forecasting 2024](https://journals.ametsoc.org/downloadpdf/view/journals/wefo/39/1/WAF-D-23-0147.1.pdf); [NOAA repo](https://repository.library.noaa.gov/view/noaa/32130)).
- **Status:** NSSL's experimental WoF system produces 3-h, 3-km, 30-member ensembles assimilating WSR-88D reflectivity and radial velocity every ~5–15 min. CAPS (Univ. of Oklahoma, NSF STC since 1989) pioneered storm-scale prediction with ARPS and runs some of the largest academic storm-scale ensembles ([NSF](https://nsf.gov/impacts/hazard-readiness/tornadoes), [CAPS publications](https://caps.ou.edu/pubs_conf.php)).
- **Compute profile:** Ensemble Kalman filtering (EnKF) for radar DA is the dominant cost — thousands of model forecasts per analysis cycle. Not reproducible on 2 GPUs at full fidelity; but *assimilation-informed ML* (learning DA corrections from WoF output pairs) is.

### C. High-resolution tornado-resolving simulations
- **What it is:** LES/CFD of the tornado vortex itself, meter-to-decameter grids, explicitly resolving the near-ground flow, boundary-layer coherent structures, debris, and surface fluxes.
- **Key findings from LES literature:**
  - Tornado surface winds in LES exceed what damage-based EF ratings indicate; gust factors and coherent structures near the surface control intensity ([JAS 2017 LES paper](https://journals.ametsoc.org/view/journals/atsc/74/5/jas-d-16-0258.1.xml)).
  - Near-surface turbulence modeling is a known open problem in tornado LES ([NCAR](https://opensky.ucar.edu/islandora/object/articles%3A26423)); debris loading alters vortex dynamics ([WVU thesis](https://researchrepository.wvu.edu/etd/2745/)); boundary-layer shear controls coherent structures ([AMS](https://ams.confex.com/ams/107ANNUAL/meetingapp.cgi/Paper/496697)).
- **Compute:** Full tornado LES is expensive (typically 10k+ GPU-core-hours), but *reduced-order / interactive* vortex models (our 3D viewer,Section 7) capture the qualitatively important dynamics for visualization and hypothesis generation at real-time cost.

### D. Radar data assimilation
- **What it is:** NEXRAD Level-II base data (reflectivity, radial velocity, spectrum width) → atmospheric state reconstruction via EnKF/3DVar/variational methods; rapid-scan radars (e.g., NOAA TPART/X-style phased array, ~60 s volumes vs. 4–6 min) multiply data volume ~5× ([NSSL](https://www.nssl.noaa.gov/research/tornadoes/)).
- **Compute profile:** The bottleneck is *ensemble propagation through the NWP model*, plus I/O of terabyte-scale archives. ML-based assimilation/emulators are an active research direction (see A).

**Bottom line for compute:** Everything in A/B/D is supercomputer-class for full fidelity. What fits on 2 GPUs: ML training on radar imagery (detection, tracking, nowcasting), feature-based tornadogenesis models, generative emulation of small domains, and real-time LES-style vortex simulation. We design around that.

---

## 2. Unresolved scientific questions (established vs. hypothesized)

### Established (peer-reviewed consensus)
1. **Supercell tornadoes require a mesocyclone**: rotation aloft (storm-relative vertical vorticity ~1–10 ×10⁻³ s⁻¹) stretched downward. Near-ground vertical vorticity in supercell simulations concentrates via stretching of horizontally-tilted vorticity generated by baroclinic/outflow boundaries ([JAS "Near Ground" vertical vorticity study](https://journals.ametsoc.org/view/journals/atsc/74/6/jas-d-16-0288.1.xml)).
2. **Tornadogenesis is a near-ground process**: the controlling step is organizing surface vorticity into a coherent, stretched column — *not* the mid-mesocyclone, which is usually already present ([Markowski & Richardson review](https://www.sciencedirect.com/science/article/abs/pii/S016980950800255X); [NSF PAR: surface vorticity organization](https://par.nsf.gov/biblio/10417769)).
3. **Damage-based EF ratings understate tornado winds** — mobile radar shows supercell tornadoes "much stronger and wider" than EF ratings ([PNAS 2021, cited in Senate 118-138](https://www.govinfo.gov/content/pkg/CRPT-118srpt138/html/CRPT-118srpt138.htm)).
4. **Warning lead time averages 15–18 min**; overnight tornadoes kill ~2.5× more ([Senate 118-138](https://www.govinfo.gov/content/pkg/CRPT-118srpt138/html/CRPT-118srpt138.htm)).
5. **Environmental predictability is better than tornadogenesis predictability**: CAPE/shear/helicity parameters skillfully discriminate *tornado-favorable environments* (e.g., significant-tornado parameters), but within an environment, which storms tornado is much less predictable — the "why some supercells tornado and others don't" question ([NSSL](https://www.nssl.noaa.gov/research/tornadoes/); [Frontiers DL review](https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2026.1787965/full)).

### Open / actively contested
6. **What triggers tornadogenesis** — leading hypotheses (not settled): (a) differential reflectivity/downdraft-driven baroclinic vorticity generation at the rear-flank downdraft (RFD) outflow boundary; (b) vertical perturbation pressure gradient acceleration concentrating vorticity; (c) vortex tube bending/tilting of mid-meso vorticity; (d) intensification of a pre-existing near-ground vortex (landspout-like) under the mesocyclone. Observational resolution of the lowest 100–500 m remains the limiting factor ([NSSL PERiLS/LIFT program](https://www.nssl.noaa.gov/research/tornadoes/)).
7. **Why some mesocyclones produce tornadoes and others don't** — RFD thermodynamics (too-cold RFD → occlusion → no tornado) is well supported but predictive skill is modest; quantitative thresholds vary by regime.
8. **Near-ground tornado dynamics controls**: debris–vortex interaction, surface roughness/building effects, and coherent structures are studied in LES but generalization to real tornadoes is unresolved ([LES papers above](https://journals.ametsoc.org/view/journals/atsc/74/5/jas-d-16-0258.1.xml)).
9. **Rapid intensification/dissipation (the "tornado life cycle")**: what makes a tornado die is among the least studied questions; field campaigns (VORTEX-EXP, PERiLS) exist because in-situ data is so scarce.
10. **Most predictive environmental variables**: beyond CAPE/0–1 km SRH/0–6 km shear, emerging candidates include near-ground convergence boundaries (outflow, drylines), low-level moisture gradient strength, and radar-observed mesocyclone depth/rotation-vorticity coupling. ML feature-importance studies disagree across regions — treat rankings as hypotheses.

**Rule applied throughout:** anything in §2.6–2.10 is labeled hypothesis-grade; the system we build should produce *probabilities*, never deterministic tornadogenesis claims.

---

## 3. Data sources (formats, availability, coverage, limitations)

| Dataset | Format / access | Coverage | Limitations |
|---|---|---|---|
| **NEXRAD Level-II** | NetCDF/AR2V; bulk archive on NOAA NCEI ([NCEI landing page](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc:C00345)); queryable copies in **Google BigQuery / AWS S3 (`s3://noaa-nexrad-level2`)** since 2021 re-hosting | CONUS, 1991–present (digital era), 0.5–1.5° VWP scans, ~4–6 min cycle | ~1 TB+/yr raw; moments are not mass-consistent; beam overshoots near-ground flow; QC issues pre-2010s; debris contamination of velocity |
| **GOES-16/18 (ABI)** | NetCDF/GRIB; **AWS `s3://noaa-goos-goese-16` / noaa-goese-18** (full archive), GOES-R Product Generation; 1–10 min scans | Full disk + CONUS sectors, 2017–present | 2 km visible / 10 min IR bands limit storm-scale tracking; flash-line density products are the practical ML input |
| **HRRR** | GRIB2; **AWS Open Data [`noaa-hrrr-pds`](https://registry.opendata.aws/noaa-hrrr-pds/)**, hourly, 3 km, ~50+ variables, surface→50 km | CONUS, 2004 (as ARW)/2015+ modern era | 3 km still parameterizes convection; model-analysis, not obs; storage huge without selection |
| **SPC tornado records** | CSV/shapefiles at [SPC archive](https://www.spc.noaa.gov/wcm/); tornado.csv (EF0–EF5, path, dates) | CONUS 1950–present | **Severe reporting bias**: undercounts rural/overnight/low-population events; EF ratings biased per §2.3; use bias-corrected datasets (Bayesian hierarchical corrections: [WAF 2019](https://journals.ametsoc.org/view/journals/wefo/34/1/wefo-d-18-0137.xml)) |
| **Radiosondes (RAOB/IGRA)** | Text/NetCDF; [IGRA archive](https://www.igra-world.com/) | Global, ~2×/day stations; sparse mesonets (OKMEX is the exception) | Temporal/sparseness vs. storm scale; use as environment labels, joined to storms by time/distance |
| **Mesonet/surface (MESONET, ASOS, ASOS-derived)** | NetCDF/CSV via MesoWest/NCEI | Varies | Inhomogeneous quality; QC flags matter |
| **MRMS** (multi-radar/multi-sensor analysis) | GRIB2/NetCDF; NCEI + S3 | CONUS, 2011+, 4 km/1-h & 15-min rapid refresh | Best "ready-made" 3D atmospheric analysis for ML labels |
| **Experimental WoF outputs** | GRIB/NetCDF, NSSL data pages | Events/campaigns + ongoing | Experimental; availability windows vary |
| **Tornado radar benchmark** | [Full-resolution polarimetric benchmark dataset](https://arxiv.org/html/2401.16437v1) (NCAR/NSF-funded, published in AI for Earth Sciences) | Selected supercell events | Small event count — the core ML data scarcity problem |

**Practical stack for 2-GPU lab:** NEXRAD Level-II (S3/BigQuery, filtered to reflectivity+velocity), GOES flash lines + IR brightness temps, HRRR subset (CAPE, SRH, shear, humidity columns), SPC tornado climatology as labels, MRMS for 3D environment. Store as Zarr/Parquet tiles on local disk; do *not* attempt full archives locally — fetch event-based subsets.

---

## 4. Existing models & competing approaches

1. **Operational baselines:** NWS/SPC convective outlooks + WoF experimental probabilistic products (tornado probability in 0–1 h hazard areas). Any system must beat or complement these.
2. **NWP:** HRRR (convection-allowing, hourly-cycled), CAPS ARPS/CAPS ensembles, NSSL experimental WoF ensemble ([WoF paper](https://journals.ametsoc.org/downloadpdf/view/journals/wefo/39/1/WAF-D-23-0147.1.pdf)).
3. **Deep-learning global/limited-area models:** GraphCast, Pangu-Weather, ECMWF AIFS/IFS-ML ([ECMWF ML dataset page](https://www.ecmwf.int/en/forecasts/datasets/machine-learning-model-data)) — strong at synoptic scale, *weak at explicit storm scale* (they smooth convection); Pangu evaluated for convective forecasting ([NSF PAR](https://par.nsf.gov/biblio/10625169)). Not competitors at the 0–2 h storm scale; they are upstream environment providers.
4. **ML nowcasting (optical flow / video prediction):** MetNet-style precipitation nowcasting and successors; reviews: [NOAA ML-for-convective-weather review](https://repository.library.noaa.gov/view/noaa/54050/noaa_54050_DS1.pdf), [Frontiers 2026 review](https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2026.1787965/full) (key gaps: physical constraints, interpretability, verification at storm scale).
5. **Tornado-specific ML:** radar-based tornado detection/classification benchmarks ([arXiv 2401.16437](https://arxiv.org/html/2401.16437v1)); 3D multiscale deep learning ([NOAA repo](https://repository.library.noaa.gov/view/noaa/60124)); TOR/rotation-detection algorithms in PyMPA/TITAN (classic, still-baseline storm detection/tracking).
6. **Generative emulation:** km-scale CAM emulation via generative models ([Sci. Adv. 2025](https://www.science.org/doi/10.1126/sciadv.adv0423)) — the template for our "cheap surrogate" ambition.

**Competitive positioning:** nobody has an end-to-end validated tornadogenesis predictor. The defensible niche = *probabilistic, radar-first, storm-object-centric* prediction with calibrated uncertainty, built on public data — i.e., the WoF/SPC pipeline but ML-native and verifiable.

---

## 5. Machine learning opportunities (mapped to techniques)

| Task | Technique | Evidence/notes |
|---|---|---|
| Identify developing thunderstorms | CNN on radar composite + GOES IR/flash-line (U-Net/ConvLSTM) | Detection is a solved-ish problem; baseline accuracy high, false-positive control is the real work ([Frontiers review](https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2026.1787965/full)) |
| Track storm movement | Optical flow / centroid trackers / ConvLSTM sequence models | Classic TITAN/SCIT baselines; DL tracking (e.g., THUNDER, MetNet-style) beats centroid methods on splits/mergers |
| Predict intensification | Seq2seq video-prediction (PredRNN-style) + probabilistic heads (ensembles/quantile loss) | Deterministic nowcast blurs; CRPS/quantile evaluation mandatory ([NOAA review](https://repository.library.noaa.gov/view/noaa/54050/noaa_54050_DS1.pdf)) |
| Tornadogenesis precursors | Gradient-boosted trees / small 3D CNNs on radar+environment features (rotation track stats, MESH, TVS depth, RFD surrogates) | Label scarcity is the binding constraint; use benchmark dataset + SPC joins; interpretability (SHAP) to test §2 hypotheses |
| Severe-weather probabilities | Calibrated classifiers (temperature scaling, isotonic) on HRRR+radar features | SPC-style probability maps; calibration curves are the deliverable, not raw AUC |
| Emulate expensive model components | Conditional generative models / neural operators on HRRR subsets | Sci. Adv. 2025 proof-of-concept; our scale = single region, short leads |
| Physics-informed ML | PINN/soft-constraint losses for vortex & boundary-layer flows | Cited as a key open gap ([Frontiers review](https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2026.1787965/full)); fits our LES-lite simulator |

**Honest constraints:** (a) tornadogenesis labels are few and biased — expect discriminative, not generative, success first; (b) ML models need physical constraints and calibration or they fail under distribution shift (GAO 2023 finding); (c) verification at storm scale is unsolved — define metrics (POD/FAR/CSI by lead time, CRPS) before training.

---

## 6. Computational feasibility — actual hardware: RX 6950 XT (16 GB) + RX 6700 XT (12 GB), Windows

**Software stack for AMD-on-Windows — validated natively 2026-12-16 (no WSL2):**
- **Validated primary: ONNX Runtime + DirectML EP** (`onnxruntime-directml` 1.24.4 on Python 3.14). Runs on both cards; GPU output matches CPU to ~1e-6. Empirical device mapping: `device_id=0` = RX 6950 XT (2.55 TFLOP/s fp32 on 2048² MatMul, ~5× the numpy CPU), `device_id=1` = RX 6700 XT (0.62 TFLOP/s — its DML path measured weak; treat 6950 XT as the compute card). See `pipeline/gpu/dml.py`.
- **Gotchas:** ORT 1.24 accepts ONNX IR ≤ 13 — pin `model.ir_version = 13` when exporting from recent `onnx`. DML fp32 MatMul reaches ~11% of the 6950 XT's fp32 peak; fp16 paths and op coverage should be benchmarked per-model before relying on peak-FLOP estimates.
- **Training path:** `torch-directml` has no Python 3.14 (or 3.11) wheel on the current index, and AMD's ROCm-Windows repo lists no cp314 torch → train with **PyTorch CPU** (torch 2.15 supports 3.14), export ONNX, infer/score on GPU via DirectML. Small-CNN training on 461×461 grids is feasible on CPU.
- **Fallback (untested):** WSL2 (Ubuntu) + ROCm 6.x + PyTorch ROCm wheels with `HSA_OVERRIDE_GFX_VERSION=10.3.0` — only if full PyTorch-GPU training becomes necessary.
- Budget implication: assume **16 GB usable on the training GPU (6950 XT)** and 12 GB on the display/simulation GPU (6700 XT). All VRAM figures below are against these.

| Workload | Fits? | Notes |
|---|---|---|
| CNN/ConvLSTM storm detection & tracking (radar tiles 256–512 px) | ✅ easily | Batch 64–256 at 256 px; hours–days per experiment on 16 GB |
| Nowcasting seq2seq (8–16 frames) | ✅ | ≤12 GB at moderate channels; 32-frame sequences need gradient checkpointing |
| Gradient-boosted trees on tabular env+radar features | ✅ (CPU) | LightGBM, trivial |
| 3D CNN on radar volume stacks | ✅ with patching | Patch-based (e.g., 64×64×8 crops); full-volume inference is tight on 12 GB |
| HRRR-subset generative emulation (e.g., 128–192² × 8 levels, one region) | ⚠️ reduced scope | Smaller domain/channels than the 24 GB assumption; diffusion/UNet proof-of-concept only |
| Full WoF EnKF ensemble | ❌ | Consume NSSL output instead |
| Tornado LES (meter-scale, 3D) | ⚠️ reduced-order only | Real-time vortex solver (3D viewer) is the instrument; offline coarse LES for validation cases |
| Live 3D simulation while training | ✅ | Viewer is light; pin it to the 6700 XT (display GPU), train on the 6950 XT |

**Design rule adopted:** no experiment may require >1 GPU or >7 days of a single GPU without a prior milestone justifying it.

---

## 7. Prioritized experimental roadmap

**Phase 0 — Observational research pipeline first (weeks 1–3)** *(sequencing decision, 2026-12-16: data pipeline precedes viewer-driven experimentation)*
- **0.1 Event registry:** select 10–20 well-documented outbreak/severe-weather events; store configs (`pipeline/events/`) as the single source of truth for every downstream fetch and experiment.
- **0.2 Label pipeline:** SPC tornado/severe-report climatology → per-event tornado/severe labels joined to radar time windows (bias caveats per §3 applied at load time, not silently).
- **0.3 Observation fetch:** NEXRAD L2 (public S3 HTTPS) + GOES flash-lines/IR + HRRR environment subsets per event → local Parquet/NetCDF store (`pipeline/store/`) with a fetch manifest (what/when/source/hash) for reproducibility.
- **0.4 Storm-object schema:** storm = (id, time series of centroid, extent, MESH/rotation proxies); shared by Phase 1/2 code and the viewer.
- **0.5 Verification protocol:** lead-time-bucketed POD/FAR/CSI, CRPS, calibration — implemented as eval code *before* any model exists.
- **0.6 Viewer role (downstream):** the live 3D simulation (`viewer/index.html`) is the **experimental visualization & hypothesis-testing interface** — parameter sweeps against pipeline events, recorded runs — not the primary product. It consumes event metadata and replays/annotates real observed cases alongside synthetic runs.

**Phase 1 — Detection & tracking ML (weeks 3–8)** ✅ *highest value/cost ratio*
- Train radar+satellite convolutional detector on Phase 0 store; baseline vs. TITAN/SCIT.
- Sequence model for storm motion/intensification nowcast (0–60 min) with probabilistic heads.
- **Gate:** beat centroid-tracker + HRRR persistence baseline on CSI at 30/60 min.

**Phase 2 — Tornadogenesis discrimination (months 3–6)**
- Feature engineering from radar tracks (TVS depth, MESH, rotation vorticity, dual-pol if available) + HRRR environment; gradient-boosted + small-3D-CNN comparison.
- Test §2 hypotheses via feature importance + SHAP on labeled events; publish calibration, not just scores.
- **Gate:** AUC/CSI improvement over SPC-style baselines on held-out outbreaks; interpretable precursors consistent with literature.

**Phase 3 — Surrogate modeling & LES-lite (months 6–12)**
- Extend the 3D viewer's vortex/boundary-layer solver into a research instrument: parameter sweeps (shear, RFD cold-pool strength, surface roughness) to probe §2.6 hypotheses; compare against LES literature (gust factors, coherent structures).
- Optional: generative emulation of a small HRRR window as a compute-economics proof.

**Phase 4 — Integration (year 2)**
- Coupled pipeline: environment (HRRR/ML) → storm evolution (Phase 1) → tornado probability (Phase 2), all visualized live in the 3D viewer; retrospective validation on 2019–2025 outbreak archive.

**Recording requirement:** the viewer supports in-browser canvas recording (WebM) of any live simulation run, so every experiment/parameter sweep is capturable as video for the record.

---

## 8. Primary sources

- NSSL tornado research program — https://www.nssl.noaa.gov/research/tornadoes/
- Warn-on-Forecast: From Vision to Reality (WAF 2024) — https://journals.ametsoc.org/downloadpdf/view/journals/wefo/39/1/WAF-D-23-0147.1.pdf
- Senate Report 118-138 (TORNADO Act, 2023) — https://www.govinfo.gov/content/pkg/CRPT-118srpt138/html/CRPT-118srpt138.htm
- GAO-24-106213 AI in natural hazard modeling (2023) — https://www.gao.gov/assets/d24106213.pdf
- Markowski & Richardson, Tornadogenesis review (Atmos. Res. 2009) — https://www.sciencedirect.com/science/article/abs/pii/S016980950800255X
- Near-ground vertical vorticity in supercell models (JAS) — https://journals.ametsoc.org/view/journals/atsc/74/6/jas-d-16-0288.1.xml
- LES tornado structure & surface gusts (JAS) — https://journals.ametsoc.org/view/journals/atsc/74/5/jas-d-16-0258.1.xml
- Tornado radar benchmark dataset — https://arxiv.org/html/2401.16437v1
- NOAA ML for convective weather review — https://repository.library.noaa.gov/view/noaa/54050/noaa_54050_DS1.pdf
- Frontiers deep-learning severe convection review (2026) — https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2026.1787965/full
- km-scale CAM emulation (Sci. Adv. 2025) — https://www.science.org/doi/10.1126/sciadv.adv0423
- HRRR on AWS — https://registry.opendata.aws/noaa-hrrr-pds/
- NEXRAD Level-II (NCEI) — https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc:C00345
- SPC tornado archive — https://www.spc.noaa.gov/wcm/
- HRRRCast ensemble — https://epic.noaa.gov/hrrrcast-ensemble-forecasts-join-project-eagle/
- NSF tornado program overview — https://www.nsf.gov/impacts/hazard-readiness/tornadoes