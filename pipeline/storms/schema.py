"""Storm-object schema (storm-run/1) and run analysis helpers.

Defines the canonical record exchanged between the 3D viewer simulation,
future radar-based storm trackers (Phase 1), and model output:

  {
    "schema": "storm-run/1",
    "created_utc": ISO-8601,
    "source": "viewer-sim" | "radar-tracking" | "model",
    "environment": {cape, shear_0_1km, rfd_strength, inflow_moisture},
    "sample_interval_sim_min": float,
    "samples": [
      {t_sim_min, stage, zeta_meso_1e3_s, zeta_ground_1e3_s, intensity,
       est_peak_wind_kmh, core_chi, core_radius_m, ef_proxy|null,
       tornado_on_ground}
    ]
  }

Units: vorticity x10^-3 s^-1; wind km/h; time sim-minutes (map to wall-clock
UTC at analysis time via the event window). `ef_proxy` is a *derived estimate*,
not a survey rating — see pipeline/README.md magnitude caveat.

Usage:
  python schema.py                      # self-test
  from schema import StormRun, transitions
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "storm-run/1"

REQUIRED_SAMPLE_KEYS = ("t_sim_min", "zeta_meso_1e3_s", "zeta_ground_1e3_s",
                        "intensity", "est_peak_wind_kmh", "tornado_on_ground")


@dataclass
class StormRun:
    """Validated storm-run/1 document."""
    created_utc: str = ""
    source: str = "unknown"
    environment: dict = field(default_factory=dict)
    samples: list = field(default_factory=list)
    path: str | None = None

    # ---- construction / validation ----
    @classmethod
    def load(cls, path):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_doc(doc, path=str(path))

    @classmethod
    def from_doc(cls, doc, path=None):
        errs = validate(doc)
        if errs:
            raise ValueError("invalid storm-run document:\n  - " + "\n  - ".join(errs))
        return cls(created_utc=doc.get("created_utc", ""),
                   source=doc.get("source", "unknown"),
                   environment=doc.get("environment", {}),
                   samples=doc.get("samples", []), path=path)

    # ---- derived quantities ----
    @property
    def peak_wind(self):
        return max((s["est_peak_wind_kmh"] for s in self.samples), default=0)

    @property
    def tornadogenesis_t(self):
        """First sim-min with tornado_on_ground True, else None."""
        for s in self.samples:
            if s.get("tornado_on_ground"):
                return s["t_sim_min"]
        return None

    @property
    def lead_time_of_max(self):
        """Sim-min of peak wind (useful vs tornadogenesis time)."""
        best, bt = -1, None
        for s in self.samples:
            if s["est_peak_wind_kmh"] > best:
                best, bt = s["est_peak_wind_kmh"], s["t_sim_min"]
        return bt


def validate(doc) -> list[str]:
    """Return list of validation errors (empty = valid)."""
    errs = []
    if doc.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA!r}, got {doc.get('schema')!r}")
    samples = doc.get("samples")
    if not isinstance(samples, list) or not samples:
        errs.append("samples must be a non-empty list")
        return errs
    for i, s in enumerate(samples):
        for k in REQUIRED_SAMPLE_KEYS:
            if k not in s:
                errs.append(f"sample[{i}] missing key {k!r}")
    ts = [s.get("t_sim_min") for s in samples if "t_sim_min" in s]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        errs.append("sample t_sim_min must be strictly increasing")
    return errs


def transitions(run: StormRun) -> dict:
    """Summarize lifecycle transitions of a run (hypothesis-testing output)."""
    t_gen = run.tornadogenesis_t
    on_ground = [s for s in run.samples if s.get("tornado_on_ground")]
    return {
        "source": run.source,
        "n_samples": len(run.samples),
        "tornadogenesis_sim_min": t_gen,
        "tornado_on_ground_samples": len(on_ground),
        "peak_wind_kmh": run.peak_wind,
        "peak_wind_at_sim_min": run.lead_time_of_max,
        "peak_wind_minus_tornadogenesis_min":
            (run.lead_time_of_max - t_gen) if (t_gen is not None and
                                               run.lead_time_of_max is not None) else None,
        "environment": run.environment,
    }


# ---------------------------------------------------------------- self-test
def _self_test():
    doc = {
        "schema": SCHEMA, "created_utc": "2026-12-16T00:00:00Z",
        "source": "viewer-sim",
        "environment": {"cape": 3000, "shear_0_1km": 20},
        "sample_interval_sim_min": 0.5,
        "samples": [
            {"t_sim_min": 0.0, "stage": "DEVELOPING", "zeta_meso_1e3_s": 2.0,
             "zeta_ground_1e3_s": 1.0, "intensity": 0.0, "est_peak_wind_kmh": 30,
             "core_chi": 30, "core_radius_m": 60, "ef_proxy": None,
             "tornado_on_ground": False},
            {"t_sim_min": 0.5, "stage": "TORNADIC THREAT", "zeta_meso_1e3_s": 11.0,
             "zeta_ground_1e3_s": 14.6, "intensity": 0.3, "est_peak_wind_kmh": 140,
             "core_chi": 80, "core_radius_m": 45, "ef_proxy": "EF0-EF1",
             "tornado_on_ground": True},
            {"t_sim_min": 1.0, "stage": "TORNADO - INTENSE", "zeta_meso_1e3_s": 12.0,
             "zeta_ground_1e3_s": 30.0, "intensity": 0.8, "est_peak_wind_kmh": 262,
             "core_chi": 170, "core_radius_m": 30, "ef_proxy": "EF4",
             "tornado_on_ground": True},
        ],
    }
    assert validate(doc) == [], validate(doc)
    run = StormRun.from_doc(doc)
    assert run.tornadogenesis_t == 0.5
    assert run.peak_wind == 262
    tr = transitions(run)
    assert tr["tornadogenesis_sim_min"] == 0.5 and tr["peak_wind_kmh"] == 262
    # invalid doc must raise
    bad = json.loads(json.dumps(doc)); bad["samples"][2]["t_sim_min"] = 0.4
    try:
        StormRun.from_doc(bad); assert False
    except ValueError:
        pass
    print("schema self-test OK:", json.dumps(tr, indent=1))


if __name__ == "__main__":
    _self_test()