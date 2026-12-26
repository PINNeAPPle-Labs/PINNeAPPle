"""Explicit bounded research sweep of straight water-pipe pressure loss.

Uses existing Core correlations, never reduces a requested interval to its last
endpoint and never assigns a turbulent correlation to transitional cells.
"""
from __future__ import annotations

import math

from .pipe_flow import colebrook, darcy_pressure_drop, laminar


def _grid(bounds, count):
    if any(isinstance(value, bool) for value in bounds):
        raise ValueError("numeric bounds required")
    lo, hi = map(float, bounds)
    if not math.isfinite(lo) or not math.isfinite(hi) or not 0 < lo < hi:
        raise ValueError("bounds must be finite, positive, and strictly increasing")
    if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= 21:
        raise ValueError("use 2 to 21 samples per axis")
    return [lo + (hi - lo) * i / (count - 1) for i in range(count)]


def sweep_straight_water_pipe(*, diameter_mm, flow_m3h, length_m: float,
                              roughness_um: float, diameter_samples: int = 5,
                              flow_samples: int = 5, objective: str | None = None):
    """Grid of water at 20 C, fully developed horizontal straight circular pipe.

    The caller must supply both bounds, length, roughness, and an optional
    explicit goal. Transitional cells are left unevaluated; the minimum, if
    requested, is a candidate among evaluated grid points, not an optimum of
    the continuous design space or an engineering recommendation.
    """
    ds = _grid(diameter_mm, diameter_samples)
    qs = _grid(flow_m3h, flow_samples)
    if isinstance(length_m, bool) or isinstance(roughness_um, bool):
        raise ValueError("numeric length and roughness required")
    length, roughness = float(length_m), float(roughness_um)
    if (not .005 <= ds[0] / 1000 < ds[-1] / 1000 <= .5
            or not .001 <= qs[0] < qs[-1] <= 100
            or not math.isfinite(length) or not .1 <= length <= 1000
            or not math.isfinite(roughness) or not 0 <= roughness <= 500):
        raise ValueError("requested sweep exceeds the bounded straight-water-pipe research domain")
    if objective not in (None, "minimum_pressure_drop"):
        raise ValueError("unsupported objective; provide None or minimum_pressure_drop")
    rho, mu = 998.2, 0.001002
    rows = []
    for dmm in ds:
        d = dmm / 1000
        for qm3h in qs:
            q = qm3h / 3600
            velocity = 4 * q / (math.pi * d**2)
            re = rho * velocity * d / mu
            rel = roughness * 1e-6 / d
            row = {"diameter_mm": dmm, "flow_m3h": qm3h, "reynolds": re,
                   "velocity_m_s": velocity, "friction_factor": None,
                   "pressure_drop_pa": None, "reference_relative_residual": None,
                   "method": None, "status": "not_run"}
            if re < 2300:
                f = laminar(re)
                dp = darcy_pressure_drop(f, length, d, rho, velocity)
                ref = 128 * mu * length * q / (math.pi * d**4)
                residual = abs(dp - ref) / ref
                row.update(method="Hagen-Poiseuille / Darcy", regime="laminar",
                           friction_factor=f, pressure_drop_pa=dp,
                           reference_relative_residual=residual,
                           status="computed" if residual <= 1e-10 else "failed")
            elif 4000 <= re <= 1e8 and rel <= .05:
                f = colebrook(re, rel)
                dp = darcy_pressure_drop(f, length, d, rho, velocity)
                lhs = 1 / math.sqrt(f)
                rhs = -2 * math.log10(rel / 3.7 + 2.51 * lhs / re)
                residual = abs(lhs-rhs) / lhs
                row.update(method="Colebrook-White / Darcy", regime="turbulent",
                           friction_factor=f, pressure_drop_pa=dp,
                           reference_relative_residual=residual,
                           status="computed" if residual <= 1e-10 else "failed")
            else:
                row.update(regime="transitional" if re < 4000 else "outside_correlation",
                           reason="No supported correlation claimed for this cell.")
            rows.append(row)
    computed = [r for r in rows if r["status"] == "computed"]
    candidate = min(computed, key=lambda r: r["pressure_drop_pa"]) if computed and objective else None
    return {
        "schema": "pinneapple.straight-water-pipe-sweep/1",
        "inputs": {"diameter_mm": ds, "flow_m3h": qs, "length_m": length, "roughness_um": roughness,
                   "density_kg_m3": rho, "viscosity_pa_s": mu, "temperature_c": 20},
        "rows": rows, "requested_count": len(ds) * len(qs), "computed_count": len(computed),
        "not_run_count": sum(r["status"] == "not_run" for r in rows), "failed_count": sum(r["status"] == "failed" for r in rows),
        "objective": objective, "grid_candidate": candidate,
        "decision": "REJECT" if any(r["status"] == "failed" for r in rows) else "REVIEW",
        "evidence": {"analytic_reference": "computed correlations and independent closed-form/residual check",
                     "experimental_validation": "NOT_RUN"},
        "limitations": ["No fittings, bends, elevation change, transient, compressibility or other fluid.",
                        "Transitional flow is not estimated or interpolated.",
                        "No operational qualification or continuous optimum."],
    }
