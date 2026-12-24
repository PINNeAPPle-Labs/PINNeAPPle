"""Actual 3D Darcy/phase space-time resolution study of physical support outputs."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.layered_history_match import (
    TRUTH,
    LayeredHistoryConfig,
    observation_values,
    simulate_layered,
)

from .layered_history_match import audit_reference, write_native


def quantities(r):
    return np.r_[observation_values(r)[-1], r.water_out_m3[-1], r.oil_out_m3[-1], r.water_in_m3[-1]]


def experiment(out):
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    base = LayeredHistoryConfig(max_step_days=0.05)
    rows = []

    def run(name, c):
        r = simulate_layered(c, TRUTH, record_steps=True)
        _, q, y = write_native(r, folder / name)
        balance = audit_reference(folder / name / "native_fields.npz", c, TRUTH, q, y)
        v = quantities(r)
        rows.append(
            dict(
                name=name,
                config=asdict(c),
                diagnostics=r.diagnostics(),
                independent_cell_balance=balance,
                min_dt_days=float(np.diff(r.step_time_s).min() / 86400),
                max_dt_days=float(np.diff(r.step_time_s).max() / 86400),
                quantities=v.tolist(),
            )
        )
        return v

    coarse = run("space_coarse", base)
    medium = run("space_medium", replace(base, nx=12, ny=8, nz=4))
    fine = run("space_fine", replace(base, nx=16, ny=10, nz=6))
    t0 = run("time_coarse", replace(base, nx=12, ny=8, nz=4, max_step_days=0.2))
    t1 = run("time_medium", replace(base, nx=12, ny=8, nz=4, max_step_days=0.1))
    # A priori tolerances on last successive difference, plus monotonic decrease.
    # These are numerical screening tolerances, not field engineering criteria.
    thresholds = np.array([0.2, 0.2, 0.2, 0.02, 0.02, 0.02, 0.01 * fine[-1], 0.01 * fine[-1], 1e-6])
    ds1, ds2 = abs(coarse - medium), abs(medium - fine)
    dt1, dt2 = abs(t0 - t1), abs(t1 - medium)

    def gates(a, b):
        return {
            "last_difference_under_tolerance": (b <= thresholds).tolist(),
            "successive_difference_nonincreasing": (b <= a + 1e-9).tolist(),
        }

    report = dict(
        names=[
            "injector_bar",
            "upper_monitor_bar",
            "lower_monitor_bar",
            "watercut",
            "upper_sw",
            "lower_sw",
            "produced_water_m3",
            "produced_oil_m3",
            "injected_water_m3",
        ],
        cases=rows,
        spatial_successive_absolute_differences=[ds1.tolist(), ds2.tolist()],
        temporal_successive_absolute_differences=[dt1.tolist(), dt2.tolist()],
        thresholds=thresholds.tolist(),
        spatial_screen=gates(ds1, ds2),
        temporal_screen=gates(dt1, dt2),
        numerical_only=True,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    experiment(a.out)
