from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.steam_insulation_rz import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.steam_insulation_rz import (
    InsulationConfig,
    analytic_steady,
    audit,
    solve,
)


def test_analytic_log_resistance():
    c = InsulationConfig(
        steady=True,
        wind_variation=0.0,
        emissivity=0.0,
        end_h_w_m2k=0.0,
        axial_cells=5,
        radial_refinement=1,
    )
    r = solve(c)
    d = audit(c, r)
    q, s = analytic_steady(c)
    assert d["final_inlet_heat_w"] == pytest.approx(q, rel=1e-7)
    assert d["final_surface_min_k"] == pytest.approx(s, abs=1e-7)
    assert d["final_surface_max_k"] == pytest.approx(s, abs=1e-7)
    assert d["final_end_heat_w"] == 0.0
    assert np.max(np.ptp(r["temperature_k"][-1], axis=0)) < 1e-6


def test_transient_energy_and_end_effect():
    c = InsulationConfig(axial_cells=8, radial_refinement=1, steps=30)
    r = solve(c)
    d = audit(c, r)
    assert d["max_global_energy_residual"] < 1e-7
    assert d["max_local_energy_residual"] < 1e-7
    assert d["transient_stored_energy_j"] > 0
    assert d["final_end_heat_w"] > 0
    assert r["rates"][-1, 2] > 0
    assert np.ptp(r["outer_surface_k"][-1]) > 0
    assert np.all(r["temperature_k"] >= c.ambient_k - 1e-8)
    assert np.all(r["temperature_k"] <= c.steam_k + 1e-8)
    noend = solve(replace(c, end_h_w_m2k=0.0))
    assert noend["rates"][-1, 3] == 0


def test_archive_tamper_and_bounds(tmp_path):
    c = InsulationConfig(axial_cells=8, radial_refinement=1, steps=20)
    _, _, q, y = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, y, config=c)["max_global_energy_residual"] < 1e-7
    with np.load(path, allow_pickle=False) as a:
        out = {k: a[k].copy() for k in a.files}
    out["temperature_k"][2, 3, 3] += 2.0
    np.savez_compressed(path, **out)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y, config=c)
    with pytest.raises(ValueError):
        solve(replace(c, insulation_m=0.0))


def test_mesh_and_time_sensitivity():
    c = InsulationConfig(axial_cells=8, radial_refinement=1, steps=30)
    a = audit(c, solve(c))
    b = replace(c, steps=60, axial_cells=16, radial_refinement=2)
    d = audit(b, solve(b))
    assert d["cells"] == 4 * a["cells"]
    assert d["steps"] == 2 * a["steps"]
    assert abs(d["final_outer_heat_w"] - a["final_outer_heat_w"]) / d["final_outer_heat_w"] < 0.1
