from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("skfem")
pytest.importorskip("gmsh")
from examples.industrial_lpm.stationary_wind_section_lab import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.stationary_wind_section_lab import (
    StationarySectionConfig,
    audit,
    contour,
    couette_limit,
    mesh_for,
    solve,
)


def test_fixed_civil_low_re_native():
    c = StationarySectionConfig(radial_cells=8)
    r = solve(c)
    d = audit(c, r)
    assert d["momentum_relative"] < 1e-7
    assert d["weak_divergence"] < 1e-7
    assert d["energy_relative"] < 1e-7
    assert d["boundary_velocity_error"] < 1e-12
    assert d["max_speed_ratio"] > 0.0
    assert d["pressure_span_dimensionless"] > 0
    assert d["elements"] > 0
    assert len(contour()) > 50
    from pinneapple_simulation.numerical_solvers.stationary_wind_section_lab import CENTER

    pts = r["points_chord"][r["body_node_ids"]] + CENTER
    assert (
        np.max(np.min(np.linalg.norm(contour()[:, None, :] - pts[None, :, :], axis=2), axis=1))
        < 1e-10
    )


def test_analytic_couette_refinement():
    a, b, c = [couette_limit(32 * m, 8 * m) for m in (1, 2, 4)]
    assert c < b < a
    assert c < 0.01


def test_archive_and_tamper(tmp_path):
    c = StationarySectionConfig(radial_cells=8)
    _, _, q, y = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, y, config=c)["weak_divergence"] < 1e-7
    with np.load(path, allow_pickle=False) as f:
        r = {k: f[k].copy() for k in f.files}
    r["velocity_dofs"][10] += 0.1
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y, config=c)
    with pytest.raises(ValueError):
        mesh_for(replace(c, reynolds=1e6))


def test_actual_mesh_refinement_and_wall_grading():
    c = StationarySectionConfig(radial_cells=6)
    d = audit(c, solve(c))
    cc = replace(c, radial_cells=12, angular_refinement=2, radial_grading=4.0)
    dd = audit(cc, solve(cc))
    assert dd["elements"] > d["elements"]
    assert dd["boundary_velocity_error"] == pytest.approx(0.0, abs=1e-12)
