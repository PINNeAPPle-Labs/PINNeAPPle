"""Independent true 3D stationary distributor and straight duct verification."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_stationary_flow_distributor import (
    audit_native,
    predicted_ledger,
    simulate_native,
    surfaces,
    target_fields,
)
from pinneapple_simulation.numerical_solvers.civil_stationary_flow_distributor import (
    FlowDistributorConfig,
    audit,
    solve,
)


@pytest.fixture(scope="module")
def native():
    c = FlowDistributorConfig()
    return c, solve(c)


def test_actual_three_dimensional_divider(native):
    c, r = native
    assert r["fluid"].shape == (c.nx, c.ny, c.nz)
    assert not r["fluid"][-1, c.ny // 3, 0]
    assert r["fluid"][-1, 0, 0] and r["fluid"][-1, -1, 0]
    assert np.max(abs(r["velocity_dimensionless"][..., 1])) > 0
    assert np.max(abs(r["velocity_dimensionless"][..., 2])) > 0


def test_pressure_work_and_split(native):
    c, r = native
    d = audit(c, r)
    for key in (
        "continuity_max",
        "momentum_relative",
        "wall_face_error",
        "cell_velocity_replay",
        "work_relative",
        "global_flux_relative",
    ):
        assert d[key] < 1e-7, key
    assert d["inlet_volume_m3_s"] > 0
    assert d["lower_outlet_m3_s"] > 0
    assert d["upper_outlet_m3_s"] > 0
    assert 0 < d["upper_flow_fraction"] < 1
    assert d["dissipation_w"] > 0


def test_independent_rectangular_duct_limit():
    c = replace(FlowDistributorConfig(), divider=False, upper_outlet_fraction=0.0)
    errors = []
    for k in (1, 2, 3):
        cc = replace(c, nx=6 * k, ny=6 * k, nz=4 * k)
        d = audit(cc, solve(cc))
        assert d["work_relative"] < 1e-7
        errors.append(d["straight_duct_relative"])
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.05


@pytest.mark.parametrize(
    "changes",
    [
        {"nx": 11},
        {"inlet_pressure_pa": 10.0},
        {"upper_outlet_fraction": 0.7},
        {"density_kg_m3": 0.0},
        {"length_m": -1.0},
    ],
)
def test_invalid_scope(changes):
    with pytest.raises(ValueError):
        solve(replace(FlowDistributorConfig(), **changes))


def test_native_flux_tamper(native):
    c, r = native
    altered = {k: v.copy() for k, v in r.items()}
    altered["face_x"][2, 3, 3] += 0.1
    d = audit(c, altered)
    assert d["continuity_max"] > 0.1
    assert d["cell_velocity_replay"] > 0.01


def test_learned_replay(native):
    c, r = native
    _, y = target_fields(c, r)
    d = predicted_ledger(c, y)
    assert max(d.values()) < 1e-6
    y[0, 1] += 0.001
    d = predicted_ledger(c, y)
    assert d["section_flux_relative"] > 0.1
    assert d["speed_identity_m_s"] > 0.0001


def test_geometry_exact(native):
    c, _ = native
    p, n, g, v, t = surfaces(c)
    assert set(g) == {0, 1}
    assert np.all(v >= 0)
    assert np.all(v <= np.array([c.length_m, c.height_m, c.width_m]) + 1e-12)
    normal = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(np.einsum("ij,ij->i", normal, np.repeat(n, 2, axis=0)) > 0)


def test_archive_tamper(tmp_path, native):
    c, _ = native
    folder = tmp_path / "case"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["work_relative"] < 1e-7
    y[0, 0] += 0.01
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
