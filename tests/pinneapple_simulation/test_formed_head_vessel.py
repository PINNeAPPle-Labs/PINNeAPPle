from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.formed_head_vessel import audit_native, native_fields
from pinneapple_presets.cases.formed_head_reference import FormedHeadConfig, solve_formed_head
from pinneapple_presets.cases.pressure_vessel import PressureVessel


def test_actual_formed_heads_and_closed_end_lame():
    c = FormedHeadConfig()
    r = PressureVessel.refined_reference(c)
    assert len(r.elements) == (c.shell_cells + 2 * c.head_cells) * c.through_cells
    assert r.nodes_rz_m[:, 1].min() < -c.shell_length_m / 2
    assert r.nodes_rz_m[:, 1].max() > c.shell_length_m / 2
    d = r.diagnostics()
    assert d["midplane_lame_relative_l2"] < 0.005
    assert d["balance"]["section_axial_thrust_relative_error"] < 0.005
    assert (
        max(
            d["balance"][k]
            for k in ("virtual_work_free", "pressure_axial_thrust", "energy_clapeyron")
        )
        < 1e-7
    )


def test_zero_and_linear_pressure():
    c = FormedHeadConfig(shell_cells=16, head_cells=8, through_cells=2)
    zero = solve_formed_head(replace(c, prescribed_pressure_pa=0))
    assert np.max(np.abs(zero.displacement_rz_m)) == 0
    r = solve_formed_head(c)
    q = solve_formed_head(replace(c, prescribed_pressure_pa=c.prescribed_pressure_pa / 2))
    np.testing.assert_allclose(q.stress_pa, r.stress_pa / 2, rtol=1e-10, atol=1e-5)
    assert q.strain_energy_j == pytest.approx(r.strain_energy_j / 4, rel=1e-10)


def test_hemisphere_mesh_and_equilibrium():
    r = solve_formed_head(
        FormedHeadConfig(head_depth_ratio=1.0, shell_cells=16, head_cells=8, through_cells=2)
    )
    assert np.isfinite(r.gauss_stress_pa).all()
    assert r.balance["pressure_axial_thrust"] < 1e-10
    assert r.balance["virtual_work_free"] < 1e-7


def test_native_archive_tamper(tmp_path):
    g = {"shell_cells": 16, "head_cells": 8, "through_cells": 2}
    _, _, q, t = native_fields(g, {}, tmp_path / "native")
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, g, {}, q, t) < 1e-7
    with np.load(path) as f:
        a = dict(f)
    a["stress_pa"][0, 0] += 1e5
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="constitutive"):
        audit_native(path, g, {}, q, t)


def test_scope_rejects_unqualified_inputs():
    with pytest.raises(ValueError):
        FormedHeadConfig(prescribed_pressure_pa=1e6)
