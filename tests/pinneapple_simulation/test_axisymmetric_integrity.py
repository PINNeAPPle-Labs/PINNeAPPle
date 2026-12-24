from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.axisymmetric_integrity import audit_native, labels, native_fields
from pinneapple_simulation.oilfield import AxisymmetricIntegrityConfig, solve_axisymmetric_integrity
from pinneapple_simulation.oilfield.axisymmetric_integrity import (
    audit_axisymmetric,
    profiles,
    thermoelastic,
)
from pinneapple_simulation.oilfield.pipe_integrity import lame_stress


def tiny(**kwargs):
    c = AxisymmetricIntegrityConfig(
        axial_cells=8, radial_cells=4, cycles=1, cycle_s=12.0, step_s=3.0
    )
    return replace(c, **kwargs)


def test_lame_limit():
    c = tiny(axial_cells=20, radial_cells=16, taper_fraction=0, thermal_expansion_k_inv=0)
    ri, ro, _ = profiles(c)
    p = np.full(c.axial_cells, c.pressure_reference_pa)
    T = np.full((c.axial_cells, c.radial_cells), c.stress_free_temperature_k)
    nodes, els, _, _, stress, vm, ledger = thermoelastic(c, ri, ro, p, T)
    r = nodes[els].mean(axis=1)[:, 0].reshape(c.axial_cells, c.radial_cells)
    rr, hh, zz, v = lame_stress(p[:, None], c.external_pressure_pa, ri[:, None], ro[:, None], r)
    for a, b in ((stress[:, :, 0], rr), (stress[:, :, 1], zz), (stress[:, :, 2], hh), (vm, v)):
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 0.01
    assert max(ledger[:3]) < 1e-8


def test_free_thermal_expansion():
    c = tiny(taper_fraction=0, external_pressure_pa=0)
    ri, ro, _ = profiles(c)
    T = np.full((c.axial_cells, c.radial_cells), c.stress_free_temperature_k + 15)
    nodes, _, u, _, s, _, ledger = thermoelastic(c, ri, ro, np.zeros(c.axial_cells), T)
    np.testing.assert_allclose(u, nodes * c.thermal_expansion_k_inv * 15, rtol=1e-8, atol=1e-12)
    assert np.max(np.abs(s)) < 0.01
    assert max(ledger[:3]) < 1e-7


def test_native_recurrences():
    r = solve_axisymmetric_integrity(tiny())
    assert r.stress_pa.shape == (5, 8, 4, 4)
    assert r.elements.shape == (32, 4)
    assert np.any(np.abs(r.step_axial_heat_w) > 0)
    assert np.all(np.diff(r.inner_radius_m, axis=0) >= 0)
    assert max(audit_axisymmetric(r).values()) < 1e-7
    assert np.all(r.threshold_observation_time_s[~r.threshold_observed] == r.config.duration_s)


def test_initial_query_no_leakage():
    # Corrosion changes the final mesh, but initial query cannot depend on it.
    c = tiny()
    a = solve_axisymmetric_integrity(c)
    b = solve_axisymmetric_integrity(replace(c, corrosion_activity=0.0))
    assert np.max(np.abs(a.nodes_rz_m[-1] - b.nodes_rz_m[-1])) > 0
    np.testing.assert_array_equal(labels(a)[0], labels(b)[0])
    assert not np.array_equal(labels(a)[1], labels(b)[1])


def test_archive_tamper(tmp_path):
    g = {"axial_cells": 8, "radial_cells": 4}
    o = {"cycles": 1, "cycle_s": 12.0, "step_s": 3.0}
    _, _, q, t = native_fields(g, o, tmp_path / "native")
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, g, o, q, t) < 1e-7
    with np.load(path) as f:
        a = dict(f)
    a["step_wall_removed_energy_j"][0, 0] += 1.0
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="removed energy"):
        audit_native(path, g, o, q, t)
