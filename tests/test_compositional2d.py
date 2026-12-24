"""Independent pressure-volume, Darcy and actual unequal-phase conservation."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from examples.industrial_lpm.compositional2d import archive_native, audit_config, independent_flash
from pinneapple_simulation.oilfield.compositional2d import (
    LayeredCompositionalConfig,
    phase,
    solve_layered,
    volume_pressure,
)


def test_binary_phase_volume_inversion_independent():
    c = LayeredCompositionalConfig()
    z = np.array([0.01, 0.4, 0.95])
    p = np.array([8.5e6, 10e6, 12e6])
    T = np.array([320.0, 340.0, 350.0])
    b, x, y, vl, vv, sg, vm = phase(c, z, p, T)
    ib, ix, iy, ivl, ivv, isg, ivm = independent_flash(c, z, p, T)
    assert np.allclose(b, ib) and np.allclose(sg, isg) and np.allclose((1 - b) * x + b * y, z)
    assert np.any(abs(sg - b) > 0.01)
    n = np.array([2e4, 3e4, 4e4])
    pore = n * vm
    actual = volume_pressure(c, n, z, T, pore, np.full_like(p, 10e6))
    expected = np.array(
        [
            brentq(
                lambda q, i=i: n[i] * independent_flash(c, z[i], q, T[i])[-1] - pore[i], 4e6, 19e6
            )
            for i in range(len(z))
        ]
    )
    assert np.allclose(actual, expected, rtol=1e-9)
    with pytest.raises(ValueError, match="outside supported pressure"):
        volume_pressure(c, n, z, T, pore * 100.0, p)


def test_actual_layered_component_energy_and_transverse(tmp_path):
    c = replace(LayeredCompositionalConfig(), nx=8, ny=4, duration_s=80000.0)
    r = solve_layered(c)
    d = r.diagnostics(c)
    assert (
        max(
            d[k]
            for k in (
                "total_residual",
                "co2_residual",
                "oil_residual",
                "sensible_energy_residual",
                "pore_volume_residual",
            )
        )
        < 1e-8
    )
    assert d["peak_vapor_volume_fraction"] > d["peak_vapor_mole_fraction"] > 0
    assert np.max(abs(r.phase_flux_y_m3_s)) > 0 and d["injected_co2_mol"] > 0
    assert np.any(np.isclose(r.time_s, c.duration_s * c.switch_fraction))
    _, q, y = archive_native(c, r, tmp_path)
    assert (
        max(
            audit_config(
                tmp_path / "native_fields.npz", c, q.astype(np.float32), y.astype(np.float32)
            )
        )
        < 1e-8
    )
    wrong = y.copy()
    wrong[0, -1] *= 1.1
    with pytest.raises(ValueError, match="target reconstruction"):
        audit_config(tmp_path / "native_fields.npz", c, q, wrong)
    with np.load(tmp_path / "native_fields.npz", allow_pickle=False) as a:
        data = {k: a[k].copy() for k in a.files}
    data["component_boundary_flux_mol_s"][0, 0, 0, 0] *= 1.1
    np.savez_compressed(tmp_path / "tamper.npz", **data)
    with pytest.raises(ValueError, match="boundary flux mismatch"):
        audit_config(tmp_path / "tamper.npz", c, q, y)
