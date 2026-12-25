"""Native 3D cavity numerical and archive tests (actual icoFoam required)."""

import shutil

import numpy as np
import pytest

from examples.industrial_lpm.civil_cavity_openfoam import (
    audit_native,
    native_check,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_cavity_openfoam import (
    CavityConfig,
    blockmesh,
    diagnostics,
    grid,
    load_native,
)


def test_config_and_mesh():
    c = CavityConfig(n=8, steps=80)
    assert c.nu == pytest.approx(c.lid_speed_m_s * c.height_m / c.reynolds)
    assert "(8 8 8)" in blockmesh(c)
    with pytest.raises(ValueError):
        blockmesh(CavityConfig(reynolds=500))
    with pytest.raises(ValueError):
        blockmesh(CavityConfig(n=7))


@pytest.mark.skipif(shutil.which("icoFoam") is None, reason="Native OpenFOAM icoFoam not available")
def test_native_cavity_and_tamper(tmp_path):
    c = CavityConfig(n=8, steps=80)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["local_mass_relative"] < 1e-8
    assert d["lid_bc_relative"] == 0
    assert d["spanwise_symmetry_relative"] < 1e-8
    assert -0.4 < d["centerline_u_min_over_lid"] < -0.05
    assert y.shape == (512, 4)
    p = predicted_ledger(c, q, y)
    assert p["spanwise_symmetry_relative"] < 1e-8
    assert p["pressure_gauge_relative"] < 1e-10
    bad = y.copy()
    bad[:, 0] += 0.08
    assert predicted_ledger(c, q, bad)["volume_mean_velocity_relative"] > 0.9
    r = load_native(c, folder / "foam")
    r["phi_m3_s"][-1, 0] += c.lid_speed_m_s * c.length_m * c.width_m
    with pytest.raises(ValueError, match="local_mass_relative"):
        native_check(diagnostics(c, r))
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["target"][0, 0] += 0.1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="archive mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_roundoff_grid_index_and_bad_location():
    c = CavityConfig(length_m=0.812345678961, n=8, steps=80)
    delta = np.array([c.length_m, c.width_m, c.height_m]) / c.n
    index = np.indices((c.n, c.n, c.n)).reshape(3, -1).T
    centers = (index + 0.5) * delta
    centers[::2, 0] += 2e-13
    centers[1::2, 0] -= 2e-13
    values = np.arange(len(centers), dtype=float)
    _, actual = grid(c, {"centers_m": centers}, values)
    assert np.array_equal(actual.ravel(), values)
    centers[1, 0] += 1e-3
    with pytest.raises(ValueError, match="uniform tensor grid"):
        grid(c, {"centers_m": centers}, values)
