from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.layered_history_match import audit_reference, write_native
from pinneapple_simulation.oilfield.layered_history_match import (
    TRUTH,
    LayeredHistoryConfig,
    faces_3d,
    fit_layered,
    material,
    mobility,
    pressure_3d,
    simulate_layered,
    support_weights,
    synthetic_observations,
)


def test_analytic_uniform_1d_pressure_limit():
    c = LayeredHistoryConfig(nx=6, ny=4, nz=3)
    shape = (c.nx, c.ny, c.nz)
    n = np.prod(shape)
    K = np.full((n, 3), 1.5e-12)
    s = np.full(n, 0.3)
    wi = np.zeros(shape)
    wp = np.zeros(shape)
    wi[0] = 1 / (c.ny * c.nz)
    wp[-1] = 1 / (c.ny * c.nz)
    faces = faces_3d(c)
    p, q, res = pressure_3d(c, K, s, c.rate_m3_s, faces, wi.ravel(), wp.ravel())
    lam = mobility(c, s)[0][0]
    dx = c.length_m / c.nx
    expected = (
        c.rate_m3_s
        * dx
        / (c.width_m * c.thickness_m * 1.5e-12 * lam)
        * (c.nx - 1 - np.arange(c.nx))
    )
    np.testing.assert_allclose(
        p.reshape(shape),
        np.broadcast_to(expected[:, None, None], shape),
        rtol=1e-11,
        atol=float(expected.max()) * 1e-12,
    )
    np.testing.assert_allclose(q[faces[3] > 0], 0, atol=1e-12)
    assert res < 1e-10


def test_physical_well_support_and_heterogeneity():
    for c in (LayeredHistoryConfig(), LayeredHistoryConfig(nx=16, ny=10, nz=6)):
        wi = support_weights(c, "injector").reshape(c.nx, c.ny, c.nz)
        wp = support_weights(c, "producer").reshape(wi.shape)
        assert wi.sum() == pytest.approx(1) and wp.sum() == pytest.approx(1)
        assert not np.any((wi > 0) & (wp > 0))
        assert np.ptp(material(c, TRUTH)[0][..., 0]) > 0
        assert np.all(material(c, TRUTH)[0][..., 2] < material(c, TRUTH)[0][..., 0])
    # Truth-only perturbation is defined on the finer actual truth mesh.
    c = LayeredHistoryConfig(nx=16, ny=10, nz=6)
    assert not np.array_equal(
        material(c, TRUTH)[0], material(replace(c, truth_perturbation=0.06), TRUTH)[0]
    )


def test_native_local_mass_pressure_and_tamper(tmp_path):
    c = LayeredHistoryConfig(
        nx=4, ny=3, nz=2, reports=3, calibration_reports=2, report_days=0.5, max_step_days=0.05
    )
    result = simulate_layered(c, TRUTH, record_steps=True)
    assert result.diagnostics()["water_closure"] < 1e-10
    assert result.diagnostics()["oil_closure"] < 1e-10
    _, q, y = write_native(result, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_reference(p, c, TRUTH, q, y) < 1e-8
    with np.load(p, allow_pickle=False) as d:
        arrays = dict(d)
    arrays["step_face_flux_m3_s"][2, 0] += 1e-3
    np.savez_compressed(p, **arrays)
    with pytest.raises(ValueError):
        audit_reference(p, c, TRUTH, q, y)


def test_fit_never_accepts_future_observations():
    c = LayeredHistoryConfig(
        nx=4, ny=3, nz=2, reports=3, calibration_reports=2, report_days=0.5, max_step_days=0.05
    )
    r = simulate_layered(c, TRUTH)
    obs = synthetic_observations(r)
    with pytest.raises(ValueError):
        fit_layered(c, obs)


def test_invalid_vertical_parameter_and_grid():
    with pytest.raises(ValueError):
        replace(LayeredHistoryConfig(), nz=1)
    with pytest.raises(ValueError):
        material(LayeredHistoryConfig(), np.log([1.0, 3.0, 0.3]))
