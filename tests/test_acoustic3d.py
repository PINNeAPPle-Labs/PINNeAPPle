"""Actual scalar 3-D wave physics and independent native ledger."""

import numpy as np
import pytest

from examples.industrial_lpm import acoustic3d as a
from pinneapple_simulation.numerical_solvers.acoustic3d import (
    Acoustic3DConfig,
    analytic_axis_mode,
    aperture,
    homogeneous_benchmarks,
    material,
)


def test_geometry_finite_aperture_and_manufactured_mode():
    c = Acoustic3DConfig()
    rho, K, mask = material(c)
    assert mask.ndim == 3 and mask.any() and np.all(rho > 0) and np.all(K > 0)
    weights = aperture(c, c.probes[2])
    assert weights.ndim == 3 and (weights > 0).sum() > 4 and np.isclose(weights.sum(), 1.0)
    assert not np.any(mask & (weights > 0))
    faces, points, normals = a.geometry(c)
    assert faces.shape[1:] == (4, 3) and points.shape == normals.shape
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    mode = analytic_axis_mode(c)
    assert mode["eigenmode_residual"] < 1e-10 and mode["time_recurrence_error"] < 1e-10


def test_actual_sponge_and_tof():
    c = Acoustic3DConfig()
    evidence, sponge, rigid = homogeneous_benchmarks(c)
    assert sponge.residual() < 1e-9 and rigid.residual() < 1e-9
    assert (
        evidence["sponge_dissipation_fraction"] > 0.5 and evidence["late_rms_sponge_to_rigid"] < 1.0
    )
    # Broad scope: first-peak picking with finite aperture/grid and near field.
    assert evidence["relative_tof_error"] < 0.35
    assert np.all(np.diff(sponge.dissipated_j_s2) >= -1e-12)
    assert np.all(rigid.dissipated_j_s2 == 0)


def test_native_archive_actual_center_3d_and_float32_tamper(tmp_path):
    g = {}
    o = {}
    _, _, q, target = a.simulate_native(g, o, tmp_path / "native")
    assert target.shape == (5, 4) and np.max(target[:, 0]) > 0
    path = tmp_path / "native/native_fields.npz"
    assert max(a.audit_native(path, g, o, q.astype(np.float32), target.astype(np.float32))) < 1e-9
    wrong = target.copy()
    wrong[0, 0] += 1.0
    with pytest.raises(ValueError, match="target reconstruction"):
        a.audit_native(path, g, o, q, wrong)
    with np.load(path, allow_pickle=False) as r:
        data = {k: r[k].copy() for k in r.files}
    data["dissipated_j_s2"][0, 0, -1] *= 0.9
    np.savez_compressed(tmp_path / "tamper.npz", **data)
    with pytest.raises(ValueError, match="energy replay"):
        a.audit_native(tmp_path / "tamper.npz", g, o, q, target)
