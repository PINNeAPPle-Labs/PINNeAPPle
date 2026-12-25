import numpy as np
import pytest

from run import configuration, mesh, thermal


def test_stepped_mesh_and_joint_connectivity():
    s = mesh(ntheta=24)
    assert abs(s["area"].sum() - s["analytic_area"]) / s["analytic_area"] < 1e-12
    assert set(s["zone"]) == set(range(5))
    fine = mesh(ntheta=48, resolution=2)
    assert abs(fine["triangulated_area"] - fine["analytic_area"]) < abs(
        s["triangulated_area"] - s["analytic_area"]
    )
    i, j = s["edges"].T
    assert np.count_nonzero((s["zone"][i] == 4) & (s["zone"][j] != 4)) == 24


def test_variable_backing_analytic_and_compatibility():
    s = mesh(ntheta=12, nfloor=2)
    n = len(s["area"])
    w = np.full(n, 0.42)
    h = np.full(n, 550.0)
    a = thermal(s, w, h, steps=8)
    b = thermal(s, w, h, steps=8, backing=np.full(n, 0.15))
    np.testing.assert_array_equal(a["temperature"], b["temperature"])
    back = np.array([0.18, 0.16, 0.14, 0.12, 0.22])[s["zone"]]
    long = thermal(
        s,
        w,
        h,
        nwork=8,
        nback=4,
        backing=back,
        steps=400,
        duration=5e7,
        lateral=False,
        constant=True,
    )
    q = 250 / (1 / 16 + w / 1.7 + back / 0.8 + 1 / 8)
    np.testing.assert_allclose(
        long["temperature"][:, -1], 300 + q * (1 / 8 + back / (8 * 0.8)), atol=1e-8
    )
    with pytest.raises(ValueError, match="backing"):
        thermal(s, w, h, backing=-0.1)


def test_coupled_case_conservation_and_positive_geometry():
    c = configuration(
        np.array([1.0, 1.0, 1.0, 1.0, 550.0, 0.02, 0.5]), ntheta=12, nfloor=3, steps=32
    )
    assert len(c["area"]) == 372
    assert c["temperature"].shape == (372, 12)
    assert np.all(c["remaining"] > 0) and np.all(c["backing"] > 0)
    assert c["local_residual"] < 1e-8 and c["global_residual"] < 1e-8
    assert abs(np.sum(c["lateral"] * c["area"])) < 1e-5
