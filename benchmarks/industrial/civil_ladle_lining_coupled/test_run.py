import numpy as np

from run import configuration, mesh, thermal


def test_geometry_area_and_floor_wall_edges():
    s = mesh(ntheta=24, nwall=20, nfloor=8)
    assert abs(s["area"].sum() - s["analytic_area"]) / s["analytic_area"] < 1e-12
    fine = mesh(ntheta=48, nwall=20, nfloor=8)
    assert abs(fine["triangulated_area"] - fine["analytic_area"]) < abs(
        s["triangulated_area"] - s["analytic_area"]
    )
    i, j = s["edges"].T
    assert np.count_nonzero((s["zone"][i] == 3) & (s["zone"][j] != 3)) == 24


def test_uniform_limit_and_active_lateral_conservation():
    s = mesh(ntheta=12, nwall=10, nfloor=4)
    w = np.full(len(s["area"]), 0.24)
    h = np.full(len(w), 550.0)
    a = thermal(s, w, h, steps=16)
    b = thermal(s, w, h, steps=16, lateral=False)
    np.testing.assert_allclose(a["temperature"], b["temperature"], atol=1e-11)
    h[0] = 600.0
    c = thermal(s, w, h, steps=16)
    assert np.linalg.norm(c["lateral"]) > 0.0
    assert abs(np.sum(c["lateral"] * s["area"])) < 1e-6
    assert (
        c["stability"] <= 0.8 and c["global_residual"] < 1e-8 and c["max_step"] < 1e-8
    )


def test_case_known_geometry_and_conservation():
    c = configuration(
        np.array([1.0, 1.0, 1.0, 550.0, 0.015, 0.5]),
        ntheta=12,
        nwall=10,
        nfloor=4,
        steps=32,
    )
    assert np.all(c["remaining"] > 0)
    assert len(c["area"]) == 168
    assert c["temperature"].shape == (168, 9)
    assert c["global_residual"] < 1e-8 and c["local_residual"] < 1e-8
