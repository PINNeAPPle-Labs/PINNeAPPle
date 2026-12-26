"""Actual optional JaxSSO civil beam tests with independent closed forms."""

import importlib.util

import numpy as np
import pytest

from pinneapple_simulation.external_solvers import jaxsso_bridge as b


def test_invalid_inputs():
    a = b.cantilever_arrays()
    with pytest.raises(ValueError, match="slender"):
        b.cantilever_arrays(length=0.3, radius=0.05)
    n, c, p, fix, f = a
    with pytest.raises(ValueError, match="duplicate"):
        b._frame_arrays(n, np.r_[c, c[:1]], np.r_[p, p[:1]], fix, f)
    with pytest.raises(ValueError, match="properties"):
        b._frame_arrays(n, c, p * -1, fix, f)
    with pytest.raises(ValueError, match="loads"):
        b._frame_arrays(n, c, p, fix, np.ones((len(n), 3)))


@pytest.mark.skipif(importlib.util.find_spec("JaxSSO") is None, reason="optional JaxSSO runtime")
def test_multiple_cantilevers_and_export():
    # Vary mesh + load sign, stiffness, geometry; no repeated labels.
    cases = [
        dict(elements=2, length=1.0, radius=0.05, young=210e9, poisson=0.3, tip_force_y=100.0),
        dict(elements=4, length=1.5, radius=0.04, young=70e9, poisson=0.33, tip_force_y=-50.0),
        dict(elements=8, length=2.0, radius=0.05, young=110e9, poisson=0.28, tip_force_y=250.0),
    ]
    for cfg in cases:
        out = b.run_jaxsso_cantilever(**cfg)
        x = out.nodes[:, 0]
        L = cfg["length"]
        E = cfg["young"]
        inertia = np.pi * cfg["radius"] ** 4 / 4
        f = cfg["tip_force_y"]
        ref = f * x * x * (3 * L - x) / (6 * E * inertia)
        theta = f * x * (2 * L - x) / (2 * E * inertia)
        u = np.asarray(out.displacement_rotation)
        err = float(np.linalg.norm(u[:, 1] - ref) / np.linalg.norm(ref))
        rot_err = float(np.linalg.norm(u[:, 5] - theta) / np.linalg.norm(theta))
        print(
            "civil cantilever",
            cfg,
            "tip",
            u[-1, 1],
            "exact",
            ref[-1],
            "u rel L2",
            err,
            "rotation rel L2",
            rot_err,
            "diagnostics",
            out.diagnostics,
        )
        assert err < 1e-9 and rot_err < 1e-9
        np.testing.assert_allclose(out.reactions[0], (0, -f, 0, 0, 0, -f * L), atol=1e-7)
        assert out.diagnostics["free_dof_relative_residual"] < 1e-9
        assert out.diagnostics["relative_force_imbalance"] < 1e-9
        assert out.diagnostics["relative_moment_imbalance"] < 1e-9
        assert np.isclose(out.diagnostics["strain_energy_j"], 0.5 * f * ref[-1], rtol=1e-9)
        sample = out.to_physical_sample()
        np.testing.assert_array_equal(sample.geometry.connectivity, out.elements)
        np.testing.assert_allclose(sample.state["uy"], u[:, 1])
        train = sample.to_train_dict(
            x_vars=("x", "y", "z"), y_vars=("ux", "uy", "uz", "rx", "ry", "rz")
        )
        assert train["x"].shape == (len(x), 3) and train["y"].shape == u.shape
        np.testing.assert_allclose(train["y"], u)


@pytest.mark.skipif(importlib.util.find_spec("JaxSSO") is None, reason="optional JaxSSO runtime")
def test_native_pytree_gradient_and_underconstraint():
    import jax
    from JaxSSO.functional import fe_solve

    nodes, c, props, fix, f = b.cantilever_arrays(elements=4)
    mesh, params = b.jaxsso_frame_model(nodes, c, props, fix, f)

    def tip(alpha):
        scaled = params._replace(prop_beamcols=params.prop_beamcols.at[:, :2].multiply(alpha))
        return fe_solve(mesh, scaled, which_solver="dense")[-5]

    g = float(jax.grad(tip)(1.0))
    fd = float((tip(1.00001) - tip(0.99999)) / 0.00002)
    exact = -100.0 / (3 * 210e9 * (np.pi * 0.05**4 / 4))
    print("native gradient", g, "finite difference", fd, "exact", exact)
    assert np.isclose(g, exact, rtol=1e-9) and np.isclose(g, fd, rtol=1e-5)
    with pytest.raises(RuntimeError, match="underconstrained|ill-conditioned"):
        b.run_jaxsso_frame(nodes, c, props, np.array([0]), f)


def test_optional_dependency_refusal(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "JaxSSO", None)
    monkeypatch.setitem(sys.modules, "JaxSSO.functional", None)
    with pytest.raises(ImportError, match="jaxsso==1.1.1"):
        b.jaxsso_frame_model(*b.cantilever_arrays())
