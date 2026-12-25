"""Actual optional scientific runtimes; tests skip only when absent."""

import importlib.util

import numpy as np
import pytest

from pinneapple_simulation.external_solvers import jax_scientific as bridge


def test_missing_dependency_fails_closed(monkeypatch):
    def unavailable(_):
        raise ModuleNotFoundError("optional runtime unavailable")

    monkeypatch.setattr(bridge, "import_module", unavailable)
    with pytest.raises(ImportError, match="exponax==0.2.1"):
        bridge.exponax_vorticity_stepper(16, 2 * np.pi, 0.01, 0.1)
    with pytest.raises(ImportError, match="phiflow==3.4.0"):
        bridge.run_phiflow_periodic(None)
    with pytest.raises(ImportError, match="fluxfem==0.3.10"):
        bridge.run_fluxfem_tension()


def test_jax_parameter_pytree_external_model():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from pinneapple_veriphysics.jax_interop import jax_point_model
    from pinneapple_veriphysics.model_adapter import check_model

    jax.config.update("jax_enable_x64", True)
    params = {"layer": {"w": jnp.array([2.0, 3.0]), "b": jnp.array(1.0)}}

    def fn(p, x):
        return jnp.dot(p["layer"]["w"], x) + p["layer"]["b"]

    names = {
        "input_names": ("x", "y"),
        "output_names": ("z",),
        "units": {"x": "1", "y": "1", "z": "1"},
    }
    a = jax_point_model(fn, params, **names)
    X = np.array([[0.2, 0.4], [0.5, 0.8]])
    np.testing.assert_allclose(a.predict(X), [[2.6], [4.4]])
    np.testing.assert_allclose(a.jacobian(X), [[[2, 3]], [[2, 3]]])
    params["layer"]["w"] = jnp.array([4.0, 6.0])
    b = jax_point_model(fn, params, **names)
    np.testing.assert_allclose(a.predict(X), [[2.6], [4.4]])
    np.testing.assert_allclose(b.predict(X), [[4.2], [7.8]])
    report = check_model(a, X)
    jac = next(
        r for r in report.results if r.name == "analytic gradient against finite differences"
    )
    assert jac.status == "pass"
    bad = jax_point_model(lambda p, x: jnp.ones((1, 1)), params, **names)
    with pytest.raises(ValueError, match="expected output shape"):
        bad.predict(X)


@pytest.mark.skipif(importlib.util.find_spec("exponax") is None, reason="optional Exponax runtime")
def test_exponax_forced_nonlinear_and_gradient():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    fields = []
    for n in (24, 48, 96):
        x = np.arange(n) * 2 * np.pi / n
        X, Y = np.meshgrid(x, x, indexing="ij")
        w = np.sin(2 * X) + np.cos(3 * Y) + 0.3 * np.sin(2 * X + 3 * Y) + 0.2 * np.cos(X - 4 * Y)
        out = bridge.run_exponax_vorticity(w, dt=0.005, viscosity=0.01, steps=40, injection_mode=4)
        assert out.diagnostics["energy_balance_trapezoid_abs_max"] < 1e-7
        assert out.diagnostics["divergence_rms_max"] < 1e-10
        fields.append(np.asarray(out.fields["omega"][-1]))
    coarse = np.linalg.norm(fields[0] - fields[1][::2, ::2]) / np.linalg.norm(fields[1][::2, ::2])
    fine = np.linalg.norm(fields[1] - fields[2][::2, ::2]) / np.linalg.norm(fields[2][::2, ::2])
    assert coarse < 0.001 and fine < coarse / 10
    sample = out.to_physical_sample()
    np.testing.assert_allclose(sample.state["omega"].values, out.fields["omega"])
    assert np.array_equal(sample.state.t.values, out.coords["t"])
    step = bridge.exponax_vorticity_stepper(16, 2 * np.pi, 0.01, 0.05)
    x = jnp.arange(16) * 2 * jnp.pi / 16
    w = jnp.broadcast_to(jnp.sin(x)[None, None, :], (1, 16, 16))

    def fun(a):
        return jnp.mean(step(a * w) ** 2)

    grad = float(jax.grad(fun)(1.0))
    numerical = float((fun(1.00001) - fun(0.99999)) / 0.00002)
    assert np.isclose(grad, numerical, rtol=1e-6)
    # Independent exact unforced single Fourier mode.
    assert np.isclose(grad, np.exp(-2 * 0.05 * 0.01), rtol=1e-8)
    with pytest.raises(ValueError, match="zero spatial mean"):
        bridge.run_exponax_vorticity(np.ones((16, 16)))


@pytest.mark.skipif(importlib.util.find_spec("phi") is None, reason="optional PhiFlow runtime")
def test_phiflow_jax_shear_refinement_and_export():
    from phi import flow as p

    errors = []
    for n in (16, 32):
        out = bridge.run_phiflow_periodic(
            lambda x, y: p.math.stack([p.math.sin(y), 0 * y], p.channel(vector="x,y")),
            shape=(n, n),
            viscosity=0.1,
            dt=0.02,
            steps=4,
        )
        exact = np.sin(out.coords["y"])[None, :] * np.exp(-0.1 * 0.08)
        exact = np.broadcast_to(exact, (n, n))
        errors.append(
            np.linalg.norm(np.asarray(out.fields["u"][-1]) - exact) / np.linalg.norm(exact)
        )
        assert out.diagnostics["face_divergence_rms_max"] < 1e-9
        assert np.max(abs(np.asarray(out.fields["v"]))) < 1e-8
        assert out.diagnostics["energy"][-1] < out.diagnostics["energy"][0]
        sample = out.to_physical_sample()
        np.testing.assert_allclose(sample.state["u"].values, out.fields["u"])
    print("PhiFlow exact shear relative errors", errors)
    assert errors[1] < errors[0] and errors[1] < 1e-3


@pytest.mark.skipif(importlib.util.find_spec("fluxfem") is None, reason="optional FluxFEM runtime")
def test_fluxfem_actual_structural_patch_and_export():
    for mesh in ((2, 2, 2), (4, 2, 2)):
        out = bridge.run_fluxfem_tension(elements=mesh)
        expected = out.coords * np.array([0.001, -0.0003, -0.0003])
        l2 = np.linalg.norm(np.asarray(out.displacement) - expected) / np.linalg.norm(expected)
        stress = np.asarray(out.stress_voigt)
        print(
            "FluxFEM",
            mesh,
            "relative L2",
            l2,
            "stress max err",
            np.max(abs(stress - np.array([1, 0, 0, 0, 0, 0]))),
            out.diagnostics,
        )
        assert l2 < 1e-10
        np.testing.assert_allclose(
            stress, np.broadcast_to([1, 0, 0, 0, 0, 0], stress.shape), atol=1e-9
        )
        assert out.diagnostics["relative_force_balance"] < 1e-10
        sample = out.to_physical_sample()
        ix = tuple(
            np.searchsorted(sample.state.coords[k].values, out.coords[:, i])
            for i, k in enumerate("xyz")
        )
        np.testing.assert_allclose(
            sample.state["u_x"].values[ix], np.asarray(out.displacement)[:, 0]
        )
        np.testing.assert_array_equal(sample.extras["mesh_connectivity"], out.cells)
        np.testing.assert_allclose(sample.extras["stress_voigt_quadrature"], stress)


@pytest.mark.skipif(importlib.util.find_spec("phi") is None, reason="optional PhiFlow runtime")
def test_phiflow_nontrivial_pressure_projection():
    import jax
    from phi import flow as p
    from phi.jax import JAX
    from phiml.backend import precision

    jax.config.update("jax_enable_x64", True)
    with JAX, precision(64):

        def initializer(x, y):
            return p.math.stack(
                [
                    p.math.sin(y) + 0.3 * p.math.sin(2 * x) * p.math.cos(2 * y),
                    -0.3 * p.math.cos(2 * x) * p.math.sin(2 * y),
                ],
                p.channel(vector="x,y"),
            )

        v = p.StaggeredGrid(
            initializer,
            p.extrapolation.PERIODIC,
            bounds=p.Box(x=(0, 2 * np.pi), y=(0, 2 * np.pi)),
            x=24,
            y=24,
        )
        adv = p.diffuse.explicit(p.advect.semi_lagrangian(v, v, 0.01), 0.05, 0.01)
        before = float(np.sqrt(np.mean(p.field.divergence(adv).values.numpy("x,y") ** 2)))
        projected, pressure = bridge.phiflow_periodic_step(v, 0.05, 0.01)
        after = float(np.sqrt(np.mean(p.field.divergence(projected).values.numpy("x,y") ** 2)))
        pmax = float(np.max(abs(pressure.values.numpy("x,y"))))
    assert before > 1e-4 and after < 1e-9 and pmax > 1e-5
    print("PhiFlow nonlinear native projection", before, after, pmax)
