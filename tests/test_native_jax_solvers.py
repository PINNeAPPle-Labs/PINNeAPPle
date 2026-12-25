"""Genuine optional native CPU tests for the reusable mathematical solvers."""

import gc
import hashlib
import json

import numpy as np
import pytest

from pinneapple_tools.compute_backends.jax_solvers import (
    LeastSquaresConfig,
    ODEConfig,
    RootConfig,
    export_nonlinear,
    export_ode,
    solve_least_squares,
    solve_ode,
    solve_root,
)

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
diffrax = pytest.importorskip("diffrax")
optimistix = pytest.importorskip("optimistix")
jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def clear_jax_compilation_cache():
    yield
    jax.clear_caches()
    gc.collect()


def exchange(t, y, args):
    del t
    derivative = args["k"] * y["a"]
    return {"a": -derivative, "b": derivative}


def test_native_pytree_adaptive_and_jit_gradient(tmp_path):
    ts = jnp.linspace(0.0, 2.0, 41)
    c = ODEConfig(rtol=1e-9, atol=1e-11, dt0=0.2, dense=True, max_steps=128)
    initial = {"a": jnp.array(1.0), "b": jnp.array(0.0)}

    def integrate(rate):
        return solve_ode(exchange, initial, {"k": rate}, t0=0.0, t1=2.0, save_times=ts, config=c)

    s = integrate(jnp.array(0.8))
    assert bool(s.result == diffrax.RESULTS.successful)
    assert int(s.stats["num_steps"]) > 0
    exact = np.exp(-0.8 * np.asarray(ts))
    np.testing.assert_allclose(s.ys["a"], exact, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(s.ys["a"] + s.ys["b"], 1.0, atol=1e-12)
    assert abs(float(s.evaluate(0.35)["a"]) - np.exp(-0.8 * 0.35)) < 1e-8
    end = jax.jit(lambda k: integrate(k).ys["a"][-1])
    assert abs(float(end(0.8)) - np.exp(-1.6)) < 1e-8
    assert abs(float(jax.grad(end)(jnp.array(0.8))) + 2 * np.exp(-1.6)) < 1e-7
    out, meta = export_ode(s, tmp_path / "ode.npz", config=c)
    m = json.loads(meta.read_text())
    assert m["backend"] == "diffrax"
    assert m["npz_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    with np.load(out, allow_pickle=False) as z:
        assert len(m["state_leaves"]) == 2
        np.testing.assert_array_equal(z["t"], np.asarray(ts))
    with pytest.raises(FileExistsError):
        export_ode(s, out, config=c)


@pytest.mark.parametrize("method", ["dopri5", "dopri8", "kvaerno5"])
def test_other_native_methods_and_stiff_decay(method):
    rate = 20.0 if method == "kvaerno5" else 0.7
    ts = jnp.linspace(0.0, 1.0, 11)
    c = ODEConfig(method=method, rtol=1e-8, atol=1e-10, max_steps=1024)
    s = solve_ode(
        lambda t, y, k: -k * y,
        jnp.array(1.0),
        jnp.array(rate),
        t0=0.0,
        t1=1.0,
        save_times=ts,
        config=c,
    )
    assert bool(s.result == diffrax.RESULTS.successful)
    np.testing.assert_allclose(s.ys, np.exp(-rate * np.asarray(ts)), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("adjoint", ["forward", "direct"])
def test_forward_jvp_and_batch(adjoint):
    ts = jnp.array([1.0])
    c = ODEConfig(adjoint=adjoint, rtol=1e-8, atol=1e-10, max_steps=64)

    def end(k):
        return solve_ode(
            lambda t, y, p: -p * y, jnp.array(1.0), k, t0=0.0, t1=1.0, save_times=ts, config=c
        ).ys[-1]

    primal, tangent = jax.jvp(end, (jnp.array(0.5),), (jnp.array(1.0),))
    np.testing.assert_allclose(primal, np.exp(-0.5), rtol=1e-7)
    np.testing.assert_allclose(tangent, -np.exp(-0.5), rtol=1e-6)
    rates = jnp.array([0.2, 0.8])
    np.testing.assert_allclose(jax.vmap(end)(rates), np.exp(-np.asarray(rates)), rtol=1e-7)


def test_invalid_time_and_native_failure_no_export(tmp_path):
    with pytest.raises(ValueError):
        ODEConfig(method="not_real")
    with pytest.raises(ValueError):
        solve_ode(lambda t, y, a: y, 1.0, t0=0.0, t1=1.0, save_times=jnp.zeros((2, 2)))
    c = ODEConfig(dt0=0.01, max_steps=1)
    s = solve_ode(
        lambda t, y, a: y,
        jnp.array(1.0),
        t0=0.0,
        t1=2.0,
        save_times=jnp.array([2.0]),
        config=c,
        throw=False,
    )
    assert not bool(s.result == diffrax.RESULTS.successful)
    with pytest.raises(ValueError, match="unsuccessful"):
        export_ode(s, tmp_path / "bad.npz")
    assert not (tmp_path / "bad.npz").exists()


@pytest.mark.parametrize("method", ["newton", "chord"])
def test_optimistix_root_pytree_and_implicit_gradient(method, tmp_path):
    def f(y, a):
        return {"x": y["x"] ** 2 - a["p"], "z": y["z"] + y["x"] - a["q"]}

    c = RootConfig(method=method, rtol=1e-9, atol=1e-11)
    initial = {"x": jnp.array(1.0), "z": jnp.array(0.0)}

    def solve(p):
        return solve_root(f, initial, {"p": p, "q": jnp.array(3.0)}, config=c)

    s = solve(jnp.array(2.0))
    assert bool(s.result == optimistix.RESULTS.successful)
    assert abs(float(s.value["x"]) - np.sqrt(2)) < 1e-8
    assert abs(float(s.value["z"]) - (3 - np.sqrt(2))) < 1e-8
    value = jax.jit(lambda p: solve(p).value["x"])
    assert abs(float(jax.grad(value)(jnp.array(2.0))) - 1 / (2 * np.sqrt(2))) < 1e-7
    residual = f(s.value, {"p": jnp.array(2.0), "q": jnp.array(3.0)})
    assert max(abs(float(v)) for v in residual.values()) < 1e-8
    _, m = export_nonlinear(s, tmp_path / "root.npz", kind="root", config=c, residual=residual)
    assert len(json.loads(m.read_text())["caller_evaluated_residual_leaves"]) == 2


@pytest.mark.parametrize("method", ["levenberg_marquardt", "gauss_newton"])
def test_optimistix_overdetermined_least_squares(method, tmp_path):
    x = jnp.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    design = jnp.column_stack((jnp.ones_like(x), x))
    targets = jnp.array([-0.8, 0.4, 0.9, 2.2, 2.8])
    c = LeastSquaresConfig(method=method, rtol=1e-9, atol=1e-11)

    def residual(y, args):
        return args["A"] @ y - args["b"]

    def solve(b):
        return solve_least_squares(residual, jnp.zeros(2), {"A": design, "b": b}, config=c)

    s = solve(targets)
    assert bool(s.result == optimistix.RESULTS.successful)
    exact = np.linalg.lstsq(np.asarray(design), np.asarray(targets), rcond=None)[0]
    np.testing.assert_allclose(s.value, exact, rtol=1e-8, atol=1e-9)
    res = residual(s.value, {"A": design, "b": targets})
    assert np.linalg.norm(np.asarray(res)) > 0
    np.testing.assert_allclose(design.T @ res, 0.0, atol=1e-8)
    deriv = jax.grad(lambda b: solve(b).value[0])(targets)
    np.testing.assert_allclose(deriv, np.linalg.pinv(np.asarray(design))[0], atol=1e-8)
    _, meta = export_nonlinear(
        s, tmp_path / "least.npz", kind="least_squares", config=c, residual=res
    )
    assert json.loads(meta.read_text())["kind"] == "least_squares"


def test_root_failure_rejected(tmp_path):
    c = RootConfig(max_steps=1, rtol=1e-12, atol=1e-14)
    s = solve_root(lambda x, a: x * x - a, jnp.array(1.0), jnp.array(100.0), config=c, throw=False)
    assert not bool(s.result == optimistix.RESULTS.successful)
    with pytest.raises(ValueError, match="unsuccessful"):
        export_nonlinear(s, tmp_path / "bad.npz", kind="root")
    assert not (tmp_path / "bad.npz").exists()


def test_optional_import_errors_no_fallback(monkeypatch):
    import builtins

    original = builtins.__import__

    def block(name, *args, **kwargs):
        if name in ("diffrax", "optimistix"):
            raise ImportError("simulated optional dependency absent")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.raises(ImportError, match="Native Diffrax adapter"):
        solve_ode(lambda t, y, a: y, 1.0, t0=0.0, t1=1.0, save_times=[1.0])
    with pytest.raises(ImportError, match="Native Optimistix adapter"):
        solve_root(lambda y, a: y, 1.0)
