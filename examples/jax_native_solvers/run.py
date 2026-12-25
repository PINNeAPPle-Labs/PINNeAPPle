"""Actual native CPU numerical evidence, abstract dimensionless problems only."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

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
from pinneapple_veriphysics.verify import Check, Report


def exchange(t, y, args):
    del t
    d = args["k"] * y["a"]
    return {"a": -d, "b": d}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    jax.config.update("jax_enable_x64", True)  # explicit example setting, not module state
    rows = []
    checks = []

    def gate(name, value, limit):
        checks.append(Check(name, "passed" if value <= limit else "failed", float(value), limit))

    t = jnp.linspace(0.0, 3.0, 61)
    y0 = {"a": jnp.array(1.0), "b": jnp.array(0.0)}
    k = jnp.array(0.8)
    independent = solve_ivp(
        lambda _, s: (-0.8 * s[0], 0.8 * s[0]),
        (0, 3),
        (1.0, 0.0),
        t_eval=np.asarray(t),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    if not independent.success:
        raise RuntimeError(independent.message)
    exact = np.exp(-0.8 * np.asarray(t))
    for i, tol in enumerate((1e-4, 1e-6, 1e-8)):
        c = ODEConfig(rtol=tol, atol=tol * 0.01, dt0=0.4, max_steps=1024)

        def integrate(rate, config=c):
            return solve_ode(exchange, y0, {"k": rate}, t0=0.0, t1=3.0, save_times=t, config=config)

        s = integrate(k)
        grad = float(jax.grad(lambda rate: integrate(rate).ys["a"][-1])(k))
        err = float(np.max(np.abs(np.asarray(s.ys["a"]) - exact)))
        independent_err = float(np.max(np.abs(np.asarray(s.ys["a"]) - independent.y[0])))
        mass = float(np.max(np.abs(np.asarray(s.ys["a"] + s.ys["b"]) - 1.0)))
        gradient_err = abs(grad + 3 * np.exp(-2.4))
        rows.append(
            {
                "method": "Tsit5",
                "rtol": tol,
                "absolute_error": err,
                "independent_dop853_error": independent_err,
                "invariant_error": mass,
                "gradient": grad,
                "gradient_error": gradient_err,
                "accepted": int(s.stats["num_accepted_steps"]),
                "rejected": int(s.stats["num_rejected_steps"]),
            }
        )
        gate(f"ode_{i}.analytic", err, 20 * tol)
        gate(f"ode_{i}.independent", independent_err, 20 * tol)
        gate(f"ode_{i}.mass", mass, 1e-12)
        gate(f"ode_{i}.gradient", gradient_err, 40 * tol)
        export_ode(s, out / f"ode_{i}.npz", config=c)
        jax.clear_caches()
        gc.collect()
    # Distinct stiff mathematical scalar control with actual implicit solver.
    stiff_cfg = ODEConfig(method="kvaerno5", rtol=1e-8, atol=1e-10, max_steps=1024)
    ts = jnp.linspace(0.0, 1.0, 41)
    stiff = solve_ode(
        lambda t, y, a: -a * y,
        jnp.array(1.0),
        jnp.array(20.0),
        t0=0.0,
        t1=1.0,
        save_times=ts,
        config=stiff_cfg,
    )
    ref = solve_ivp(
        lambda _, s: -20 * s,
        (0.0, 1.0),
        (1.0,),
        t_eval=np.asarray(ts),
        method="Radau",
        rtol=1e-12,
        atol=1e-14,
    )
    stiff_error = float(np.max(np.abs(np.asarray(stiff.ys) - ref.y[0])))
    gate("stiff.Radau_reference", stiff_error, 1e-7)
    export_ode(stiff, out / "stiff.npz", config=stiff_cfg)
    jax.clear_caches()
    gc.collect()

    def fn(y, a):
        return {"x": y["x"] ** 2 - a["p"], "z": y["z"] + y["x"] - a["q"]}

    rc = RootConfig(rtol=1e-9, atol=1e-11)
    initial = {"x": jnp.array(1.0), "z": jnp.array(0.0)}

    def root(p):
        return solve_root(fn, initial, {"p": p, "q": jnp.array(3.0)}, config=rc)

    r = root(jnp.array(2.0))
    rr = fn(r.value, {"p": jnp.array(2.0), "q": jnp.array(3.0)})
    root_error = max(
        abs(float(r.value["x"]) - np.sqrt(2)), abs(float(r.value["z"]) - (3 - np.sqrt(2)))
    )
    root_residual = max(abs(float(v)) for v in rr.values())
    root_gradient = float(jax.grad(lambda p: root(p).value["x"])(jnp.array(2.0)))
    root_ge = abs(root_gradient - 1 / (2 * np.sqrt(2)))
    gate("root.analytic", root_error, 1e-8)
    gate("root.residual", root_residual, 1e-8)
    gate("root.implicit_gradient", root_ge, 1e-8)
    export_nonlinear(r, out / "root.npz", kind="root", config=rc, residual=rr)
    jax.clear_caches()
    gc.collect()

    x = jnp.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    design = jnp.column_stack((jnp.ones_like(x), x))
    targets = jnp.array([-0.8, 0.4, 0.9, 2.2, 2.8])
    lc = LeastSquaresConfig(rtol=1e-9, atol=1e-11)

    def residual(theta, args):
        return args["A"] @ theta - args["b"]

    def fit(b):
        return solve_least_squares(residual, jnp.zeros(2), {"A": design, "b": b}, config=lc)

    ls = fit(targets)
    lv = residual(ls.value, {"A": design, "b": targets})
    analytic = np.linalg.lstsq(np.asarray(design), np.asarray(targets), rcond=None)[0]
    ls_error = float(np.max(np.abs(np.asarray(ls.value) - analytic)))
    gradient = np.asarray(jax.grad(lambda b: fit(b).value[0])(targets))
    grad_error = float(np.max(np.abs(gradient - np.linalg.pinv(np.asarray(design))[0])))
    normal_error = float(np.max(np.abs(np.asarray(design.T @ lv))))
    gate("least_squares.independent_lstsq", ls_error, 1e-8)
    gate("least_squares.normal_equation", normal_error, 1e-8)
    gate("least_squares.implicit_gradient", grad_error, 1e-8)
    export_nonlinear(ls, out / "least_squares.npz", kind="least_squares", config=lc, residual=lv)
    np.savez_compressed(
        out / "independent_references.npz",
        ode_t=np.asarray(t),
        ode_exact=exact,
        ode_dop853=independent.y.T,
        stiff_t=np.asarray(ts),
        stiff_radau=ref.y[0],
        ls_design=np.asarray(design),
        ls_targets=np.asarray(targets),
        ls_analytic=analytic,
        ls_gradient=gradient,
    )
    checks.append(
        Check(
            "experimental_qualification",
            "not applicable",
            detail="Mathematical numerical benchmarks only",
        )
    )
    checks.append(
        Check("trained_model", "not run", detail="Native numerical routines, no neural training")
    )
    report = {
        "status": "REJECT" if any(c.status == "failed" for c in checks) else "REVIEW",
        "scope": "Pure dimensionless mathematical numerical verification, not general physical approval",
        "ode": rows,
        "stiff_radau_error": stiff_error,
        "root": {
            "value": {k: float(v) for k, v in r.value.items()},
            "analytic_error": root_error,
            "residual": root_residual,
            "gradient": root_gradient,
            "gradient_error": root_ge,
        },
        "least_squares": {
            "value": np.asarray(ls.value).tolist(),
            "reference": analytic.tolist(),
            "reference_error": ls_error,
            "residual_norm": float(np.linalg.norm(np.asarray(lv))),
            "normal_equation_error": normal_error,
            "gradient_error": grad_error,
        },
        "devices": [str(d) for d in jax.devices()],
        "verification": Report("evaluation", checks).to_dict(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
