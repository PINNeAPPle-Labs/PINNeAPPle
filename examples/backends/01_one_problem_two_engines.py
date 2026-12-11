"""One problem, two engines: the same physics in PyTorch and JAX, and the evidence that it is the same.

This example is about the *training backends*: ``problem.backend("pytorch")`` and ``problem.backend("jax")`` fit the
same :class:`~pinneapple_physics.physical_problem.PhysicalProblem` on different engines. Three things are shown, and
the order matters because each answers a question the previous one cannot:

1. **Parity** -- ``problem.parity()`` hands *one* network (one seed, one parameter tree) to both engines and compares
   every loss term, every parameter gradient and the forward field. That is the only claim that can be exact: it
   measures arithmetic, and it should agree at round-off (float64).
2. **Fit quality** -- each engine as it ships, trained at the same budget and scored against the case's closed form,
   inside the training window and outside it. The engines build *different* networks (torch trains the registry's
   gated highway MLP, JAX a tanh stack), so this compares engines, not two implementations of one model.
3. **The artifact door** -- both runs save to their own format (``.pt``, ``.npz``) and reload through the same
   ``pinneapple_neural.model_provider.load``, because a backend is a way to train and not a way to get locked in.

    python examples/backends/01_one_problem_two_engines.py                 # the demo budget (about a minute)
    python examples/backends/01_one_problem_two_engines.py --epochs 300    # the benchmark protocol's budget

Needs JAX for steps 1 and 2 -- ``pip install jax`` -- and says so instead of failing if it is absent. Torch is a hard
dependency of the library and is assumed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pinneapple_neural.model_provider import load
from pinneapple_neural.problem_backends import available_backends
from pinneapple_tools.benchmark_suite.cases import get_case

OUT = Path(__file__).resolve().parent / "_out"


def _score(pred: np.ndarray, exact: np.ndarray, in_domain: np.ndarray) -> dict:
    """Relative L2 inside the training window and outside it -- the second number is the one a user cares about."""
    out = {}
    for where, mask in (("in_domain", in_domain), ("extrapolation", ~in_domain)):
        err = pred[mask] - exact[mask]
        denom = np.linalg.norm(exact[mask]) or 1.0
        out[where] = float(np.linalg.norm(err) / denom)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=60, help="training budget per engine (300 is the protocol's)")
    ap.add_argument("--n-collocation", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    case = get_case("02")
    problem, X, exact = case.build()
    exact = np.asarray(exact)
    in_domain = X[:, list(problem.coords).index(case.split_coord)] <= case.split_at
    print(f"case {case.id} {case.name}: {problem.pde.kind} on {problem.coords}, {len(problem.conditions)} "
          f"conditions, scored on the closed form ({len(X)} points, {int(in_domain.sum())} in the window)")

    engines = {name: block["available"] for name, block in available_backends().items()}
    print("engines here:", ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in engines.items()))

    # 1. the same network on both engines: parity, not training ---------------------------------------------------
    parity_record = {}
    if engines["jax"]:
        report = problem.parity(n_points=64)
        parity_record = report.as_dict()
        print("\n1. parity (one parameter tree, float64):")
        print("   worst relative difference over loss terms, gradients and the field: "
              f"{report.max_relative_difference:.3e} -> {'AGREES' if report.agrees else 'DIFFERS'}")
        worst = ", ".join(f"{name} {value:.1e}" for name, value in report.worst(3))
        print(f"   largest differences: {worst}")
        (OUT / "parity.json").write_text(json.dumps(parity_record, indent=1) + "\n", encoding="utf-8")
        (OUT / "parity.md").write_text(report.table() + "\n", encoding="utf-8")
    else:
        print(f"\n1. parity skipped: {available_backends()['jax']['detail']}")

    # 2. each engine trained at the same budget, scored against the closed form -----------------------------------
    print(f"\n2. trained fits at {args.epochs} epochs, seed {args.seed}:")
    rows, trained = {}, {}
    for name in ("pytorch", "jax"):
        if not engines[name]:
            print(f"   {name}: skipped ({available_backends()[name]['detail']})")
            continue
        backend = problem.backend(name)
        fit = backend.fit(epochs=int(args.epochs), n_collocation=int(args.n_collocation), seed=int(args.seed))
        scores = _score(backend.predict_numpy(X), exact, in_domain)
        rows[name] = {"seconds": fit.seconds, "seconds_per_epoch": fit.seconds / max(fit.epochs, 1),
                      "n_parameters": fit.n_params, **scores}
        trained[name] = backend
        print(f"   {name:8s} in-domain rel. L2 {scores['in_domain']:.3f}  extrapolation {scores['extrapolation']:.3f}"
              f"  {fit.seconds:.1f} s ({fit.seconds / max(fit.epochs, 1) * 1e3:.0f} ms/epoch), "
              f"{fit.n_params} parameters")

    # 3. two formats, one door ------------------------------------------------------------------------------------
    print("\n3. artifacts:")
    for name, suffix in (("pytorch", ".pt"), ("jax", ".npz")):
        if name not in trained:
            continue
        path = trained[name].save(OUT / f"heat_2d{suffix}")
        print(f"   {name:8s} wrote {path.name} ({path.stat().st_size / 1024:.0f} KiB)")
    if "jax" in trained:
        loaded = load(OUT / "heat_2d.npz")
        print(f"   reloaded the jax artifact through model_provider.load -> {type(loaded).__name__}")

    (OUT / "engines.json").write_text(json.dumps(
        {"case": case.id, "epochs": args.epochs, "seed": args.seed, "engines": rows, "parity": parity_record},
        indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}/engines.json, parity.json, parity.md and the two artifacts")
    print("What this does not show: that a JAX run reproduces a torch run's weights or error. The two backends "
          "build different networks; parity is the only place the same function is compared.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
