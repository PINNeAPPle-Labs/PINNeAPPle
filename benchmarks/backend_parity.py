"""The JAX engine timed and checked against PyTorch on the benchmark cases (see `docs/guides/backends.md`).

Three measurements, and they answer three different questions. Keeping them apart is the point of the file: a
speedup number without the parity number next to it says nothing about whether the fast engine computed the same
thing.

1. **parity** -- one parameter tree, one set of points, float64: the same residual evaluated by ``jax.jacfwd`` and by
   ``torch.func.jacfwd``. Reported as the worst relative difference over every loss term, every parameter gradient
   and the forward field (:mod:`pinneapple_neural.backend_parity`). This is the claim that can be *exactly* right.
2. **accuracy** -- each engine as it ships, trained at the protocol's budget and scored against the case's closed
   form, in the training window and outside it. The two engines do not build the same network (torch trains the
   registry's gated highway MLP, JAX a tanh stack), so this compares *engines*, not two implementations of one model.
3. **cost** -- steady-state seconds per epoch, JAX compiled (``jit=True``), JAX eager (``jit=False``) and torch, timed
   back to back and alternating so a busy host does not hand one engine a quiet machine and the other a noisy one.
   The one-off compilation cost of the first call is timed and reported separately, because a 300-epoch run amortises
   it and a 20-epoch run does not.

    python -m benchmarks.backend_parity                          # every case, protocol budget, seed 0
    python -m benchmarks.backend_parity --cases 02 --epochs 100 --reps 3

Writes ``benchmarks/_out/backend_parity.{json,md}``. A machine without JAX still produces a report: the JAX rows say
why they are missing instead of quietly leaving the averages to torch.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(__file__).resolve().parent / "_out"
SCHEMA = "pinneapple.backend_benchmark/1"


def _versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine()}
    for name in ("torch", "jax", "jaxlib", "numpy"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = ""
    return out


def _accuracy(engine, problem, X: np.ndarray, exact: np.ndarray, split_coord: str, split_at: float,
              budget: dict[str, float], seed: int, *, jit: bool = True) -> dict[str, Any]:
    """Train one engine at ``budget`` and score it against the closed form, inside and outside the window."""
    from pinneapple_tools.benchmark_suite.cases import _score

    train = problem.backend(engine)
    options = dict(budget, seed=int(seed))
    if engine == "jax":
        options["jit"] = bool(jit)
    report = train.fit(**options)
    pred = train.predict_numpy(X)
    in_domain = X[:, list(problem.coords).index(split_coord)] <= split_at
    scores = _score(pred, exact, in_domain)
    return {"seconds": float(report.seconds), "seconds_per_epoch": float(report.seconds) / max(int(report.epochs), 1),
            "epochs": int(report.epochs), "n_parameters": int(report.n_params), "notes": report.notes,
            **{f"{where}_{metric}": float(block[metric])
               for where, block in scores.items() for metric in ("relative_l2", "rmse")}}


def _timed(calls: dict[str, Any], reps: int) -> dict[str, Any]:
    """Time the engines back to back, alternating which goes first, and report the median of each.

    Running each engine in its own block was the first version: on a machine that is also doing something else it
    handed one engine a quiet host and the other a busy one, and the speedup disagreed with itself between runs by
    tens of percent. Alternating pairs every measurement with one taken in the same machine state, and the ratio of
    a pair is the number that survives a noisy host.
    """
    names = list(calls)
    samples: dict[str, list[float]] = {name: [] for name in names}
    for rep in range(max(int(reps), 1)):
        order = names if rep % 2 == 0 else list(reversed(names))
        for name in order:
            start = time.perf_counter()
            calls[name]()
            samples[name].append(time.perf_counter() - start)
    out: dict[str, Any] = {name: {"median_seconds": float(statistics.median(v)),
                                  "min_seconds": float(min(v)), "samples": [float(s) for s in v]}
                           for name, v in samples.items()}
    fastest = min(out, key=lambda k: out[k]["median_seconds"])
    for name in out:                                        # a speedup with the baseline named, never a bare ratio
        out[name]["times_slower_than_" + fastest] = (float(out[name]["median_seconds"] / out[fastest]["median_seconds"])
                                                     if out[fastest]["median_seconds"] > 0 else 0.0)
    out["fastest"] = fastest
    return out


def _cost(problem, budget: dict[str, float], seed: int, epochs: int, reps: int) -> dict[str, Any]:
    """Steady-state cost of the three paths at the same number of epochs, plus the one-off compile of the jit path."""
    from pinneapple_neural.problem_backends import available_backends

    out: dict[str, Any] = {}
    calls: dict[str, Any] = {}
    warmup: dict[str, Any] = {}

    def torch_run(epochs_=epochs):
        return lambda: problem.backend("pytorch").fit(**dict(budget, epochs=epochs_, seed=seed))

    calls["torch"] = torch_run()
    if available_backends()["jax"]["available"]:
        # a one-epoch fit compiles the step function; a later fit with the same shapes hits JAX's cache, which is
        # what makes the timed runs steady state instead of "compile time plus a bit of training"
        start = time.perf_counter()
        problem.backend("jax").fit(**dict(budget, epochs=1, seed=seed, jit=True))
        warmup["jax_jit_first_call_seconds"] = time.perf_counter() - start
        calls["jax_jit"] = lambda: problem.backend("jax").fit(**dict(budget, epochs=epochs, seed=seed, jit=True))
        calls["jax_eager"] = lambda: problem.backend("jax").fit(**dict(budget, epochs=epochs, seed=seed, jit=False))
    else:
        out["jax_unavailable"] = available_backends()["jax"]["detail"]

    timed = _timed(calls, reps)
    fastest = timed.pop("fastest")
    per_epoch = {name: block["median_seconds"] / max(epochs, 1) for name, block in timed.items()}
    out.update({name: {**block, "seconds_per_epoch": per_epoch[name]} for name, block in timed.items()})
    out["fastest"] = fastest
    out["epochs_timed"] = int(epochs)
    out.update(warmup)
    return out


def run(cases: list[str], *, epochs: int, reps: int, seed: int, n_points: int) -> dict[str, Any]:
    from pinneapple_neural.problem_backends import available_backends
    from pinneapple_tools.benchmark_suite.cases import PROTOCOL, get_case

    budget = {"n_collocation": int(PROTOCOL["budget"]["n_collocation"]),
              "hidden_dim": int(PROTOCOL["budget"]["hidden_dim"]), "n_layers": int(PROTOCOL["budget"]["n_layers"])}
    report: dict[str, Any] = {"schema": SCHEMA, "versions": _versions(), "seed": int(seed),
                              "protocol_budget": {**budget, "epochs": int(PROTOCOL["budget"]["epochs"])},
                              "backends": available_backends(), "cases": []}

    for case_id in cases:
        case = get_case(case_id)
        problem, X, exact = case.build()
        exact = np.asarray(exact)
        row: dict[str, Any] = {"id": case.id, "name": case.name, "pde": case.pde,
                               "coords": list(problem.coords), "conditions": [c.kind for c in problem.conditions]}

        # 1. the same physics on both engines (float64, one parameter tree)
        try:
            parity = problem.parity(n_points=int(n_points))
            row["parity"] = {**parity.as_dict(), "table": parity.table()}
        except Exception as exc:                              # noqa: BLE001 - a refused case is a reported row
            row["parity"] = {"error": f"{type(exc).__name__}: {exc}"}

        # 2. each engine as it ships, at the protocol budget
        row["accuracy"] = {}
        for engine in ("pytorch", "jax"):
            if not available_backends()[engine]["available"]:
                row["accuracy"][engine] = {"skipped": available_backends()[engine]["detail"]}
                continue
            try:
                row["accuracy"][engine] = _accuracy(engine, problem, X, exact, case.split_coord, case.split_at,
                                                    budget, seed)
            except Exception as exc:                          # noqa: BLE001
                row["accuracy"][engine] = {"error": f"{type(exc).__name__}: {exc}"}

        # 3. what the compilation is worth, at the same number of epochs
        row["cost"] = _cost(problem, budget, seed, epochs=epochs, reps=reps)
        report["cases"].append(row)
        print(f"case {case.id} ({case.name}) done", file=sys.stderr)
    return report


def _fmt(value: Any, digits: int = 3) -> str:
    if isinstance(value, float):
        if value != 0 and (abs(value) < 1e-3 or abs(value) > 1e4):
            return f"{value:.{digits - 1}e}"
        return f"{value:.{digits}f}"
    return str(value)


def markdown(report: dict[str, Any]) -> str:
    v = report["versions"]
    lines = ["# JAX against PyTorch: parity, accuracy and cost", "",
             f"Python {v['python']} on {v['platform']} ({v['machine']}); torch {v['torch'] or 'absent'}, "
             f"jax {v['jax'] or 'absent'} (jaxlib {v['jaxlib'] or 'absent'}), numpy {v['numpy']}. "
             f"Budget: {report['protocol_budget']}, seed {report['seed']}.", ""]

    lines += ["## 1. Parity: the same network on both engines (float64)", "",
              "One parameter tree, one set of collocation and condition points, one residual written once. A number "
              "here is a claim about arithmetic, not about training: it should be at round-off.", ""]
    lines += ["| case | worst relative difference | tolerance | verdict |", "|---|---|---|---|"]
    for row in report["cases"]:
        p = row["parity"]
        if "error" in p:
            lines.append(f"| {row['id']} {row['name']} | -- | -- | refused: {p['error'][:80]} |")
        else:
            lines.append(f"| {row['id']} {row['name']} | {_fmt(p['max_relative_difference'])} | "
                         f"{_fmt(p['tolerance'])} | {'AGREES' if p['agrees'] else 'DIFFERS'} |")

    lines += ["", "## 2. Accuracy at the protocol budget, against the closed form", "",
              "Each engine as it ships (torch trains the registry MLP, JAX a tanh stack), one seed. In-domain is the "
              "training window; extrapolation is outside it, and is the number that matters to a user.", "",
              "| case | engine | in-domain rel. L2 | extrapolation rel. L2 | s/epoch | parameters |",
              "|---|---|---|---|---|---|"]
    for row in report["cases"]:
        for engine, block in row["accuracy"].items():
            if "error" in block or "skipped" in block:
                reason = block.get("error", block.get("skipped", ""))
                lines.append(f"| {row['id']} | {engine} | -- | -- | -- | {reason[:60]} |")
            else:
                lines.append(f"| {row['id']} | {engine} | {_fmt(block['in_domain_relative_l2'])} | "
                             f"{_fmt(block['extrapolation_relative_l2'])} | {_fmt(block['seconds_per_epoch'])} | "
                             f"{block['n_parameters']} |")

    lines += ["", "## 3. Cost at equal epochs, alternating measurements", "",
              "Seconds per epoch, steady state. `first call` is what the JAX compilation costs once; it is amortised "
              "over a long run and not over a short one.", "",
              "| case | path | s/epoch | × slower than the fastest |", "|---|---|---|---|"]
    for row in report["cases"]:
        cost = row["cost"]
        fastest = cost.get("fastest", "")
        for path in ("torch", "jax_jit", "jax_eager"):
            if path not in cost:
                continue
            block = cost[path]
            lines.append(f"| {row['id']} | {path} | {_fmt(block['seconds_per_epoch'], 4)} | "
                         f"{_fmt(block.get('times_slower_than_' + fastest, 0.0), 2)} |")
        if "jax_jit_first_call_seconds" in cost:
            lines.append(f"| {row['id']} | jax first call (compile) | "
                         f"{_fmt(cost['jax_jit_first_call_seconds'], 4)} s total | -- |")
        if "jax_unavailable" in cost:
            lines.append(f"| {row['id']} | jax | -- | {cost['jax_unavailable'][:60]} |")

    lines += ["", "## What these numbers do not say", "",
              "* The accuracy rows compare **engines**, not implementations: the two backends build different "
              "networks, so a gap there is architecture plus optimiser, and the parity table is the only place where "
              "the two compute the same function.",
              "* Timings are this machine's. They are published with the versions and the budget so that a reader can "
              "tell a slow host from a slow engine; no row claims a number for another machine.",
              "* One seed. The published multi-seed numbers are in `benchmarks/cases/results.json` and "
              "`docs/benchmark_cases.md`, at the protocol's three seeds; this file exists to compare engines, and a "
              "variance study across engines is a different (longer) run.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", default=["01", "02", "03"], help="benchmark case ids")
    parser.add_argument("--epochs", type=int, default=120, help="epochs per timed run (steady state)")
    parser.add_argument("--reps", type=int, default=3, help="interleaved repetitions per timed path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-points", type=int, default=64, help="collocation points in the parity check")
    parser.add_argument("--out", default=str(OUT), help="directory for the .json and .md report")
    args = parser.parse_args(argv)

    report = run(list(args.cases), epochs=int(args.epochs), reps=int(args.reps), seed=int(args.seed),
                 n_points=int(args.n_points))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "backend_parity.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "backend_parity.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
