"""Two engines, one number: the same weights, the same points, the same residual -- and the difference measured (#3452).

The training backends of :mod:`pinneapple_neural.problem_backends` deliberately do *not* build the same network on
every engine (torch trains the registry's gated highway MLP, JAX a plain tanh stack), so "the two runs agree" is not
something a comparison of their losses can show: they are minimising on two different function spaces. What *can* be
shown, and is what this module does, is that the engines compute the same physics when handed the same network::

    import pinneapple as pp

    problem = pp.PhysicalProblem.from_preset("burgers_1d")
    report = problem.parity()                 # torch against jax, float64, seeded
    print(report.table())                     # per-term losses, per-parameter gradients, one relative difference each
    report.agrees                             # True when every number is within report.tolerance

How it is done
--------------
**One residual, two engines.** :func:`pinneapple_neural.problem_backends.make_residual` writes the PDE residual once,
against the engine interface of :mod:`pinneapple_neural.residual_engines`; the JAX engine differentiates with
``jax.jacfwd`` and the torch engine with ``torch.func.jacfwd``. This module evaluates *both* at one parameter tree,
initialised from one seed, on one set of collocation and condition points, and reports:

* ``total`` -- the value of the objective,
* ``terms`` -- its decomposition (the PDE residual and each condition's own term), because two engines can agree on a
  sum while disagreeing on what it is made of,
* ``gradients`` -- every parameter's gradient, one relative difference each, because agreement of a *loss* says
  nothing about the step Adam will take,
* ``prediction`` -- the forward field at the sampled points.

Float64 by default, on both engines: a tolerance of 1e-8 is a statement about the arithmetic, and float32 cannot
support a statement tighter than about 1e-5. The measured agreement on the benchmark cases is a few times 1e-16
relative -- round-off, on two different sets of transcendental kernels -- so the default tolerance of 1e-8 is two
orders looser than what was measured, and tight enough to catch a real difference.

What this is not
----------------
It is not a claim that a torch fit and a JAX fit produce the same weights, error or field: they do not, because the
training backends build different networks and draw different collocation points. Fit quality per engine is measured
against a closed form in ``benchmarks/cases/results.json`` and ``benchmarks/backend_parity.py``; this module measures
the part that must be identical -- the physics and its derivatives.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_neural.problem_backends import (
    JaxProblemBackend,
    _check_jax_buildable,
    _condition_batches,
    _jax_init_params,
    make_loss,
)
from pinneapple_neural.residual_engines import ENGINES, get_engine

__all__ = ["ParityReport", "parity"]

#: The reference engine. Torch is what the rest of the library trains on, so it is the number JAX is compared *to*;
#: flipping the two would produce the same differences with the sign swapped, and a report that did not say which is
#: which would be unreadable.
REFERENCE_ENGINE = "torch"
#: The engine under test, the one this module exists to hold against the reference.
COMPARED_ENGINE = "jax"


def _relative_difference(reference: Any, compared: Any) -> tuple[float, float]:
    """``(max absolute, max relative)`` difference of two arrays; the denominator is the larger magnitude."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(compared, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: reference {a.shape} against compared {b.shape}")
    absolute = float(np.max(np.abs(a - b))) if a.size else 0.0
    scale = float(max(np.max(np.abs(a)) if a.size else 0.0, np.max(np.abs(b)) if b.size else 0.0, 1e-300))
    return absolute, absolute / scale


@dataclass(frozen=True)
class ParityReport:
    """What two engines disagree about on one problem at one parameter tree (see :func:`parity`)."""

    problem: str
    reference: str
    compared: str
    dtype: str
    n_points: int
    n_condition_points: int
    hidden_dim: int
    n_layers: int
    n_fourier: int
    tolerance: float
    #: ``{"reference": value, "compared": value, "absolute_difference": ..., "relative_difference": ...}``
    total: dict[str, float] = field(default_factory=dict)
    #: the same block per loss term (``pde`` and one per condition)
    terms: dict[str, dict[str, float]] = field(default_factory=dict)
    #: the same block per parameter leaf (``layer0_w``, ...)
    gradients: dict[str, dict[str, float]] = field(default_factory=dict)
    #: the same block for the forward field at the sampled points
    prediction: dict[str, float] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)

    # -- the verdict ----------------------------------------------------------------------------------------
    @property
    def max_relative_difference(self) -> float:
        """The worst relative difference over the total, the terms, the gradients and the prediction."""
        blocks = [self.total, self.prediction, *self.terms.values(), *self.gradients.values()]
        return max((float(b.get("relative_difference", 0.0)) for b in blocks), default=0.0)

    @property
    def agrees(self) -> bool:
        """Every number within :attr:`tolerance` -- the one line a caller should branch on."""
        return self.max_relative_difference <= self.tolerance

    def worst(self, n: int = 3) -> list[tuple[str, float]]:
        """The ``n`` quantities that differ most, as ``(name, relative_difference)``, largest first."""
        rows = [("total", float(self.total.get("relative_difference", 0.0))),
                ("prediction", float(self.prediction.get("relative_difference", 0.0)))]
        rows += [(f"term:{k}", float(v.get("relative_difference", 0.0))) for k, v in self.terms.items()]
        rows += [(f"grad:{k}", float(v.get("relative_difference", 0.0))) for k, v in self.gradients.items()]
        return sorted(rows, key=lambda r: r[1], reverse=True)[:n]

    # -- the shapes a caller consumes -----------------------------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        """A JSON-able record: the verdict, the configuration, and the four blocks."""
        return {"schema": "pinneapple.backend_parity/1",
                "problem": self.problem, "reference": self.reference, "compared": self.compared,
                "dtype": self.dtype, "n_points": self.n_points, "n_condition_points": self.n_condition_points,
                "hidden_dim": self.hidden_dim, "n_layers": self.n_layers, "n_fourier": self.n_fourier,
                "tolerance": self.tolerance, "max_relative_difference": self.max_relative_difference,
                "agrees": bool(self.agrees), "total": dict(self.total),
                "terms": {k: dict(v) for k, v in self.terms.items()},
                "gradients": {k: dict(v) for k, v in self.gradients.items()},
                "prediction": dict(self.prediction), "versions": dict(self.versions)}

    def table(self) -> str:
        """A markdown table of the comparison, ready to paste into a report."""
        head = (f"| quantity | {self.reference} | {self.compared} | absolute | relative |\n"
                f"|---|---|---|---|---|")
        rows = [("total", self.total), ("prediction", self.prediction)]
        rows += [(f"term: {k}", v) for k, v in self.terms.items()]
        rows += [(f"grad: {k}", v) for k, v in self.gradients.items()]
        body = "\n".join(f"| {name} | {b['reference']:.6e} | {b['compared']:.6e} | "
                         f"{b['absolute_difference']:.3e} | {b['relative_difference']:.3e} |"
                         for name, b in rows)
        verdict = (f"**{'AGREES' if self.agrees else 'DIFFERS'}**: worst relative difference "
                   f"{self.max_relative_difference:.3e} against a tolerance of {self.tolerance:.1e} "
                   f"({self.problem}, {self.reference} as the reference, {self.compared} under test, {self.dtype}, "
                   f"{self.n_points} collocation points, seed-derived parameter tree)")
        return f"{verdict}\n\n{head}\n{body}"

    def __str__(self) -> str:
        return (f"<ParityReport {self.problem} {self.reference}={self.total.get('reference', float('nan')):.6g} "
                f"{self.compared}={self.total.get('compared', float('nan')):.6g} "
                f"worst={self.max_relative_difference:.2e} {'AGREES' if self.agrees else 'DIFFERS'}>")


def _versions(engines: Sequence[str]) -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for engine in engines:
        try:
            out[engine] = version(engine)
        except PackageNotFoundError:                              # pragma: no cover - a source install
            out[engine] = ""
    return out


def _scalar_block(reference: float, compared: float) -> dict[str, float]:
    absolute, relative = _relative_difference(np.asarray([reference]), np.asarray([compared]))
    return {"reference": float(reference), "compared": float(compared),
            "absolute_difference": absolute, "relative_difference": relative}


def _array_block(reference: Any, compared: Any) -> dict[str, float]:
    """For an array: the ``reference``/``compared`` columns are the larger magnitude of each side."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(compared, dtype=np.float64)
    absolute, relative = _relative_difference(a, b)
    return {"reference": float(np.max(np.abs(a))) if a.size else 0.0,
            "compared": float(np.max(np.abs(b))) if b.size else 0.0,
            "absolute_difference": absolute, "relative_difference": relative}


def parity(problem: Any, *, reference: str = REFERENCE_ENGINE, other: str = COMPARED_ENGINE, seed: int = 0,
           n_points: int = 64, n_condition_points: int = 64, hidden_dim: int = 32, n_layers: int = 3,
           n_fourier: int = 32, sigma: float = 0.5, tolerance: float = 1e-8,
           engines: Mapping[str, Any] | None = None) -> ParityReport:
    """Evaluate ``problem``'s objective and its gradient on two engines at one parameter tree, and compare.

    ``reference`` is the engine held as the truth (torch by default, because it is the engine the rest of the library
    trains on) and ``other`` the one under test (jax). ``n_points`` collocation points and ``n_condition_points`` per
    condition are drawn once, from ``seed``, and used for both engines: a comparison on two different point sets would
    measure Monte Carlo noise, not arithmetic.

    Refusals, before any number is computed:

    * a backend package that is not installed -- :class:`ImportError` naming it (``pip install jax``);
    * a problem with no PDE, no box, or no fields -- :class:`~pinneapple_neural.problem_backends.UnsupportedProblem`;
    * a PDE kind or a condition the residual here does not build -- the same class, listing what it does build.

    ``engines`` overrides the engine objects (used by the tests to pass a deliberately different implementation).
    """
    from pinneapple_neural.problem_backends import _installed

    names = (str(reference).strip().lower(), str(other).strip().lower())
    for name in names:
        if name not in ENGINES:
            raise KeyError(f"unknown engine {name!r}; registered: {sorted(ENGINES)}")
    if names[0] == names[1]:
        raise ValueError(f"reference and other are both {names[0]!r}: there is nothing to compare")
    for name in names:                                   # a comparison needs both engines, and says which is missing
        ok, detail = _installed(name)
        if not ok:
            raise ImportError(f"parity needs both engines: {detail}")

    import jax

    JaxProblemBackend(problem)._check_problem()          # no PDE, no box, no fields: refused with the reason
    _check_jax_buildable(problem, "parity")              # a kind or condition the residual here does not build

    objects = dict(engines or {})
    ref_engine = objects.get(names[0]) or get_engine(names[0])
    oth_engine = objects.get(names[1]) or get_engine(names[1])

    rng = np.random.default_rng(int(seed))
    tree = _jax_init_params(jax.random.PRNGKey(int(seed)), in_dim=len(problem.coords),
                            out_dim=len(problem.fields), width=int(hidden_dim), depth=int(n_layers),
                            n_fourier=int(n_fourier), sigma=float(sigma), dtype=jax.numpy.float64)
    tree = {str(k): np.asarray(v) for k, v in tree.items()}      # one parameter tree, in numpy, for both engines

    lo = np.array([problem.domain_bounds[c][0] for c in problem.coords], dtype=np.float64)
    hi = np.array([problem.domain_bounds[c][1] for c in problem.coords], dtype=np.float64)
    x_col = lo + (hi - lo) * rng.random((int(n_points), len(lo)))
    batches = _condition_batches(problem, n=int(n_condition_points), rng=rng)

    out: dict[str, tuple[float, dict[str, float], dict[str, np.ndarray], np.ndarray]] = {}
    for name, engine in ((names[0], ref_engine), (names[1], oth_engine)):
        params = engine.params_from_numpy(tree)
        loss_fn = make_loss(problem, engine, batches, dtype=None)   # dtype=None: the engine's own (float64)
        total, terms, grads = engine.value_and_grad(loss_fn, params, engine.asarray(x_col))
        field = np.asarray(engine.to_numpy(engine.forward(params, engine.asarray(x_col))), dtype=np.float64)
        out[name] = (total, terms, grads, field)

    ref_total, ref_terms, ref_grads, ref_field = out[names[0]]
    oth_total, oth_terms, oth_grads, oth_field = out[names[1]]

    return ParityReport(
        problem=str(getattr(problem, "name", "") or "problem"),
        reference=names[0], compared=names[1], dtype="float64",
        n_points=int(n_points), n_condition_points=int(n_condition_points), hidden_dim=int(hidden_dim),
        n_layers=int(n_layers), n_fourier=int(n_fourier), tolerance=float(tolerance),
        total=_scalar_block(ref_total, oth_total),
        terms={str(k): _scalar_block(float(ref_terms[k]), float(oth_terms.get(k, float("nan"))))
               for k in ref_terms},
        gradients={str(k): _array_block(v, oth_grads[str(k)]) for k, v in ref_grads.items()},
        prediction=_array_block(ref_field, oth_field),
        versions=_versions(names),
    )
