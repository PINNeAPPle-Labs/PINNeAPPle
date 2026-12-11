"""Does the physics constraint change how uncertain a network is? A benchmark of seven estimators, measured.

What is compared
----------------
Seven ways of getting a predictive interval out of a physics-informed network, on the **same trained model**, on
**the same calibration split** and on **the same held-out test points**, so the numbers are comparable:

==============================  ========  ==============================================================
method                          retrains  what it needs
==============================  ========  ==============================================================
``laplace_last_layer``          no        one pass over the calibration split + an ``(h+1)`` inverse
``laplace_diagonal``            no        one backward pass per calibration point, one per test point
``laplace_kron``                no        KFAC: the same pass count, a Kronecker block per affine layer instead of
                                          a diagonal
``mc_dropout``                  no        ``n`` stochastic forward passes (the network is trained *with*
                                          dropout, so this is MC dropout proper, not a post-hoc hook)
``conformal``                   no        absolute residuals on the calibration split (constant width)
``conformal_residual``          no        the PDE residual as the local scale, conformally calibrated
``conformal_constraint``        no        the same scale, told where the constraint is: ``|u - g|`` where a datum
                                          is imposed, and the ansatz factor where a hard model takes over
``conformal_regions``           no        Mondrian conformal: one quantile for the interior and one for the boundary
``ensemble_3`` / ``ensemble_5`` yes       3 or 5 independently trained members -- the cost axis
==============================  ========  ==============================================================

The constraint axis is ``soft`` (the boundary condition is a penalty in the loss) against ``hard`` (a
distance-function ansatz makes the boundary condition exact at every evaluation,
:class:`pinneapple_physics.symbolic_pde.bc.HardBC`). Everything else -- architecture, optimiser, epochs,
collocation points, seed -- is identical between the two.

What is measured
----------------
* **cost**: training seconds the method needs (a post-hoc estimator is charged the one model it uses; an ensemble
  is charged every member), extra models trained, the estimator's own fit time, and the latency of producing a mean
  and a width for 1000 points;
* **coverage**: the fraction of held-out exact values inside the method's own 90 % interval, with a Wilson interval,
  and the same on the *boundary* points alone;
* **calibration**: ECE and Gaussian NLL, using each method's interval converted to a Gaussian-equivalent standard
  deviation (``half_width / z_90``) so that a constant-width conformal interval is not penalised for not being
  Gaussian -- only for being wrong;
* **physics**: the PDE residual and the boundary-condition violation of the *prediction*, and
  ``boundary_width_ratio`` -- the mean interval width on the boundary divided by the mean width in the interior.
  A hard constraint makes the boundary value exact, so an estimator that respects the constraint must shrink its
  width there; a ratio near 1 says the interval ignores the constraint the model is built on.

The truth is a manufactured solution, so "coverage" is measured against the exact answer rather than against a
reference solver that would carry its own error. That is the point of the two manufactured cases below.

Usage
-----
>>> from pinneapple_analysis.uncertainty.constrained_benchmark import run_benchmark
>>> result = run_benchmark(case="poisson_1d_lift", epochs=400, methods=("conformal", "laplace_last_layer"))
>>> print(result.to_table())                                                  # doctest: +SKIP
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.uncertainty.conformal import conformal_quantile
from pinneapple_analysis.uncertainty.tolerance import wilson_interval

DEFAULT_METHODS = ("laplace_last_layer", "laplace_diagonal", "laplace_kron", "mc_dropout", "conformal",
                   "conformal_residual",
                   "conformal_constraint", "conformal_regions", "ensemble_3", "ensemble_5")

METHOD_LABELS = {
    "laplace_last_layer": "Laplace (last layer)",
    "laplace_diagonal": "Laplace (diagonal, all)",
    "laplace_kron": "Laplace (KFAC)",
    "mc_dropout": "MC dropout",
    "conformal": "split conformal",
    "conformal_residual": "conformal on residual",
    "conformal_constraint": "conformal on residual + constraint",
    "conformal_regions": "conformal by region",
    "ensemble_3": "ensemble of 3",
    "ensemble_5": "ensemble of 5",
}


def _z90() -> float:
    from scipy.stats import norm
    return float(norm.ppf(0.95))


# --------------------------------------------------------------------------- manufactured cases
@dataclass(frozen=True)
class ManufacturedCase:
    """A PDE whose solution is known in closed form, so coverage is measured against the exact answer.

    ``exact`` and ``source`` are NumPy: they are evaluated, never differentiated. ``distance`` and ``lift`` build the
    hard-constraint ansatz ``u = distance(x) * net(x) + lift(x)`` -- ``distance`` vanishes on the boundary (exactly
    where the Dirichlet data are imposed) and ``lift`` reproduces the boundary values -- and they must be written in
    operations that work on **both** NumPy arrays and torch tensors, keeping the tensor's graph.

    That second requirement is not a style note. The PDE residual differentiates the ansatz twice in ``x``:

        u'' = a'' net + 2 a' net' + a net'',

    so a distance function that has been round-tripped through ``.detach().numpy()`` -- which is what the benchmark
    did first -- silently drops the two terms that carry ``a'`` and ``a''``, and the network is then trained on
    ``a net''``, a different equation from the one the benchmark scores it against. The symptom was a hard-constrained
    model stuck at a relative error of 0.3-0.4 no matter how long it trained.
    """
    name: str
    coords: tuple[str, ...]
    bounds: dict[str, tuple[float, float]]
    exact: Callable[[np.ndarray], np.ndarray]
    source: Callable[[np.ndarray, Any], np.ndarray]
    distance: Callable[[np.ndarray], np.ndarray]
    lift: Callable[[np.ndarray], np.ndarray]
    description: str = ""
    #: Optional geometry beyond a box: a predicate that says which points are in the domain, and a sampler of its
    #: boundary. Without them the domain is ``bounds`` and its boundary the faces of that box.
    inside: Callable[[np.ndarray], Any] | None = None
    boundary_sampler: Callable[[int, np.random.Generator], np.ndarray] | None = None
    #: Which points are on the boundary, when neither the box faces nor the distance field can say it: a curved
    #: boundary sampled on the *true* geometry sits a sagitta away from the polyline the distance was measured on.
    boundary_test: Callable[[np.ndarray], Any] | None = None

    @property
    def dim(self) -> int:
        return len(self.coords)

    def sample_interior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        lo = np.array([self.bounds[c][0] for c in self.coords])
        hi = np.array([self.bounds[c][1] for c in self.coords])
        if self.inside is None:
            return lo + (hi - lo) * rng.random((n, self.dim))
        kept: list[np.ndarray] = []
        have = 0
        for _ in range(10_000):                       # rejection sampling; a domain that never fills is a bug
            draw = lo + (hi - lo) * rng.random((4 * n, self.dim))
            good = draw[np.asarray(self.inside(draw), dtype=bool)]
            if good.size:
                kept.append(good)
                have += good.shape[0]
            if have >= n:
                return np.vstack(kept)[:n]
        raise RuntimeError(f"{self.name}: could not sample {n} interior points inside the domain")

    def sample_boundary(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Points on the boundary, spread over its parts."""
        if self.boundary_sampler is not None:
            return np.asarray(self.boundary_sampler(n, rng), dtype=np.float64)
        lo = np.array([self.bounds[c][0] for c in self.coords])
        hi = np.array([self.bounds[c][1] for c in self.coords])
        faces = [(ax, side) for ax in range(self.dim) for side in (0, 1)]
        picks = rng.integers(0, len(faces), n)
        t = lo + (hi - lo) * rng.random((n, self.dim))
        pts = t.copy()
        for i in range(n):
            ax, side = faces[picks[i]]
            pts[i, ax] = lo[ax] if side == 0 else hi[ax]
        return pts

    def on_boundary(self, X: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """Which rows of ``X`` lie on the boundary of the box, where the Dirichlet data are imposed.

        The constraint-aware residual scale needs to know where a constraint exists at all: ``|u - g|`` is a
        meaningful number only on the boundary, and zero everywhere else by definition rather than by measurement.
        """
        Xa = np.asarray(X, dtype=np.float64)
        if self.boundary_test is not None:
            return np.asarray(self.boundary_test(Xa), dtype=bool).reshape(-1)
        if self.boundary_sampler is not None:
            # a curved boundary is not a face of a box: "on it" means the distance the case itself reports is zero
            d = np.abs(np.asarray(self.distance(Xa), dtype=np.float64).reshape(-1))
            scale = float(np.max(d)) if d.size else 1.0
            return d <= tol * max(scale, 1.0)
        lo = np.array([self.bounds[c][0] for c in self.coords])[None, :]
        hi = np.array([self.bounds[c][1] for c in self.coords])[None, :]
        return np.any((np.abs(Xa - lo) <= tol) | (np.abs(Xa - hi) <= tol), axis=1)


def poisson_1d_lift() -> ManufacturedCase:
    """``u(x) = sin(pi x) + x/2`` on ``[0, 1]``: ``u(0) = 0``, ``u(1) = 1/2`` -- a non-homogeneous Dirichlet lift."""
    return ManufacturedCase(
        name="poisson_1d_lift",
        coords=("x",),
        bounds={"x": (0.0, 1.0)},
        exact=lambda X: (np.sin(np.pi * X[:, 0]) + 0.5 * X[:, 0])[:, None],
        source=lambda X, ctx=None: (-np.pi ** 2 * np.sin(np.pi * X[:, 0]))[:, None],
        # normalised so the ansatz factor peaks at 1 instead of 1/4: a distance function that also shrinks the
        # amplitude makes the network learn a 4x larger output, which is a conditioning problem of the ansatz and
        # not a property of the constraint
        distance=lambda X: (4.0 * X[:, 0] * (1.0 - X[:, 0]))[:, None],
        lift=lambda X: (0.5 * X[:, 0])[:, None],
        description="1-D Poisson, exact u(x) = sin(pi x) + x/2, Dirichlet u(0)=0 and u(1)=1/2",
    )


def poisson_2d_sine() -> ManufacturedCase:
    """``u = sin(pi x) sin(pi y)`` on the unit square: ``lap u = -2 pi^2 u`` and ``u = 0`` on the boundary **exactly**.

    Exactly, not approximately, and that matters: a manufactured solution whose trace on the boundary is merely
    small (a localized bump, say, whose value on the edge is 1e-6) is *not* the solution of the boundary value
    problem the ansatz imposes. A hard constraint would then be exact by construction and wrong by 1e-6, and every
    width that correctly collapses to zero on the boundary would score a boundary coverage of zero -- the benchmark
    would be measuring the case's inconsistency, not the estimator's. Here the Dirichlet data really are zero, so
    the ansatz and the truth agree on the boundary to machine precision.
    """
    return ManufacturedCase(
        name="poisson_2d_sine",
        coords=("x", "y"),
        bounds={"x": (0.0, 1.0), "y": (0.0, 1.0)},
        exact=lambda X: (np.sin(np.pi * X[:, 0]) * np.sin(np.pi * X[:, 1]))[:, None],
        source=lambda X, ctx=None: (-2.0 * np.pi ** 2 * np.sin(np.pi * X[:, 0]) * np.sin(np.pi * X[:, 1]))[:, None],
        # 16 * x(1-x) * y(1-y): peaks at 1 on the square, so the network does not have to produce 16x the field
        distance=lambda X: (16.0 * X[:, 0] * (1.0 - X[:, 0]) * X[:, 1] * (1.0 - X[:, 1]))[:, None],
        lift=lambda X: X[:, 0:1] * 0.0,          # zeros that stay tensors (and keep the graph) for the torch path
        description="2-D Poisson, exact u = sin(pi x) sin(pi y), homogeneous Dirichlet exact on the boundary",
    )



def annulus_radial(n_faces: int = 128) -> ManufacturedCase:
    """Poisson on an annulus: an exact answer on a boundary that is **not** a face of a box.

    The two circles are the point. On the rectangle every distance function in this module is a formula and the hard
    ansatz gets its exactness for free; here the distance to the boundary is measured on a polygonal approximation of
    the circles, so it carries an error of its own -- the sagitta ``R(1 - cos(pi/n))``, ``3.0e-4`` at ``n = 128`` for
    the unit circle -- and that error enters the ansatz ``u = a(x) net(x) + c(x)`` because ``a`` multiplies the
    network. ``n_faces`` is the resolution of that distance field.

    The solution is ``u = C (r - a)^3 (b - r)^3``, and the exponents are not decoration. A hard ansatz produces
    ``u = a(x) net(x)``, so near the wall the network has to supply ``u / a``, and where ``a`` vanishes the only way
    that stays bounded is for ``u`` to vanish at least as fast. The *residual* then has to vanish there too, or
    ``net`` must grow like ``1/a`` to cancel it: with ``u`` vanishing cubically, both ``u'`` and ``u''`` vanish at
    the circles and ``lap u = u'' + u'/r`` does with them. Two easier-looking choices were measured and rejected --
    ``u = log(r/a)`` (harmonic, non-homogeneous) needs a lift whose own Laplacian the network cancels through ``a``,
    and ``u = (r - a)(b - r)`` has a residual of ``-16 + 6/r``, which does not vanish at the wall. Both stall at a
    relative error above 1.0 with an *exact* distance, which is how the cause was separated from the geometry.
    """
    a, b = 0.5, 1.0
    th = np.linspace(0.0, 2.0 * np.pi, n_faces, endpoint=False)
    inner = np.stack([a * np.cos(th), a * np.sin(th)], axis=1)
    outer = np.stack([b * np.cos(th), b * np.sin(th)], axis=1)
    starts = np.concatenate([inner, outer], axis=0)
    ends = np.concatenate([np.roll(inner, -1, axis=0), np.roll(outer, -1, axis=0)], axis=0)
    scale = 2.0 / (b - a)                       # the true distance peaks at (b - a)/2, so the ansatz factor peaks at 1

    # u = C (r - a)^3 (b - r)^3, with C chosen so the field peaks at 1; the Laplacian comes from the same polynomial
    poly = (np.poly1d([1.0, -a]) ** 3) * (np.poly1d([-1.0, b]) ** 3)
    grid = np.linspace(a, b, 20001)
    constant = 1.0 / float(np.max(poly(grid)))
    poly = constant * poly
    first, second = poly.deriv(), poly.deriv(2)

    def radius(X: Any) -> Any:
        import torch
        if isinstance(X, torch.Tensor):
            return torch.sqrt(X[:, 0:1] ** 2 + X[:, 1:2] ** 2)
        Xa = np.asarray(X, dtype=np.float64)
        return np.sqrt(Xa[:, 0:1] ** 2 + Xa[:, 1:2] ** 2)

    def distance(X: Any) -> Any:
        """Distance to the sampled boundary, from the polyline the mesh actually is -- in torch and in NumPy, with
        the tensor's graph kept, because the residual differentiates the ansatz twice through this."""
        import torch
        if isinstance(X, torch.Tensor):
            P = X[:, 0:2]
            A = torch.as_tensor(starts, dtype=P.dtype)
            B = torch.as_tensor(ends, dtype=P.dtype)
            AB = B - A
            AP = P[:, None, :] - A[None, :, :]
            t = torch.clamp(torch.sum(AP * AB[None], dim=2) / torch.sum(AB * AB, dim=1)[None], 0.0, 1.0)
            proj = A[None] + t[:, :, None] * AB[None]
            d = torch.sqrt(torch.sum((P[:, None, :] - proj) ** 2, dim=2))
            return scale * torch.min(d, dim=1, keepdim=True).values
        P = np.asarray(X, dtype=np.float64)[:, 0:2]
        AB = ends - starts
        AP = P[:, None, :] - starts[None, :, :]
        t = np.clip(np.sum(AP * AB[None], axis=2) / np.sum(AB * AB, axis=1)[None], 0.0, 1.0)
        proj = starts[None] + t[:, :, None] * AB[None]
        d = np.sqrt(np.sum((P[:, None, :] - proj) ** 2, axis=2))
        return (scale * np.min(d, axis=1))[:, None]

    def boundary(n: int, rng: np.random.Generator) -> np.ndarray:
        angle = 2.0 * np.pi * rng.random(n)
        r = np.where(rng.random(n) < 0.5, a, b)
        return np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)

    def radial(X: np.ndarray) -> np.ndarray:
        return np.asarray(radius(X), dtype=np.float64).reshape(-1)

    return ManufacturedCase(
        name="annulus_radial",
        coords=("x", "y"),
        bounds={"x": (-b, b), "y": (-b, b)},
        exact=lambda X: poly(radial(X))[:, None],
        source=lambda X, ctx=None: (second(radial(np.asarray(X))) + first(radial(np.asarray(X))) /
                                    np.maximum(radial(np.asarray(X)), 1e-12))[:, None],
        distance=distance,
        lift=lambda X: X[:, 0:1] * 0.0,      # zeros that stay tensors (and keep the graph) on the torch path
        description=f"2-D Poisson on an annulus a={a}, b={b}: exact u = C(r-a)^3(b-r)^3, homogeneous Dirichlet on "
                    f"both circles, distance measured on a {n_faces}-segment polyline per circle",
        inside=lambda X: (radial(X) >= a) & (radial(X) <= b),
        boundary_sampler=boundary,
        boundary_test=lambda X: np.minimum(np.abs(radial(X) - a), np.abs(b - radial(X))) <= 1e-9,
    )


CASES = {"poisson_1d_lift": poisson_1d_lift, "poisson_2d_sine": poisson_2d_sine,
         "annulus_radial": annulus_radial}


# --------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class BenchmarkConfig:
    """Everything a run needs to be reproducible: the training budget, the splits and the estimator settings."""
    epochs: int = 800
    hidden_dim: int = 32
    n_layers: int = 3
    lr: float = 1e-3
    n_collocation: int = 512
    dropout_p: float = 0.05          # dropout the network is *trained* with, so MC dropout is MC dropout
    mc_samples: int = 64
    alpha: float = 0.1               # the interval every method is asked for (90 %)
    n_cal: int = 256                 # calibration split shared by every method
    #: Extra boundary points handed to the *constraint-aware* residual scale and to nothing else. ``|u - g|`` exists
    #: only where a constraint is imposed, so a calibration split drawn from the interior alone cannot calibrate the
    #: term at all; the other methods are given no constraint data, because they have no way to use it.
    n_boundary_cal: int = 128
    n_test: int = 1200               # interior test points, never seen by training or calibration
    n_boundary: int = 400            # boundary test points
    seed: int = 0
    prior_precision: float = 1.0
    tune_prior: bool = True          # pick the Laplace prior precision by CV on the calibration split
    max_fit_points: int = 256        # diagonal Laplace: calibration points that contribute to the Fisher
    n_latency_points: int = 1000
    #: torch intra-op threads for the whole run. The networks here are 32x3 with 512 collocation points, where the
    #: OpenMP barrier of a multi-threaded matmul costs more than the matmul: one thread is both faster and, on a
    #: shared machine, the only way two runs produce comparable numbers. ``None`` leaves torch's default alone.
    num_threads: int | None = 1


# --------------------------------------------------------------------------- training
def _build_model(cfg: BenchmarkConfig, dim: int, seed: int):
    """A registry network with dropout in its hidden activations, trained as such."""
    import torch
    from torch import nn

    import pinneapple_neural.architectures  # noqa: F401  (registers the model zoo)
    from pinneapple_neural.architectures.registry import ModelRegistry

    torch.manual_seed(seed)
    model = ModelRegistry.build("modified_mlp", in_dim=dim, out_dim=1, hidden_dim=cfg.hidden_dim,
                                n_layers=cfg.n_layers)
    # ModifiedMLP applies ``self.act`` between every gated hidden layer: wrapping it is where dropout belongs, and it
    # makes the trained network a dropout network -- the object MC dropout is a posterior over.
    model.act = nn.Sequential(model.act, nn.Dropout(cfg.dropout_p))
    return model


def _spec(case: ManufacturedCase, *, with_dirichlet: bool):
    from pinneapple_physics.pde_environment.conditions import ConditionSpec
    from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec

    conditions = ()
    if with_dirichlet:
        conditions = (ConditionSpec(name="u_boundary", kind="dirichlet", fields=("u",), selector_type="all",
                                    value_fn=lambda X, ctx: case.lift(np.asarray(X)), weight=10.0),)
    return ProblemSpec(
        name=case.name, dim=case.dim, coords=case.coords, fields=("u",),
        pde=PDETermSpec(kind="poisson", fields=("u",), coords=case.coords, params={},
                        meta={"note": "manufactured solution; the source travels through ctx['source_fn']"}),
        conditions=conditions, sample_defaults={"n_col": 4096, "n_bc": 512},
        domain_bounds=dict(case.bounds),
    )


@dataclass
class TrainedModel:
    """One trained network plus the three things every estimator needs from it."""
    model: Any               # the module whose forward gives the *constrained* prediction
    base: Any                # the bare network (what a last-layer posterior is defined on)
    predict: Callable[[np.ndarray], np.ndarray]
    residual: Callable[[np.ndarray], np.ndarray]
    train_time_s: float
    constraint: str
    seed: int


def train_model(case: ManufacturedCase, constraint: str, cfg: BenchmarkConfig, seed: int, x_col: np.ndarray,
                x_bc: np.ndarray | None = None, y_bc: np.ndarray | None = None) -> TrainedModel:
    """Train one PINN on ``case`` with a soft or a hard boundary condition, through the library's own solver."""
    import torch

    from pinneapple_physics import solve_pde
    from pinneapple_physics.symbolic_pde.bc import HardBC

    if constraint not in ("soft", "hard"):
        raise ValueError(f"constraint must be 'soft' or 'hard'; got {constraint!r}")
    base = _build_model(cfg, seed=seed, dim=case.dim)
    if constraint == "hard":
        # no detach() and no round trip through NumPy: the PDE residual differentiates the ansatz in x, so the
        # distance function has to stay on the graph (see ManufacturedCase's docstring for what happens when it
        # does not)
        def phi(x: torch.Tensor) -> torch.Tensor:
            return torch.as_tensor(case.distance(x), dtype=x.dtype)

        def g(x: torch.Tensor) -> torch.Tensor:
            return torch.as_tensor(case.lift(x), dtype=x.dtype)

        model, spec, extra = HardBC(phi, g).wrap_model(base), _spec(case, with_dirichlet=False), {}
    else:
        model, spec = base, _spec(case, with_dirichlet=True)
        extra = {"x_bc": torch.as_tensor(x_bc, dtype=torch.float32),
                 "y_bc": torch.as_tensor(y_bc, dtype=torch.float32)}

    t0 = time.perf_counter()
    solve_pde(spec, model, epochs=cfg.epochs, lr=cfg.lr, n_collocation=cfg.n_collocation, seed=seed,
              x_col=torch.as_tensor(x_col, dtype=torch.float32),
              ctx={"source_fn": _numpy_source(case)}, **extra)
    elapsed = time.perf_counter() - t0
    model.eval()

    def predict(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = model(torch.as_tensor(np.asarray(X, dtype=np.float32)))
        return np.asarray(getattr(out, "y", out).detach().cpu().numpy(), dtype=np.float64).reshape(-1)

    return TrainedModel(model=model, base=base, predict=predict, residual=_residual_fn(model, case),
                        train_time_s=elapsed, constraint=constraint, seed=seed)


def _numpy_source(case: ManufacturedCase) -> Callable[[np.ndarray, Any], np.ndarray]:
    def source(X: np.ndarray, ctx: Any = None) -> np.ndarray:
        return case.source(np.asarray(X, dtype=np.float64), ctx)
    return source


def _residual_fn(model: Any, case: ManufacturedCase) -> Callable[[np.ndarray], np.ndarray]:
    """``laplacian(u) - f`` at the given points, by autograd on the trained network."""
    import torch

    def residual(X: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(X, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
        raw = model(x)
        y = getattr(raw, "y", raw)
        if y.ndim == 1:
            y = y[:, None]
        g = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        lap = torch.zeros((x.shape[0], 1))
        for ax in range(x.shape[1]):
            gax = torch.autograd.grad(g[:, ax].sum(), x, create_graph=False, retain_graph=True)[0][:, ax]
            lap = lap + gax[:, None]
        f = torch.as_tensor(case.source(x.detach().numpy()), dtype=lap.dtype)
        return (lap - f).detach().cpu().numpy()

    return residual


def _residual_magnitude(residual: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> np.ndarray:
    r = np.asarray(residual(X), dtype=np.float64).reshape(X.shape[0], -1)
    return np.sqrt(np.sum(r ** 2, axis=1))


def _violation_fn(trained: Any, case: ManufacturedCase) -> Callable[[np.ndarray], np.ndarray]:
    """``|u(x) - g(x)|`` where the Dirichlet datum is imposed, and zero elsewhere.

    ``g`` is the boundary value the problem *asks for* -- a known datum, not the exact solution -- so the term is
    computable in any application where the constraint is. Off the boundary there is no constraint and the number
    would be meaningless, which is why the mask multiplies it rather than the caller filtering rows: the scale is
    defined for any batch, interior and boundary mixed.
    """
    def violation(X: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X, dtype=np.float64)
        u = np.asarray(trained.predict(Xa), dtype=np.float64).reshape(-1)
        g = np.asarray(case.lift(Xa), dtype=np.float64).reshape(-1)
        return np.abs(u - g) * case.on_boundary(Xa)

    return violation


# --------------------------------------------------------------------------- the estimators
class Fitted:
    """A calibrated estimator: a name, and ``mean_half(X)`` returning the point estimate and the 90 % half-width."""

    name: str

    def mean_half(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - contract
        raise NotImplementedError


@dataclass
class _LaplaceFitted(Fitted):
    name: str
    uq: Any
    prior_precision: float | None = None

    def mean_half(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, std = self.uq.mean_std(X)
        return np.asarray(mean).reshape(-1), _z90() * np.asarray(std).reshape(-1)


@dataclass
class _MCDropoutFitted(Fitted):
    name: str
    mc: Any

    def mean_half(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch
        res = self.mc.predict_with_uncertainty(torch.as_tensor(np.asarray(X, dtype=np.float32)))
        return res.mean.numpy().reshape(-1), _z90() * res.std.numpy().reshape(-1)


@dataclass
class _ConformalFitted(Fitted):
    name: str
    predict: Callable[[np.ndarray], np.ndarray]
    q: float

    def mean_half(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = self.predict(X)
        return mean, np.full(mean.shape, self.q, dtype=np.float64)


@dataclass
class _ResidualFitted(Fitted):
    name: str
    head: Any

    def mean_half(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, _ = self.head.mean_std(X)
        return mean, np.asarray(self.head.q * self.head.scale(X)).reshape(-1)


@dataclass
class _GroupConformalFitted(Fitted):
    name: str
    head: Any

    def mean_half(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, lower, upper = self.head.intervals(X)
        return (np.asarray(mean, dtype=np.float64).reshape(-1),
                np.asarray(upper - mean, dtype=np.float64).reshape(-1))


@dataclass
class _EnsembleFitted(Fitted):
    name: str
    members: list[Any]

    def mean_half(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = np.stack([m.predict(X) for m in self.members])
        return P.mean(axis=0), _z90() * P.std(axis=0, ddof=1)


def _fit_estimator(method: str, trained: TrainedModel, case: ManufacturedCase, X_cal: np.ndarray,
                   y_cal: np.ndarray, cfg: BenchmarkConfig, ensemble: list[TrainedModel] | None = None,
                   X_cal_boundary: np.ndarray | None = None) -> Fitted:
    """Fit one estimator (never retraining anything): returns it, and the caller times the call."""
    from pinneapple_analysis.uncertainty.laplace import (
        LaplaceConfig,
        LaplaceUQ,
        select_prior_precision,
    )
    from pinneapple_analysis.uncertainty.mc_dropout import MCDropout, MCDropoutConfig
    from pinneapple_analysis.uncertainty.physics_residual import (
        ResidualScaleConfig,
        ResidualScaleHead,
    )

    if method in ("laplace_last_layer", "laplace_diagonal", "laplace_kron"):
        scope = {"laplace_last_layer": "last_layer", "laplace_diagonal": "all", "laplace_kron": "kron"}[method]
        # the ansatz factor belongs in the design only for the closed-form last-layer posterior; with scope="all"
        # the delta method differentiates the whole model, which already carries the factor
        scale = (lambda X: case.distance(np.asarray(X))) \
            if (trained.constraint == "hard" and scope == "last_layer") else None
        lam = cfg.prior_precision
        if cfg.tune_prior:
            lam, _ = select_prior_precision(trained.model, X_cal, y_cal, scope=scope, output_scale=scale,
                                            max_fit_points=cfg.max_fit_points, seed=cfg.seed)
        uq = LaplaceUQ(trained.model, LaplaceConfig(scope=scope, prior_precision=lam,
                                                    max_fit_points=cfg.max_fit_points), output_scale=scale)
        fitted = _LaplaceFitted(method, uq.fit(X_cal, y_cal))
        fitted.prior_precision = lam
        return fitted

    if method == "mc_dropout":
        mc = MCDropout(trained.model, MCDropoutConfig(n_samples=cfg.mc_samples, dropout_p=cfg.dropout_p,
                                                      seed=cfg.seed))
        mc.predict_with_uncertainty(_as_tensor(X_cal[:8]))          # warm-up so the fit time is a steady-state cost
        return _MCDropoutFitted(method, mc)

    if method == "conformal":
        pred = trained.predict(X_cal)
        q = conformal_quantile(np.abs(np.asarray(y_cal, dtype=np.float64) - pred), cfg.alpha)
        return _ConformalFitted(method, trained.predict, q)

    if method == "conformal_residual":
        head = ResidualScaleHead(predict=trained.predict, residual_fn=trained.residual,
                                 config=ResidualScaleConfig(alpha=cfg.alpha)).fit(X_cal, y_cal)
        return _ResidualFitted(method, head)

    if method == "conformal_constraint":
        # The scale knows about the constraint: the violation of the datum where a constraint is imposed, and, when
        # the model carries a hard ansatz, the distance function that says where the network is still responsible for
        # the equation. The boundary split chooses ``w_bc`` and nothing else -- the conformal quantile stays on the
        # same interior split every other method gets, so the guarantee is about the same population.
        y_bnd_cal = None if X_cal_boundary is None else np.asarray(case.exact(X_cal_boundary), dtype=np.float64)
        head = ResidualScaleHead(
            predict=trained.predict, residual_fn=trained.residual,
            config=ResidualScaleConfig(alpha=cfg.alpha),
            violation_fn=_violation_fn(trained, case),
            ansatz_scale=(lambda X: case.distance(np.asarray(X))) if trained.constraint == "hard" else None,
        ).fit(X_cal, y_cal, X_constraint=X_cal_boundary, y_constraint=y_bnd_cal)
        return _ResidualFitted(method, head)

    if method == "conformal_regions":
        # The claim "0.90 everywhere" is what a marginal interval cannot make: this one calibrates a quantile per
        # region, on the interior split plus the boundary split, and pays for it in width.
        from pinneapple_analysis.uncertainty.conformal_groups import GroupConformalHead
        Xr, yr = X_cal, y_cal
        if X_cal_boundary is not None and len(X_cal_boundary):
            Xr = np.vstack([X_cal, X_cal_boundary])
            yr = np.concatenate([np.asarray(y_cal, dtype=np.float64).reshape(-1),
                                 np.asarray(case.exact(X_cal_boundary), dtype=np.float64).reshape(-1)])
        head = GroupConformalHead(model=trained.model, group_fn=lambda X: case.on_boundary(np.asarray(X)),
                                  level=1.0 - cfg.alpha).calibrate(Xr, yr)
        return _GroupConformalFitted(method, head)

    if method.startswith("ensemble_"):
        if not ensemble:
            raise ValueError(f"{method} needs its trained members")
        return _EnsembleFitted(method, list(ensemble))

    raise ValueError(f"unknown method {method!r}; available: {DEFAULT_METHODS}")


def _as_tensor(X: np.ndarray):
    import torch
    return torch.as_tensor(np.asarray(X, dtype=np.float32))


# --------------------------------------------------------------------------- scoring
@dataclass
class BenchmarkRow:
    """Every measured number for one (constraint, method) pair."""
    case: str
    constraint: str
    method: str
    label: str
    train_time_s: float
    extra_models: int
    fit_time_s: float
    latency_ms_per_1k: float
    n_parameters: int
    rmse: float
    relative_l2: float
    coverage: float
    coverage_ci: tuple[float, float]
    mean_width: float
    boundary_coverage: float
    boundary_width_ratio: float
    ece: float
    nll: float
    pde_residual_rms: float
    bc_violation_max: float
    #: coverage after one positive factor rescales the method's own width, fitted on a scoring split the estimator
    #: never saw. ``scale_recal`` 1.0 means the method came out of the box already the right size; far from 1.0
    #: means it has the right *shape* and the wrong *scale* -- a different failure from having the wrong shape, and
    #: the reason both columns are here.
    coverage_recal: float = float("nan")
    scale_recal: float = float("nan")
    #: the Laplace prior precision chosen by cross-validation (NaN for the other methods)
    prior_precision: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["coverage_ci"] = list(self.coverage_ci)
        return d


@dataclass
class BenchmarkResult:
    """The rows of one run, with the training record they came from."""
    case: str
    rows: list[BenchmarkRow]
    train_records: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def by_constraint(self, constraint: str) -> list[BenchmarkRow]:
        return [r for r in self.rows if r.constraint == constraint]

    def get(self, constraint: str, method: str) -> BenchmarkRow:
        for r in self.rows:
            if r.constraint == constraint and r.method == method:
                return r
        raise KeyError(f"no row for constraint={constraint!r} method={method!r}")

    def best(self, metric: str, *, constraint: str | None = None, lower_is_better: bool = True) -> str:
        rows = [r for r in self.rows if constraint is None or r.constraint == constraint]
        sign = 1.0 if lower_is_better else -1.0
        return min(rows, key=lambda r: sign * getattr(r, metric)).method

    def to_dict(self) -> dict[str, Any]:
        return {"case": self.case, "config": self.config, "train_records": self.train_records,
                "rows": [r.to_dict() for r in self.rows]}

    def to_table(self, *, constraint: str | None = None) -> str:
        """An aligned text table; ``constraint=None`` prints both blocks."""
        out: list[str] = []
        head = (f"{'method':<28}{'train[s]':>9}{'+mod':>5}{'fit[s]':>8}{'lat[ms/1k]':>11}{'cov90':>7}"
                f"{'width':>9}{'cov_bnd':>8}{'w_bnd/w':>8}{'ECE':>7}{'NLL':>8}{'r_pde':>9}{'BCmax':>9}"
                f"{'cov_re':>8}{'x':>7}")
        for c in ([constraint] if constraint else ["soft", "hard"]):
            rows = self.by_constraint(c)
            if not rows:
                continue
            out.append(f"--- {self.case} | constraint: {c} " + "-" * max(0, len(head) - 24 - len(c) - len(self.case)))
            out.append(head)
            for r in rows:
                out.append(f"{r.label:<28}{r.train_time_s:>9.1f}{r.extra_models:>5d}{r.fit_time_s:>8.3f}"
                           f"{r.latency_ms_per_1k:>11.3g}{r.coverage:>7.3f}{r.mean_width:>9.3e}"
                           f"{r.boundary_coverage:>8.3f}{r.boundary_width_ratio:>8.3f}{r.ece:>7.3f}"
                           f"{r.nll:>8.2f}{r.pde_residual_rms:>9.2e}{r.bc_violation_max:>9.2e}"
                           f"{r.coverage_recal:>8.3f}{r.scale_recal:>7.2f}")
        return "\n".join(out)


def _measure(est: Fitted, X: np.ndarray, y: np.ndarray, level: float = 0.95) -> dict[str, Any]:
    """Coverage, width, accuracy, ECE and NLL of one estimate on one point set."""
    import torch

    from pinneapple_analysis.uncertainty.calibration import CalibrationMetrics

    mean, half = est.mean_half(X)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    half = np.asarray(half, dtype=np.float64).reshape(-1)
    # A hard-constrained estimator legitimately reports a width of *exactly* zero where the ansatz fixes the value.
    # Comparing ``|y - mean| <= 0`` then turns the last bit of a float into a failure -- the model reproduces the
    # boundary value to 1e-16 and scores zero coverage. ``tol`` is 1e-9 of the field's own scale: far below any real
    # width, far above the rounding of the two evaluations being compared.
    tol = 1e-9 * max(float(np.max(np.abs(y), initial=0.0)), 1.0)
    covered = np.abs(y - mean) <= half + tol
    k, n = int(covered.sum()), int(covered.size)
    sigma = torch.as_tensor(np.maximum(half / _z90(), 1e-12))
    return {"mean": mean, "half": half, "coverage": k / n, "coverage_ci": wilson_interval(k, n, level),
            "width": float(np.mean(2 * half)), "symmetric": bool(np.all(half >= 0)),
            "rmse": float(np.sqrt(np.mean((mean - y) ** 2))),
            "relative_l2": float(np.linalg.norm(mean - y) / max(np.linalg.norm(y), 1e-12)),
            "ece": float(CalibrationMetrics.expected_calibration_error(torch.as_tensor(mean), torch.as_tensor(y),
                                                                       sigma)),
            "nll": float(CalibrationMetrics.nll_gaussian(torch.as_tensor(mean), torch.as_tensor(y), sigma))}


def _recalibration(est: Fitted, X_score: np.ndarray, y_score: np.ndarray, X_test: np.ndarray,
                   y_test: np.ndarray, alpha: float) -> dict[str, float]:
    """One positive factor on the method's own width, fitted on the scoring split and measured on the test split.

    The factor is the conformal quantile of ``|y - mean| / half`` -- the smallest rescaling that reaches nominal
    coverage on data the estimator did not see -- so it separates "wrong scale" (factor far from 1, coverage fixed)
    from "wrong shape" (coverage still short after rescaling, because the width does not grow where the error does).
    """
    mean_s, half_s = est.mean_half(X_score)
    q = conformal_quantile(np.abs(np.asarray(y_score, dtype=np.float64) - mean_s) /
                           np.maximum(np.asarray(half_s, dtype=np.float64), 1e-30), alpha)
    mean_t, half_t = est.mean_half(X_test)
    yt = np.asarray(y_test, dtype=np.float64)
    tol = 1e-9 * max(float(np.max(np.abs(yt), initial=0.0)), 1.0)
    cov = float(np.mean(np.abs(yt - mean_t) <= q * np.asarray(half_t) + tol))
    return {"factor": float(q), "coverage": cov}


def _latency(est: Fitted, cfg: BenchmarkConfig, dim: int) -> float:
    """Milliseconds to produce a mean and a width for ``cfg.n_latency_points`` points (best of three)."""
    X = np.random.default_rng(cfg.seed + 7).random((cfg.n_latency_points, dim))
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        est.mean_half(X)
        best = min(best, time.perf_counter() - t0)
    return 1000.0 * best / cfg.n_latency_points


def plot_benchmark(result: BenchmarkResult, path: str, *, nominal: float = 0.9) -> str:
    """Two panels per constraint -- coverage against nominal, and interval width relative to the interior -- saved to
    ``path``. The plot is drawn from ``result.rows``; it adds no number that is not already in the table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    constraints = sorted({r.constraint for r in result.rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(result.rows) / max(len(constraints), 1) + 3))
    labels = [METHOD_LABELS[m] for m in dict.fromkeys(r.method for r in result.rows)]
    y = np.arange(len(labels))
    for ax, (key, title) in zip(axes, (("coverage", f"coverage of the {nominal:.0%} interval"),
                                       ("boundary_width_ratio", "boundary width / interior width")), strict=True):
        for i, c in enumerate(constraints):
            rows = {r.method: r for r in result.by_constraint(c)}
            vals = [getattr(rows[m], key) if m in rows else np.nan for m in dict.fromkeys(r.method for r in result.rows)]
            ax.barh(y + (i - (len(constraints) - 1) / 2) * 0.38, vals, height=0.36, label=c)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
        if key == "coverage":
            ax.axvline(nominal, color="k", ls="--", lw=1)
        else:
            ax.axvline(1.0, color="k", ls="--", lw=1)
        ax.legend(fontsize=8, title="constraint")
    axes[0].invert_yaxis()
    fig.suptitle(f"{result.case}: uncertainty under soft and hard constraints", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _warm_up(case: ManufacturedCase, cfg: BenchmarkConfig, x_col: np.ndarray, x_bc: np.ndarray,
             y_bc: np.ndarray, say: Callable[[str], None]) -> None:
    """A single-epoch run whose only job is to move one-off imports out of the measurements."""
    import dataclasses
    tiny = dataclasses.replace(cfg, epochs=1, n_collocation=32)
    t0 = time.perf_counter()
    train_model(case, "soft", tiny, cfg.seed, x_col[:32], x_bc=x_bc[:16], y_bc=y_bc[:16])
    say(f"[{case.name}] warm-up (1 epoch) {time.perf_counter() - t0:.2f}s -- not counted as training")


def run_benchmark(case: str | ManufacturedCase = "poisson_2d_sine",
                  constraints: Sequence[str] = ("soft", "hard"),
                  methods: Sequence[str] = DEFAULT_METHODS,
                  config: BenchmarkConfig | None = None,
                  progress: Callable[[str], None] | None = None,
                  on_row: Callable[[BenchmarkRow], None] | None = None) -> BenchmarkResult:
    """Train the models this case needs, run every method on them, and measure everything.

    ``progress`` is called with a one-line status per training and per method (``print`` is fine): the cost of the
    run is one of the results, so it is reported as it happens rather than hidden behind a bar. ``on_row`` is called
    with each finished row, which is what a long run uses to checkpoint itself to disk after every method instead of
    losing the whole table when the process dies.
    """
    cfg = config or BenchmarkConfig()
    if cfg.num_threads is not None:
        import torch
        torch.set_num_threads(int(cfg.num_threads))
    manufactured = CASES[case]() if isinstance(case, str) else case
    say = progress or (lambda _msg: None)
    rng = np.random.default_rng(cfg.seed)

    # The calibration split is used twice, and never twice for the same purpose: every method is *fitted* on
    # ``cal_fit``, and the one-parameter rescaling that reveals whether its width is merely the wrong size is
    # *fitted* on ``cal_score``, which the estimator never saw.
    X_all = manufactured.sample_interior(cfg.n_cal, rng)
    half = max(cfg.n_cal // 2, 2)
    X_cal, X_score = X_all[:half], X_all[half:]
    y_cal = manufactured.exact(X_cal).reshape(-1)
    y_score = manufactured.exact(X_score).reshape(-1)
    X_test = manufactured.sample_interior(cfg.n_test, rng)
    y_test = manufactured.exact(X_test).reshape(-1)
    X_bnd = manufactured.sample_boundary(cfg.n_boundary, rng)
    y_bnd = manufactured.exact(X_bnd).reshape(-1)
    # boundary points the constraint-aware scale is calibrated on -- drawn once, disjoint from the test set by the rng
    X_cal_bnd = manufactured.sample_boundary(cfg.n_boundary_cal, rng) if cfg.n_boundary_cal > 0 else None
    x_col = manufactured.sample_interior(cfg.n_collocation, rng)
    x_bc = manufactured.sample_boundary(512, rng)
    y_bc = manufactured.lift(x_bc)

    # One throwaway epoch before anything is timed: the first `torch.optim.Adam` in a process imports `torch._dynamo`
    # (~2 s here), and charging that to whichever constraint happened to run first would compare the import with the
    # training.
    _warm_up(manufactured, cfg, x_col, x_bc, y_bc, say)

    rows: list[BenchmarkRow] = []
    records: list[dict[str, Any]] = []

    for constraint in constraints:
        base = train_model(manufactured, constraint, cfg, cfg.seed, x_col,
                           x_bc=x_bc if constraint == "soft" else None,
                           y_bc=y_bc if constraint == "soft" else None)
        say(f"[{manufactured.name}/{constraint}] base model trained in {base.train_time_s:.1f}s")
        members: list[TrainedModel] = [base]
        n_params = int(sum(p.numel() for p in base.model.parameters()))
        records.append({"case": manufactured.name, "constraint": constraint, "seed": cfg.seed,
                        "train_time_s": base.train_time_s, "n_parameters": n_params})

        for method in methods:
            needs = int(method.split("_")[1]) if method.startswith("ensemble_") else 1
            while len(members) < needs:
                seed = cfg.seed + 100 * len(members)
                members.append(train_model(manufactured, constraint, cfg, seed, x_col,
                                           x_bc=x_bc if constraint == "soft" else None,
                                           y_bc=y_bc if constraint == "soft" else None))
                say(f"[{manufactured.name}/{constraint}] ensemble member {len(members)}/{needs} "
                    f"trained in {members[-1].train_time_s:.1f}s")

            t0 = time.perf_counter()
            est = _fit_estimator(method, base, manufactured, X_cal, y_cal, cfg, ensemble=members[:needs],
                                 X_cal_boundary=X_cal_bnd)
            fit_s = time.perf_counter() - t0
            if method.startswith("ensemble_"):
                used = members[:needs]
                train_s = float(sum(m.train_time_s for m in used))
                extra = needs - 1
            else:
                train_s, extra = base.train_time_s, 0

            test = _measure(est, X_test, y_test)
            bnd = _measure(est, X_bnd, y_bnd)
            recal = _recalibration(est, X_score, y_score, X_test, y_test, cfg.alpha)
            interior_width = float(np.mean(test["width"]))
            latency = _latency(est, cfg, dim=manufactured.dim)
            res = _residual_magnitude(base.residual, X_test)
            bc = np.abs(base.predict(X_bnd) - y_bnd)

            rows.append(BenchmarkRow(
                case=manufactured.name, constraint=constraint, method=method, label=METHOD_LABELS[method],
                train_time_s=train_s, extra_models=extra, fit_time_s=fit_s, latency_ms_per_1k=latency,
                n_parameters=n_params, rmse=test["rmse"], relative_l2=test["relative_l2"],
                coverage=test["coverage"], coverage_ci=test["coverage_ci"], mean_width=test["width"],
                boundary_coverage=bnd["coverage"],
                boundary_width_ratio=float(bnd["width"] / interior_width) if interior_width else float("nan"),
                ece=test["ece"], nll=test["nll"], pde_residual_rms=float(np.sqrt(np.mean(res ** 2))),
                bc_violation_max=float(np.max(bc)),
                coverage_recal=recal["coverage"], scale_recal=recal["factor"],
                prior_precision=getattr(est, "prior_precision", None) or float("nan")))
            say(f"[{manufactured.name}/{constraint}] {rows[-1].label:<28} cov={rows[-1].coverage:.3f} "
                f"width={rows[-1].mean_width:.2e} ECE={rows[-1].ece:.3f} w_bnd/w={rows[-1].boundary_width_ratio:.3f}")
            if on_row is not None:
                on_row(rows[-1])

    return BenchmarkResult(case=manufactured.name, rows=rows, train_records=records,
                           config={k: v for k, v in cfg.__dict__.items()})
