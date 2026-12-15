"""``pp.loss``: functional loss terms and a balancer selectable by name.

Terms are plain functions returning a scalar tensor::

    pde(residual)                     mean squared PDE residual (optionally causal)
    boundary(pred, target)            boundary / initial condition mismatch
    conservation(quantity, target)    a conserved quantity or a divergence-free constraint
    energy(e, mode=...)               energy conserved, or not increasing
    symmetry(model, x, transform)     invariance / equivariance under a transformation
    supervised(pred, target, kind)    data fit: mse, mae, huber, relative_l2
    inverse(pred, observed, params)   data misfit plus a prior on the unknown parameters

``combine(terms, weights)`` sums them. For weights that change during training build a
:class:`Balancer` with a strategy name::

    total = pp.loss.combine({"pde": pde(r), "bc": boundary(u_b, g)}, {"pde": 1.0, "bc": 10.0})

    balancer = pp.loss.Balancer("gradnorm", names=["pde", "bc"], model=net)
    total = balancer({"pde": pde(r), "bc": boundary(u_b, g)}, step=i)
    total.backward()

``Balancer.strategies()`` lists the names: the fixed and learned weights, GradNorm, NTK, ReLoBRaLo,
SoftAdapt, augmented Lagrangian, inverse-Dirichlet, learning-rate annealing, PCGrad, an automatic switcher,
and ``"curriculum"`` (weights ramped over the first steps). Causal training of time-dependent residuals is
``pde(residual, t=t, causal_epsilon=...)``.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

__all__ = ["pde", "boundary", "initial", "interface", "conservation", "energy", "symmetry", "supervised",
           "inverse", "causal_weights", "combine", "Balancer", "list_strategies"]


# -- terms -------------------------------------------------------------------
def causal_weights(residual: Tensor, t: Tensor, n_chunks: int = 32, epsilon: float = 1.0) -> Tensor:
    """Per-point causal weights ``exp(-epsilon * sum of the mean squared residual of earlier time chunks)``
    (Wang et al. 2022), detached. ``t`` must be normalised to [0, 1]."""
    from pinneapple_neural.trainer.causal import CausalWeightScheduler

    sched = CausalWeightScheduler(n_time_chunks=n_chunks, epsilon=epsilon)
    return sched.compute_weights(t.reshape(-1), residual.detach()).to(residual.device, residual.dtype)


def pde(residual: Tensor, *, weights: Tensor | None = None, t: Tensor | None = None,
        causal_epsilon: float | None = None, n_chunks: int = 32) -> Tensor:
    """Mean squared residual. ``weights`` (one per point) gives a weighted mean ``sum(w r^2) / sum(w)``;
    ``t`` with ``causal_epsilon`` computes causal weights from the residual itself."""
    r2 = residual.pow(2)
    if r2.ndim > 1:
        r2 = r2.mean(dim=tuple(range(1, r2.ndim)))
    if causal_epsilon is not None:
        if t is None:
            raise ValueError("causal weighting needs the time coordinate t (normalised to [0, 1])")
        if weights is not None:
            raise ValueError("pass either weights or causal_epsilon, not both")
        weights = causal_weights(residual, t, n_chunks, causal_epsilon)
    if weights is None:
        return r2.mean()
    w = weights.detach().reshape(-1)
    return (w * r2).sum() / (w.sum() + 1e-12)


def boundary(pred: Tensor, target: Tensor | float = 0.0) -> Tensor:
    """Mean squared mismatch with the prescribed boundary or initial values."""
    return (pred - target).pow(2).mean()


def initial(pred: Tensor, target: Tensor | float = 0.0, *, order: int = 0,
            dt: Tensor | None = None) -> Tensor:
    """The initial condition, as a term of its own rather than a boundary with a different name.

    It is the same arithmetic and a different statement: a boundary condition holds on a surface for all time,
    an initial condition holds on the whole domain at one instant. Folding one into the other means a balancer
    cannot weight them apart, and the two are not equally hard to satisfy — the initial condition is one
    surface of the space-time domain and the boundary is the rest of it.

    ``order=1`` enforces a prescribed initial *rate* (``du/dt(0) = target``), which needs ``dt``: the time
    derivative of ``pred`` at the initial points. A first-order condition without it is refused rather than
    silently reduced to a value condition.
    """
    if order == 0:
        return (pred - target).pow(2).mean()
    if order == 1:
        if dt is None:
            raise ValueError(
                "a first-order initial condition is on the rate, so it needs dt: the time derivative of the "
                "prediction at the initial points"
            )
        return (dt - target).pow(2).mean()
    raise ValueError(f"order must be 0 (value) or 1 (rate); got {order}")


def interface(left: Tensor, right: Tensor, *, kind: str = "continuity", flux_ratio: float = 1.0,
              left_normal: Tensor | None = None, right_normal: Tensor | None = None) -> Tensor:
    """The jump condition across the surface where two subdomains meet.

    ``continuity``
        the field agrees: ``left - right`` is zero. This is the monolithic-solve interface.
    ``flux``
        the normal flux is conserved and the fields may jump: ``left_normal - flux_ratio * right_normal`` is
        zero, with ``flux_ratio`` the conductivity ratio ``k_left / k_right``. A conjugate heat transfer case
        is this one, and it is the case that a ``continuity`` term silently gets wrong.

    The two sides are evaluated at the *same* points, one from each subdomain, so the caller samples the
    interface once and evaluates both networks there. A ``flux`` condition without both normal derivatives is
    refused: reducing it to a value condition would impose continuity where the physics has a jump.
    """
    if kind == "continuity":
        return (left - right).pow(2).mean()
    if kind == "flux":
        if left_normal is None or right_normal is None:
            raise ValueError(
                "a flux interface condition is on the normal derivatives; pass left_normal and right_normal "
                "(sampled at the same interface points) or use kind='continuity'"
            )
        if not flux_ratio > 0:
            raise ValueError(f"flux_ratio is k_left / k_right and must be positive; got {flux_ratio}")
        return (left_normal - flux_ratio * right_normal).pow(2).mean()
    raise ValueError(f"kind must be 'continuity' or 'flux'; got {kind!r}")


def supervised(pred: Tensor, target: Tensor, kind: str = "mse", *, delta: float = 1.0) -> Tensor:
    """Data fit. ``kind``: ``mse``, ``mae``, ``huber`` (``delta``) or ``relative_l2`` (norm of the error over
    the norm of the target, over the whole batch)."""
    if kind == "mse":
        return (pred - target).pow(2).mean()
    if kind == "mae":
        return (pred - target).abs().mean()
    if kind == "huber":
        return torch.nn.functional.huber_loss(pred, target, delta=delta)
    if kind == "relative_l2":
        return (pred - target).norm() / target.norm().clamp_min(1e-12)
    raise ValueError(f"unknown kind {kind!r}; choose mse, mae, huber or relative_l2")


def conservation(quantity: Tensor, target: Tensor | float = 0.0, scale: float | None = None) -> Tensor:
    """Squared deviation of a conserved ``quantity`` (total mass, a flux balance, a divergence) from ``target``,
    divided by ``scale`` when the quantity is not O(1)."""
    d = quantity - target
    if scale is not None:
        d = d / scale
    return d.pow(2).mean()


def energy(e: Tensor, reference: Tensor | float | None = None, mode: str = "conserve") -> Tensor:
    """Energy along time, ``e`` of shape ``(T,)`` or ``(T, ...)`` ordered in time.

    * ``conserve``: mean squared deviation from ``reference`` (default: the first value).
    * ``nonincrease``: penalises rises, ``mean(relu(e[k+1] - e[k])^2)`` (dissipative systems).
    * ``nondecrease``: penalises drops (growth, accumulation).
    """
    if mode == "conserve":
        ref = e[:1] if reference is None else reference
        return (e - ref).pow(2).mean()
    if mode in ("nonincrease", "nondecrease"):
        d = e[1:] - e[:-1]
        d = d if mode == "nonincrease" else -d
        return torch.relu(d).pow(2).mean()
    raise ValueError("mode must be 'conserve', 'nonincrease' or 'nondecrease'")


def symmetry(model: Callable[[Tensor], Tensor], x: Tensor, transform: Callable[[Tensor], Tensor],
             output_transform: Callable[[Tensor], Tensor] | None = None) -> Tensor:
    """Penalty for breaking a symmetry: ``mean((f(T x) - S f(x))^2)``. ``S`` is ``output_transform``
    (identity by default, which is invariance; a rotation of a vector output makes it equivariance)."""
    out = model(x)
    expected = out if output_transform is None else output_transform(out)
    return (model(transform(x)) - expected).pow(2).mean()


def inverse(pred: Tensor, observed: Tensor, params: Tensor | Iterable[Tensor] | None = None,
            prior: Tensor | float | None = None, reg: float = 0.0) -> Tensor:
    """Misfit to the observations plus ``reg * mean((params - prior)^2)`` on the unknown parameters (prior 0 by default)."""
    loss = (pred - observed).pow(2).mean()
    if params is not None and reg:
        ps = [params] if isinstance(params, Tensor) else list(params)
        pr = 0.0 if prior is None else prior
        loss = loss + reg * sum((p - pr).pow(2).mean() for p in ps) / max(len(ps), 1)
    return loss


# -- combining ---------------------------------------------------------------
def combine(terms: Mapping[str, Tensor], weights: Mapping[str, float] | None = None) -> Tensor:
    """Weighted sum of named terms (weight 1 where not given). Weights for terms that are absent raise
    ``KeyError``: a misspelt name must not silently drop a loss term."""
    weights = dict(weights or {})
    extra = set(weights) - set(terms)
    if extra:
        raise KeyError(f"weights given for terms that are not in the loss: {sorted(extra)}; terms: {sorted(terms)}")
    if not terms:
        raise ValueError("combine needs at least one term")
    total = None
    for name, term in terms.items():
        t = weights.get(name, 1.0) * term
        total = t if total is None else total + t
    return total


_MODEL_STRATEGIES = {"gradnorm", "ntk", "inverse_dirichlet", "lr_annealing", "pcgrad", "auto"}
_SCHEDULER_STRATEGIES = ("fixed", "self_adaptive", "gradnorm", "loss_ratio", "ntk", "relobralo", "softadapt",
                         "augmented_lagrangian", "inverse_dirichlet", "lr_annealing", "pcgrad", "joint_adaptive", "auto")


def list_strategies() -> list[str]:
    return sorted(_SCHEDULER_STRATEGIES + ("curriculum",))


class Balancer:
    """Loss weighting chosen by name. Call it with the dict of terms to get the weighted total.

    Args:
        strategy: one of :func:`list_strategies`.
        names: the term names, e.g. ``["pde", "bc", "ic"]``; calling with other names raises.
        model: the network, needed by the strategies that read gradients (``gradnorm``, ``ntk``,
            ``inverse_dirichlet``, ``lr_annealing``, ``pcgrad``, ``auto``).
        weights: starting (or fixed) weight per term, default 1.
        update_every: steps between weight updates for the strategies that update periodically.
        schedule / steps / shape: for ``"curriculum"``, ``{"bc": (start, end)}`` ramped over ``steps`` steps
            (``shape`` is ``linear`` or ``cosine``); terms not in the schedule keep ``weights``.
        options: forwarded to the strategy's configuration (``alpha``, ``lr``, ``clip_min``, ``clip_max``, ``tau``, ...).
    """

    def __init__(self, strategy: str = "fixed", names: Sequence[str] | None = None, model: torch.nn.Module | None = None,
                 weights: Mapping[str, float] | None = None, update_every: int = 100, *,
                 schedule: Mapping[str, tuple[float, float]] | None = None, steps: int = 1000, shape: str = "linear",
                 **options: Any) -> None:
        if strategy not in list_strategies():
            raise ValueError(f"unknown strategy {strategy!r}; choose from {list_strategies()}")
        if not names:
            raise ValueError("names must list the loss terms, e.g. ['pde', 'bc']")
        if strategy in _MODEL_STRATEGIES and model is None:
            raise ValueError(f"strategy {strategy!r} reads gradients of the network: pass model=")
        self.strategy = strategy
        self.names = list(names)
        self.model = model
        base = {n: 1.0 for n in self.names}
        base.update(weights or {})
        unknown = set(base) - set(self.names)
        if unknown:
            raise KeyError(f"weights for unknown terms {sorted(unknown)}; names are {self.names}")
        self._base = base
        self._step = 0
        self._last: dict[str, float] = dict(base)
        self._sched = None
        self._history: dict[str, list[float]] = {n: [] for n in self.names}
        if strategy == "curriculum":
            self.schedule = {k: (float(a), float(b)) for k, (a, b) in (schedule or {}).items()}
            bad = set(self.schedule) - set(self.names)
            if bad:
                raise KeyError(f"schedule for unknown terms {sorted(bad)}; names are {self.names}")
            if shape not in ("linear", "cosine"):
                raise ValueError("shape must be 'linear' or 'cosine'")
            self.steps, self.shape = max(int(steps), 1), shape
        else:
            from pinneapple_neural.trainer.weight_scheduler import (
                WeightScheduler,
                WeightSchedulerConfig,
            )

            fields = set(WeightSchedulerConfig.__dataclass_fields__)
            cfg = WeightSchedulerConfig(method=strategy, initial_weights=dict(base), update_every=update_every,
                                        **{k: v for k, v in options.items() if k in fields})
            for k, v in options.items():
                if k not in fields:
                    setattr(cfg, k, v)  # strategy-specific knobs the config reads with getattr (tau, rho, ...)
            self._sched = WeightScheduler(model, self.names, cfg)

    def _curriculum_weights(self, step: int) -> dict[str, float]:
        frac = min(step / self.steps, 1.0)
        if self.shape == "cosine":
            frac = 0.5 * (1.0 - math.cos(math.pi * frac))
        w = dict(self._base)
        for k, (a, b) in self.schedule.items():
            w[k] = a + (b - a) * frac
        return w

    def __call__(self, terms: Mapping[str, Tensor], step: int | None = None,
                 optimizer: torch.optim.Optimizer | None = None) -> Tensor:
        if set(terms) != set(self.names):
            raise KeyError(f"terms {sorted(terms)} do not match the balancer's names {sorted(self.names)}")
        s = self._step if step is None else step
        self._step = s + 1
        if self.strategy == "curriculum":
            self._last = self._curriculum_weights(s)
            for k, v in self._last.items():
                self._history[k].append(v)
            return combine(terms, self._last)
        total = self._sched.step(dict(terms), s, optimizer)
        return total

    @property
    def weights(self) -> dict[str, float]:
        """The weights applied at the last call (the starting weights before any call).

        Every scheduler in ``pinneapple_neural.trainer.loss_balancer`` exposes ``current_weights`` as a property,
        so calling it raised ``TypeError: 'dict' object is not callable`` for every strategy, and the recorded
        weights of a run could not be read back at all. Both forms are accepted here because an external
        scheduler may still write it as a method.
        """
        if self._sched is not None:
            current = getattr(self._sched, "current_weights", None)
            current = current() if callable(current) else current
            if current:
                return {str(k): float(v) for k, v in dict(current).items()}
        return dict(self._last)

    def history(self) -> dict[str, list[float]]:
        """Weight applied to each term at every call (where the strategy records it)."""
        if self._sched is not None:
            return dict(self._sched.weight_history())
        return {k: list(v) for k, v in self._history.items()}

    def weight_parameters(self) -> list[torch.nn.Parameter]:
        """Learnable weights (``self_adaptive``): optimise them by gradient *ascent*, see the example. Empty otherwise."""
        if self._sched is not None and self._sched.has_weight_optimizer:
            return list(self._sched.weight_params())
        return []

    @staticmethod
    def strategies() -> list[str]:
        return list_strategies()

    def __repr__(self) -> str:
        return f"Balancer(strategy={self.strategy!r}, names={self.names})"
