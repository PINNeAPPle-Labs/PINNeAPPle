"""Laplace approximation of the weight posterior of an already-trained network, and last-layer Bayesian inference.

Why this module exists
----------------------
The rest of :mod:`pinneapple_analysis.uncertainty` gets epistemic uncertainty either by *sampling a stochastic
forward pass* (``mc_dropout``), by *training more models* (``ensemble``) or by *calibrating a width on held-out
data* (``conformal``). The first needs the architecture to have been trained with dropout, the second multiplies the
training cost by the number of members, and the third says nothing about *where* the model is uncertain -- it returns
one half-width, or one proportional to a scale someone else produced.

A Laplace approximation answers "how uncertain is this trained network here" from the network itself, with **no
retraining and no extra models**: expand the log-posterior around the trained weights ``theta*`` to second order,

    p(theta | data) ~ N(theta*, Sigma),     Sigma = (P + H)^-1,

with ``P`` a prior precision (``prior_precision * I``) and ``H`` the Hessian of the negative log-likelihood. The
predictive variance at an input ``x`` follows by the delta method, ``Var[f(x)] = g(x)^T Sigma g(x)`` with
``g = d f(x) / d theta``. The two scopes offered here differ only in which block of ``H`` is kept:

``scope="last_layer"``
    ``H`` only for the final affine layer, computed in closed form from the last-layer features ``phi(x)``:
    ``H = Phi^T Phi / sigma^2``. ``Sigma`` is then a dense ``(h+1) x (h+1)`` matrix -- an exact inverse, no
    diagonal approximation -- and this is what the literature calls **last-layer Bayesian inference** (Snoek et al.
    2015; Kristiadi et al. 2020, "Being Bayesian, Even Just a Bit, Fixes Overconfidence"). Cost: one forward pass
    per calibration point and one small matrix inverse.
``scope="all"``
    A diagonal Fisher over every parameter: ``Sigma_ii = 1 / (lambda + (1/sigma^2) * mean_n g_ni^2)``. Cost: one
    backward pass **per calibration point** to fit, and one backward pass per test point to predict -- it is the
    cheap-to-fit, expensive-to-predict end of the trade-off, and its diagonal drops every weight correlation, which
    the benchmark in ``constrained_benchmark`` measures rather than assumes.
``scope="kron"``
    Kronecker-factored (KFAC; Martens & Grosse 2015, Ritter et al. 2018): the Fisher of each affine layer is
    approximated by ``G (x) A``, the Kronecker product of the gradient second moment over its outputs and the input
    second moment. Every *within-layer* correlation is kept and every *between-layer* one is dropped -- which is what
    separates "the diagonal was the problem" from "the Laplace approximation was the problem". The cost is the same
    as the diagonal's (one backward per point either way); what changes is the algebra, not the passes. With one
    output and one affine layer the factors are exact, so it reproduces the closed-form last-layer posterior.

The noise variance ``sigma^2`` is the residual variance on the calibration split (a Gaussian likelihood's own
estimate), unless the caller supplies it.

References
----------
MacKay, D. J. C. (1992). *A Practical Bayesian Framework for Backpropagation Networks*. Neural Computation 4(3).

Ritter, H., Botev, A. & Barber, D. (2018). *A Scalable Laplace Approximation for Neural Networks*. ICLR.

Kristiadi, A., Hein, M. & Hennig, P. (2020). *Being Bayesian, Even Just a Bit, Fixes Overconfidence in ReLU
Networks*. ICML. arXiv:2002.10118.

Daxberger, E. et al. (2021). *Laplace Redux -- Effortless Bayesian Deep Learning*. NeurIPS. arXiv:2106.14806.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

SCOPES = ("last_layer", "all", "kron")

__all__ = ["LaplaceConfig", "LaplaceUQ", "LaplaceFit", "LaplaceHead", "last_linear_layer", "scope_cost",
           "select_prior_precision"]


def _prediction(out: Any) -> Tensor:
    """The prediction tensor inside whatever the model returned (a tensor, or a ``ModelOutput``/``PINNOutput``)."""
    y = getattr(out, "y", out)
    if not isinstance(y, Tensor):
        raise TypeError(f"the model returned {type(out).__name__}, which carries no prediction tensor")
    return y


def _as_matrix(X: Any) -> np.ndarray:
    a = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
    a = np.asarray(a, dtype=np.float64)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def last_linear_layer(model: nn.Module) -> nn.Linear:
    """The last ``nn.Linear`` of the model, in module-registration order.

    That is the layer whose output *is* the prediction in every feed-forward family this library trains (for
    ``ModifiedMLP`` it is ``output``, for ``VanillaPINN`` the last entry of ``net``), so its input is the feature
    vector the last-layer posterior is defined on. A model without one raises instead of guessing.
    """
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise TypeError(f"{type(model).__name__} has no nn.Linear layer, so there is no last layer to be Bayesian about")
    return linears[-1]


@dataclass(frozen=True)
class LaplaceConfig:
    """Which block of the Hessian is kept, and the prior that regularises it.

    ``prior_precision`` is the isotropic prior precision ``lambda`` of ``p(theta) = N(0, lambda^-1 I)``. The
    last-layer features are rescaled by their own root-mean-square over the calibration split before the inverse, so
    ``lambda=1`` means "one unit of prior precision per feature of unit scale" whatever the weights happen to be --
    without it the same ``lambda`` would mean wildly different things for two networks of different width.

    ``noise_variance`` is ``sigma^2`` of the Gaussian likelihood. ``None`` estimates it from the calibration
    residuals; that is the honest default (it is the only noise scale the data offer), but it makes the posterior
    width inherit the model's own error on that split.
    """
    scope: Literal["last_layer", "all"] = "last_layer"
    prior_precision: float = 1.0
    noise_variance: float | None = None
    #: for ``scope="all"``: at most this many calibration points contribute to the diagonal Fisher (None: all).
    #: Each costs one backward pass, so this is the knob that keeps the fit affordable on a wide network.
    max_fit_points: int | None = 512

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}; got {self.scope!r}")
        if not self.prior_precision > 0:
            raise ValueError(f"prior_precision must be > 0; got {self.prior_precision}")
        if self.noise_variance is not None and not self.noise_variance > 0:
            raise ValueError(f"noise_variance must be > 0; got {self.noise_variance}")


@dataclass
class LaplaceFit:
    """What was fitted, and how long it took.

    ``n_parameters`` is the size of the block the posterior covers (the last layer's, or the whole network's),
    ``fit_time_s`` the wall time of fitting, and ``noise_variance`` the sigma^2 the posterior used.
    """
    scope: str
    n_parameters: int
    noise_variance: float
    prior_precision: float
    n_fit_points: int
    fit_time_s: float
    feature_rms: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {"scope": self.scope, "n_parameters": self.n_parameters, "noise_variance": self.noise_variance,
                "prior_precision": self.prior_precision, "n_fit_points": self.n_fit_points,
                "fit_time_s": self.fit_time_s}


class LaplaceUQ:
    """Post-hoc Laplace predictive uncertainty for a trained ``nn.Module``.

    Usage (no retraining, no extra models)::

        uq = LaplaceUQ(model).fit(X_cal, y_cal)          # one pass over the calibration split
        mean, std = uq.mean_std(X_test)                  # delta-method predictive std
        lo, hi = uq.intervals(X_test, level=0.9)

    The model is left in ``eval()`` mode and its parameters are never modified: the posterior is a property of the
    trained weights, not a change to them. Fitting twice overwrites the first fit rather than stacking.
    """

    def __init__(self, model: nn.Module, config: LaplaceConfig | None = None,
                 output_scale: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        self.model = model
        self.config = config or LaplaceConfig()
        self.output_scale = output_scale
        if output_scale is not None and self.config.scope != "last_layer":
            raise ValueError("output_scale goes with scope='last_layer': with scope='all' and scope='kron' the "
                             "Jacobian is taken through the whole model, so a factor applied again outside it would "
                             "be counted twice")
        self.fit_record: LaplaceFit | None = None
        # last-layer state
        self._sigma: np.ndarray | None = None      # (h+1, h+1) posterior covariance, standardized features
        self._feature_rms: np.ndarray | None = None
        # diagonal state
        self._param_names: list[str] = []
        self._params: list[Tensor] = []
        self._sigma_diag: np.ndarray | None = None
        # KFAC state
        self._layers: list[nn.Linear] = []
        self._kron_A: list[np.ndarray] = []
        self._kron_G: list[np.ndarray] = []
        self._kron_n: float = 1.0

    # ------------------------------------------------------------------ fitting
    def fit(self, X_cal: Any, y_cal: Any) -> LaplaceUQ:
        """Fit the posterior. Only a pass over ``(X_cal, y_cal)`` -- the trained weights are not touched."""
        t0 = time.perf_counter()
        Xc = _as_matrix(X_cal)
        yc = np.asarray(y_cal.detach().cpu().numpy() if hasattr(y_cal, "detach") else y_cal, dtype=np.float64).ravel()
        if Xc.shape[0] != yc.size:
            raise ValueError(f"X_cal has {Xc.shape[0]} rows but y_cal has {yc.size} values")
        pred = self._predict(Xc).ravel()
        resid = yc - pred
        sigma2 = self.config.noise_variance if self.config.noise_variance is not None else float(np.mean(resid ** 2))
        sigma2 = max(float(sigma2), 1e-12)
        if self.config.scope == "last_layer":
            self._fit_last_layer(Xc, sigma2)
        elif self.config.scope == "kron":
            self._fit_kron(Xc, sigma2)
        else:
            self._fit_diagonal(Xc, sigma2)
        if self.config.scope == "last_layer":
            n_par = self._sigma.shape[0]
        elif self.config.scope == "kron":
            n_par = int(sum((A.shape[0]) * G.shape[0] for A, G in zip(self._kron_A, self._kron_G, strict=True)))
        else:
            n_par = int(self._sigma_diag.size)
        self.fit_record = LaplaceFit(scope=self.config.scope, n_parameters=n_par, noise_variance=sigma2,
                                     prior_precision=self.config.prior_precision, n_fit_points=int(Xc.shape[0]),
                                     fit_time_s=time.perf_counter() - t0, feature_rms=self._feature_rms)
        return self

    def _design(self, X: np.ndarray) -> np.ndarray:
        """The last layer's design matrix, with the output scale folded in.

        For a hard-constrained ansatz ``out(x) = a(x) * (W phi(x) + b) + c(x)`` the derivative of the prediction with
        respect to ``W`` is ``a(x) * phi(x)``, not ``phi(x)``: the constraint *shrinks* the Jacobian wherever the
        ansatz is active and makes it exactly zero on the boundary. Folding ``a`` into the design is what makes the
        posterior width vanish there instead of reporting a full-width interval on a value the model reproduces
        exactly. With no ``output_scale`` this is the ordinary last-layer design.
        """
        Phi = self._features(X)
        if self.output_scale is not None:
            a = np.asarray(self.output_scale(X), dtype=np.float64).reshape(-1, 1)
            if a.shape[0] != Phi.shape[0]:
                raise ValueError(f"output_scale returned {a.shape[0]} values for {Phi.shape[0]} points")
            Phi = Phi * a
        return Phi

    def _fit_last_layer(self, Xc: np.ndarray, sigma2: float) -> None:
        Phi = self._design(Xc)
        rms = np.sqrt(np.mean(Phi ** 2, axis=0))
        rms[rms < 1e-12] = 1.0
        Phi = Phi / rms
        precision = self.config.prior_precision * np.eye(Phi.shape[1]) + (Phi.T @ Phi) / sigma2
        # the Fisher of a last layer is symmetric positive definite; solving is both stabler and cheaper than inv()
        cov = np.linalg.inv(precision)
        self._feature_rms, self._sigma = rms, 0.5 * (cov + cov.T)

    def _fit_diagonal(self, Xc: np.ndarray, sigma2: float) -> None:
        self._params = [p for p in self.model.parameters() if p.requires_grad]
        self._param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        n = Xc.shape[0] if self.config.max_fit_points is None else min(Xc.shape[0], self.config.max_fit_points)
        Xc = Xc[:n]
        acc = np.zeros(sum(p.numel() for p in self._params), dtype=np.float64)
        for i in range(Xc.shape[0]):
            g = self._gradient(Xc[i:i + 1])
            acc += g ** 2
        fisher = acc / max(Xc.shape[0], 1) / sigma2
        self._sigma_diag = 1.0 / (self.config.prior_precision + fisher)
        self._feature_rms = None

    def _fit_kron(self, Xc: np.ndarray, sigma2: float) -> None:
        """KFAC factors ``A_l = sum_n a_ln a_ln^T`` and ``G_l = sum_n g_ln g_ln^T / sigma^2``, then their inverses.

        Sums, not means, and the product divided by ``n``: the per-sample Fisher block is ``g g^T (x) a a^T``, so the
        Fisher of the whole split is ``sum_n g_n g_n^T (x) a_n a_n^T ~ (sum_n g g^T) (x) (sum_n a a^T) / n`` -- that
        ``1/n`` is exactly the step where a mean-vs-sum mix-up turns the predictive variance into ``1/n`` of the
        truth, which is how it was caught. With one output and one affine layer the factors are then exact and the
        predictive variance reproduces the closed-form last-layer posterior.

        The prior precision damps each factor (``A + lambda I``), the usual KFAC damping. That is not the same as
        adding ``lambda I`` to the full Fisher -- a Kronecker prior would need a third term -- and the benchmark
        reports what the simpler choice does instead of assuming it is harmless.
        """
        self._layers = [m for m in self.model.modules() if isinstance(m, nn.Linear)]
        if not self._layers:
            raise TypeError("scope='kron' needs at least one nn.Linear layer to factorise")
        n = Xc.shape[0] if self.config.max_fit_points is None else min(Xc.shape[0], self.config.max_fit_points)
        Xc = Xc[:n]
        A = [np.zeros((m.in_features + 1, m.in_features + 1), dtype=np.float64) for m in self._layers]
        G = [np.zeros((m.out_features, m.out_features), dtype=np.float64) for m in self._layers]
        for i in range(Xc.shape[0]):
            for k, (a, g) in enumerate(self._kron_point(Xc[i:i + 1])):
                A[k] += np.outer(a, a)
                G[k] += np.outer(g, g)
        lam = float(self.config.prior_precision)
        self._kron_n = float(Xc.shape[0])
        self._kron_A = [np.linalg.inv(Ak + lam * np.eye(Ak.shape[0])) for Ak in A]
        self._kron_G = [np.linalg.inv(Gk / max(sigma2, 1e-12) + lam * np.eye(Gk.shape[0])) for Gk in G]
        self._feature_rms = None

    def _kron_point(self, x_row: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per affine layer: its input (with the bias column) and ``d f / d output``, at one point.

        One backward pass gives every layer's output gradient, which is why KFAC costs the same as the diagonal
        Fisher and keeps correlations the diagonal throws away.
        """
        self.model.eval()
        got_in: list[Tensor] = []
        got_out: list[Tensor] = []

        def hook(_m: nn.Module, inputs: tuple, output: Tensor) -> None:
            got_in.append(inputs[0])
            got_out.append(output)

        handles = [m.register_forward_hook(hook) for m in self._layers]
        try:
            x = self._tensor(np.asarray(x_row, dtype=np.float64).reshape(1, -1))
            y = _prediction(self.model(x)).sum()
            grads = torch.autograd.grad(y, got_out, allow_unused=True)
        finally:
            for h in handles:
                h.remove()
        out = []
        for a, g in zip(got_in, grads, strict=True):
            aa = a.detach().cpu().numpy().astype(np.float64).reshape(-1)
            aa = np.concatenate([aa, [1.0]])                  # the bias is a column of ones in the design
            gg = np.zeros(aa.shape[0] - 1) if g is None else \
                g.detach().cpu().numpy().astype(np.float64).reshape(-1)
            out.append((aa, gg))
        return out

    # ------------------------------------------------------------------ internals
    def _tensor(self, X: np.ndarray) -> Tensor:
        p = next(self.model.parameters(), None)
        dtype = p.dtype if p is not None else torch.float32
        return torch.as_tensor(X, dtype=dtype)

    @torch.no_grad()
    def _predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        return _prediction(self.model(self._tensor(X))).detach().cpu().numpy()

    def _features(self, X: np.ndarray) -> np.ndarray:
        """Last-layer input features for ``X``, with the bias column appended (the last layer's own affine design)."""
        layer = last_linear_layer(self.model)
        captured: list[Tensor] = []

        def hook(_m: nn.Module, inputs: tuple) -> None:
            captured.append(inputs[0].detach())

        handle = layer.register_forward_pre_hook(hook)
        try:
            self._predict(X)
        finally:
            handle.remove()
        if not captured:  # pragma: no cover -- the hook always fires when the layer is on the path
            raise RuntimeError("the last layer was never called: is it on the model's forward path?")
        Phi = captured[0].cpu().numpy().astype(np.float64).reshape(X.shape[0], -1)
        return np.concatenate([Phi, np.ones((Phi.shape[0], 1))], axis=1)

    def _gradient(self, x: Any) -> np.ndarray:
        """``d f(x) / d theta`` for one input (array or tensor), flattened over every trainable parameter."""
        self.model.eval()
        arr = x.detach().cpu().numpy() if isinstance(x, Tensor) else np.asarray(x, dtype=np.float64)
        x = self._tensor(np.asarray(arr, dtype=np.float64)).clone().requires_grad_(True)
        y = _prediction(self.model(x)).sum()
        grads = torch.autograd.grad(y, self._params, retain_graph=False, allow_unused=True)
        return np.concatenate([(g if g is not None else torch.zeros_like(p)).reshape(-1).cpu().numpy()
                               for g, p in zip(grads, self._params, strict=True)]).astype(np.float64)

    # ------------------------------------------------------------------ prediction
    def variance(self, X: Any) -> np.ndarray:
        """Delta-method predictive variance of the output at each row of ``X``."""
        if self.fit_record is None:
            raise RuntimeError("call fit(X_cal, y_cal) before predicting an uncertainty")
        Xa = _as_matrix(X)
        if self.config.scope == "last_layer":
            Phi = self._design(Xa) / self._feature_rms
            return np.einsum("ij,jk,ik->i", Phi, self._sigma, Phi)
        if self.config.scope == "kron":
            out = np.empty(Xa.shape[0], dtype=np.float64)
            for i in range(Xa.shape[0]):
                total = 0.0
                for (a, g), Ainv, Ginv in zip(self._kron_point(Xa[i:i + 1]), self._kron_A, self._kron_G,
                                              strict=True):
                    # J = g a^T, and <J, G^-1 J A^-1> = (a^T A^-1 a) (g^T G^-1 g); the n undoes the 1/n in the
                    # Kronecker approximation of the split's Fisher
                    total += self._kron_n * float(a @ Ainv @ a) * float(g @ Ginv @ g)
                out[i] = total
            return out
        out = np.empty(Xa.shape[0], dtype=np.float64)
        for i in range(Xa.shape[0]):
            g = self._gradient(Xa[i:i + 1])
            out[i] = float(np.sum(g * g * self._sigma_diag))
        return out

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and standard deviation, each shaped like the model output (``(n,)`` for one field)."""
        Xa = _as_matrix(X)
        mean = self._predict(Xa)
        std = np.sqrt(np.maximum(self.variance(Xa), 0.0))
        shape = (Xa.shape[0],) if mean.ndim == 1 or mean.shape[1] == 1 else mean.shape
        return mean.reshape(shape[0]) if len(shape) == 1 else mean, std.reshape(shape)

    def intervals(self, X: Any, level: float = 0.9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(mean, lower, upper)`` of the central Gaussian interval at ``level``."""
        from scipy.stats import norm
        z = float(norm.ppf(0.5 + level / 2.0))
        mean, std = self.mean_std(X)
        return mean, mean - z * std, mean + z * std

    def coverage(self, X: Any, y: Any, level: float = 0.9) -> float:
        """Fraction of ``y`` inside the central ``level`` interval (measure it on data the fit never saw)."""
        _, lo, hi = self.intervals(X, level)
        t = np.asarray(y, dtype=np.float64).ravel()
        return float(np.mean((t >= lo.ravel()) & (t <= hi.ravel())))


@dataclass
class LaplaceHead:
    """The :class:`~pinneapple_analysis.uncertainty.heads.MeanStdHead` contract over a :class:`LaplaceUQ`.

    Kept here as a thin adapter so a Laplace estimate is interchangeable with the ensemble, MC-dropout, conformal
    and Gaussian-process heads built by ``build_head`` -- the benchmark swaps them without special-casing.
    """
    uq: LaplaceUQ
    level: float = 0.9
    name: str = "laplace"

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.uq.mean_std(X)

    def intervals(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.uq.intervals(X, self.level)

    def coverage(self, X: Any, y: Any) -> float:
        return self.uq.coverage(X, y, self.level)


def select_prior_precision(model: nn.Module, X_cal: Any, y_cal: Any, *,
                           scope: Literal["last_layer", "all", "kron"] = "last_layer",
                           grid: Any = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6),
                           n_folds: int = 2, output_scale: Callable[[np.ndarray], np.ndarray] | None = None,
                           max_fit_points: int | None = 256, seed: int = 0) -> tuple[float, list[dict[str, Any]]]:
    """Pick ``prior_precision`` by cross-validated Gaussian log-likelihood on the calibration split.

    ``lambda`` is a real hyperparameter, not a detail: too small and the Laplace width collapses (the posterior
    trusts ``n`` points that are not independent), too large and the prediction reverts to the prior. Leaving it at
    ``1.0`` and comparing Laplace against a method whose width was calibrated would measure the choice of ``lambda``,
    not the estimator -- so the benchmark tunes it here, on the calibration data only, and never on the test split.

    Returns ``(best_lambda, rows)`` where each row records the mean held-out log-likelihood of one candidate. The
    caller pays for the fits: ``n_folds * len(grid)`` posterior inversions, all on the calibration split.
    """
    Xc = _as_matrix(X_cal)
    yc = np.asarray(y_cal.detach().cpu().numpy() if hasattr(y_cal, "detach") else y_cal, dtype=np.float64).ravel()
    order = np.random.default_rng(seed).permutation(Xc.shape[0])
    folds = np.array_split(order, n_folds)
    rows: list[dict[str, Any]] = []
    best, best_ll = float(grid[0]), -np.inf
    for lam in grid:
        lls = []
        for i in range(n_folds):
            held = folds[i]
            fit_idx = np.concatenate([folds[j] for j in range(n_folds) if j != i])
            uq = LaplaceUQ(model, LaplaceConfig(scope=scope, prior_precision=float(lam),
                                                max_fit_points=max_fit_points), output_scale=output_scale)
            uq.fit(Xc[fit_idx], yc[fit_idx])
            _, std = uq.mean_std(Xc[held])
            pred = uq._predict(Xc[held]).reshape(-1)
            var = np.maximum(std.reshape(-1) ** 2, 1e-30)
            lls.append(float(np.mean(-0.5 * (np.log(2 * np.pi * var) + (yc[held] - pred) ** 2 / var))))
        score = float(np.mean(lls))
        rows.append({"prior_precision": float(lam), "cv_log_likelihood": score})
        if score > best_ll:
            best, best_ll = float(lam), score
    return best, rows


def scope_cost(config: LaplaceConfig, *, n_features: int, n_parameters: int) -> dict[str, Any]:
    """The size of the object each scope has to invert, before any data is touched.

    Reported by the benchmark next to the measured times: a reader comparing ``last_layer`` with ``all`` should see
    that the first inverts an ``(h+1)`` matrix exactly while the second keeps a ``d``-long diagonal and pays a
    backward pass per point instead.
    """
    if config.scope == "last_layer":
        return {"matrix": f"{n_features + 1}x{n_features + 1} dense inverse", "backward_per_point": 0}
    if config.scope == "kron":
        return {"matrix": "one Kronecker pair per affine layer (two small inverses)", "backward_per_point": 1}
    return {"matrix": f"{n_parameters}-long diagonal", "backward_per_point": 1}
