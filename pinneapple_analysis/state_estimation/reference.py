"""An independent solution to compare a filter against, not a second run of the same recursion.

The filters in this package are recursions: a step that is wrong in a way that repeats itself
looks consistent when compared with itself, and "the error against the truth is small on one
noisy sample" is not evidence that the recursion is right. What is needed is a *different*
route to the same posterior.

For a linear-Gaussian model there is one. The posterior of the whole trajectory
``x_0 ... x_T`` given ``y_0 ... y_{T-1}`` is Gaussian, and its precision (information) matrix is
block tridiagonal: the prior contributes ``P0^-1`` to the first block, each transition
``x_{t+1} = F x_t + B u_t + w_t`` contributes ``[-F, I]^T Q^-1 [-F, I]`` to the ``(t, t+1)``
block and its neighbours, and each observation ``y_t = H x_t + v_t`` contributes
``H^T R^-1 H``. Solving that one linear system gives the exact posterior means; inverting it
gives the exact marginal covariances. No prediction, no gain, no Joseph form -- algebraically
unrelated to the filter.

So :func:`trajectory` is the reference, :func:`filter_trajectory` drives the library's own
:class:`~pinneapple_analysis.state_estimation.kalman.ExtendedKalmanFilter` through the same
data, and :func:`compare` states the difference. When the two agree to roundoff the recursion
is right; when they do not, the recursion is wrong and the reference says where.

The reference costs one dense solve of size ``(T+1) * n_state``, so it is for checking, not for
running: at ``T = 400`` and ``n = 3`` the matrix is 1203 x 1203, which is still fine, but the
point of a filter is that it never builds it.

Missing observations are a first-class case on both sides: a row that is NaN is not an
observation, so the reference omits its contribution and the filter skips its update (predict
only). That is the same statement the filter makes for a sensor that went quiet, and it is what
makes a gappy real stream comparable with a reference at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "LinearGaussian",
    "Reference",
    "Comparison",
    "trajectory",
    "filter_trajectory",
    "compare",
    "require_agreement",
]


class ReferenceDisagreement(AssertionError):
    """The filter and the exact posterior differ by more than the tolerance."""


@dataclass(frozen=True)
class LinearGaussian:
    """A linear-Gaussian state-space model, the one case where the exact posterior is known.

    ``x_{t+1} = F x_t + B u_t + w_t``, ``w_t ~ N(0, Q)`` and ``y_t = H x_t + v_t``,
    ``v_t ~ N(0, R)``. ``control`` is ``(T, n_control)``: ``u_t`` is the input applied on the
    transition into state ``t + 1``, matching the order the filters step in.
    """

    F: np.ndarray
    H: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    B: np.ndarray | None = None
    control: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("F", "H", "Q", "R"):
            object.__setattr__(self, name, np.atleast_2d(np.asarray(getattr(self, name), dtype=np.float64)))
        n, m = self.F.shape[0], self.H.shape[0]
        if self.F.shape != (n, n):
            raise ValueError(f"F must be square, got {self.F.shape}")
        if self.H.shape[1] != n:
            raise ValueError(f"H must be ({m}, {n}), got {self.H.shape}")
        if self.Q.shape != (n, n):
            raise ValueError(f"Q must be ({n}, {n}), got {self.Q.shape}")
        if self.R.shape != (m, m):
            raise ValueError(f"R must be ({m}, {m}), got {self.R.shape}")
        if self.B is not None:
            B = np.atleast_2d(np.asarray(self.B, dtype=np.float64))
            if B.shape[0] != n:
                raise ValueError(f"B must have {n} rows, got {B.shape}")
            object.__setattr__(self, "B", B)
        if self.control is not None:
            object.__setattr__(self, "control", np.atleast_2d(np.asarray(self.control, dtype=np.float64)))

    @property
    def n_state(self) -> int:
        return self.F.shape[0]

    @property
    def n_obs(self) -> int:
        return self.H.shape[0]

    def _input(self, t: int) -> np.ndarray:
        """``B u_t``: the drift added on the transition out of state ``t``."""
        if self.B is None or self.control is None:
            return np.zeros(self.n_state)
        u = self.control[min(t, len(self.control) - 1)]
        return self.B @ u


@dataclass
class Reference:
    """The exact posterior of a trajectory: means and marginal covariances, from the batch solve."""

    mean: np.ndarray  # (T + 1, n_state); index 0 is the prior, index t+1 is after y_t
    cov: np.ndarray  # (T + 1, n_state, n_state)
    precision: np.ndarray  # the joint information matrix, kept for symmetry/conditioning checks
    n_observed: int = 0
    n_missing: int = 0

    @property
    def n_steps(self) -> int:
        return self.mean.shape[0] - 1

    def conditioning(self) -> float:
        """Condition number of the joint precision: how trustworthy this reference is numerically."""
        return float(np.linalg.cond(self.precision))

    def is_positive_definite(self, tol: float = 1e-10) -> bool:
        w = np.linalg.eigvalsh(0.5 * (self.precision + self.precision.T))
        return bool(w.min() > tol * max(1.0, float(w.max())))


def _cov_inverse(name: str, cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(cov)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - only on a singular covariance
        raise ValueError(f"{name} is singular; the posterior is not defined") from exc


def _assemble(
    model: LinearGaussian, ys: np.ndarray, x0: np.ndarray, P0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Joint precision and information vector of the whole trajectory, plus the observation counts."""
    n, T = model.n_state, ys.shape[0]
    size = (T + 1) * n
    precision = np.zeros((size, size), dtype=np.float64)
    information = np.zeros(size, dtype=np.float64)

    # prior: x_0 ~ N(x0, P0)
    P0i = _cov_inverse("P0", P0)
    precision[:n, :n] += P0i
    information[:n] += P0i @ x0

    # transitions: x_{t+1} - F x_t - B u_t ~ N(0, Q)
    Qinv = _cov_inverse("Q", model.Q)
    F, Ft = model.F, model.F.T
    for t in range(T):
        a, b = t * n, (t + 1) * n
        precision[a:a + n, a:a + n] += Ft @ Qinv @ F
        precision[a:a + n, b:b + n] += -Ft @ Qinv
        precision[b:b + n, a:a + n] += -Qinv @ F
        precision[b:b + n, b:b + n] += Qinv
        c = model._input(t)
        if np.any(c):
            information[a:a + n] += -Ft @ Qinv @ c
            information[b:b + n] += Qinv @ c

    # observations: y_t = H x_{t+1} + v_t, independently per component
    n_observed = n_missing = 0
    for t in range(T):
        rows = np.flatnonzero(np.isfinite(ys[t]))
        if rows.size == 0:
            n_missing += 1
            continue
        n_observed += 1
        Hr = model.H[rows]
        Rr = model.R[np.ix_(rows, rows)]
        Rinv = _cov_inverse("R", Rr)
        blk = (t + 1) * n
        precision[blk:blk + n, blk:blk + n] += Hr.T @ Rinv @ Hr
        information[blk:blk + n] += Hr.T @ Rinv @ ys[t][rows]
    return precision, information, n_observed, n_missing


def trajectory(
    model: LinearGaussian,
    observations: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray | None = None,
    *,
    mode: str = "filter",
) -> Reference:
    """The exact posterior of the trajectory, by linear solves -- no prediction, no gain.

    Parameters
    ----------
    model:
        The dynamics and observation operators.
    observations:
        ``(T, n_obs)``. A NaN entry marks a component that was not measured at that step; a row
        that is NaN throughout is a step with no observation at all.
    x0, P0:
        The prior on ``x_0``. ``P0`` defaults to the identity.
    mode:
        ``"filter"`` (default) conditions entry ``t + 1`` on ``y_0 .. y_t`` only, which is what
        a filter produces. ``"smoother"`` conditions every entry on every observation, which is
        what an RTS or batch smoother produces. They are different posteriors; comparing a
        filter against the smoothed marginal is a comparison of two right answers to two
        different questions, and it fails.

    Returns
    -------
    Reference
        Means ``(T + 1, n)`` indexed so that entry ``t + 1`` is the posterior after
        ``observations[t]``, exactly the order :func:`filter_trajectory` returns; entry 0 is the
        prior in ``"filter"`` mode.

    Notes
    -----
    In ``"filter"`` mode the prefix problem is assembled again for every step: a leading
    submatrix of the joint precision is the *conditional* given the later states, not their
    marginal, and the two differ. That costs ``T`` dense solves of growing size, so this is a
    way to check a filter, not a way to run one.
    """
    if mode not in ("filter", "smoother"):
        raise ValueError(f"mode must be 'filter' or 'smoother', got {mode!r}")
    n = model.n_state
    ys = np.atleast_2d(np.asarray(observations, dtype=np.float64))
    if ys.shape[1] != model.n_obs:
        ys = ys.reshape(len(ys), model.n_obs)
    T = ys.shape[0]
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    if x0.size != n:
        raise ValueError(f"x0 must have {n} entries, got {x0.size}")
    P0 = np.eye(n) if P0 is None else np.asarray(P0, dtype=np.float64)
    if P0.shape != (n, n):
        raise ValueError(f"P0 must be ({n}, {n}), got {P0.shape}")

    precision, information, n_observed, n_missing = _assemble(model, ys, x0, P0)

    if mode == "smoother":
        full = np.linalg.inv(precision)
        mean = np.linalg.solve(precision, information).reshape(T + 1, n)
        cov = np.stack([full[i * n:(i + 1) * n, i * n:(i + 1) * n] for i in range(T + 1)])
    else:
        mean, cov = np.empty((T + 1, n)), np.empty((T + 1, n, n))
        # entry 0 is the prior itself: the prefix problem that includes y_0 also carries
        # information backwards into x_0, which is the smoothed answer, not the filter's.
        mean[0], cov[0] = x0, P0
        for t in range(T):
            lam, eta, _, _ = _assemble(model, ys[:t + 1], x0, P0)
            mean[t + 1] = np.linalg.solve(lam, eta)[-n:]
            cov[t + 1] = np.linalg.inv(lam)[-n:, -n:]
    return Reference(mean=mean, cov=cov, precision=precision,
                     n_observed=n_observed, n_missing=n_missing)


def filter_trajectory(
    model: LinearGaussian,
    observations: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray | None = None,
    *,
    method: str = "ekf",
) -> Reference:
    """Run the library's filter over the same data, in the same order, for comparison.

    ``method="ekf"`` on a linear model is the Kalman filter with finite-difference Jacobians,
    so this also checks the Jacobians. The observation operator is restricted per step to the
    rows that were measured, and a step with nothing measured does a prediction only.
    """
    from .estimator import StateEstimator

    n, m = model.n_state, model.n_obs
    ys = np.atleast_2d(np.asarray(observations, dtype=np.float64)).reshape(-1, m)
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    P0 = np.eye(n) if P0 is None else np.asarray(P0, dtype=np.float64)

    rows: list[np.ndarray] = [np.arange(m)]
    offset = {"t": 0}

    def transition(x: np.ndarray) -> np.ndarray:
        return model.F @ x + model._input(offset["t"])

    def observation(x: np.ndarray) -> np.ndarray:
        return model.H[rows[0]] @ x

    est = StateEstimator(
        method, n_state=n, n_obs=m, f=transition, h=observation, Q=model.Q, R=model.R,
        F_jac=lambda _x: model.F, H_jac=lambda _x: model.H[rows[0]],
    )
    est.initialize(x0, P0)
    filt = est.filter

    means = [np.asarray(x0, dtype=np.float64).copy()]
    covs = [np.asarray(P0, dtype=np.float64).copy()]
    for t, y in enumerate(ys):
        offset["t"] = t
        present = np.flatnonzero(np.isfinite(y))
        rows[0] = present
        filt.R = model.R[np.ix_(present, present)] if present.size else np.zeros((0, 0))
        if present.size == 0:
            filt.predict()
        else:
            est.step(y[present])
        means.append(est.state.copy())
        covs.append(np.asarray(filt.P, dtype=np.float64).copy())
    return Reference(mean=np.array(means), cov=np.array(covs),
                     precision=np.zeros((0, 0)), n_observed=0, n_missing=0)


@dataclass
class Comparison:
    """What the filter and the exact posterior disagree by, in state and in covariance."""

    max_state_error: float
    max_cov_error: float
    worst_step: int
    tolerance: float
    n_steps: int
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.max_state_error <= self.tolerance and self.max_cov_error <= self.tolerance

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_state_error": self.max_state_error,
            "max_cov_error": self.max_cov_error,
            "worst_step": self.worst_step,
            "tolerance": self.tolerance,
            "n_steps": self.n_steps,
            "passed": self.passed,
            "notes": list(self.notes),
        }

    def describe(self) -> str:
        verdict = "agrees" if self.passed else "DISAGREES"
        return (
            f"filter {verdict} with the exact posterior over {self.n_steps} steps: "
            f"state {self.max_state_error:.3e}, covariance {self.max_cov_error:.3e} "
            f"(tolerance {self.tolerance:.1e}, worst at step {self.worst_step})"
        )

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.describe()


def compare(filtered: Reference, exact: Reference, *, tolerance: float = 1e-8) -> Comparison:
    """Difference between a filter's trajectory and the exact one.

    Compares every posterior mean and every marginal covariance entry; the tolerance is
    absolute, which is the right scale for a linear model because both sides solve the same
    normal equations and only roundoff separates them.
    """
    if filtered.mean.shape != exact.mean.shape:
        raise ValueError(f"trajectory shapes differ: {filtered.mean.shape} vs {exact.mean.shape}")
    state_err = np.abs(filtered.mean - exact.mean)
    cov_err = np.abs(filtered.cov - exact.cov)
    per_step = np.maximum(state_err.max(axis=1), cov_err.reshape(len(cov_err), -1).max(axis=1))
    notes = []
    if not exact.n_missing and not filtered.n_missing:
        notes.append("no missing observations")
    else:
        notes.append(f"{exact.n_missing} step(s) had no observation; both sides skipped the update")
    return Comparison(
        max_state_error=float(state_err.max()) if state_err.size else 0.0,
        max_cov_error=float(cov_err.max()) if cov_err.size else 0.0,
        worst_step=int(np.argmax(per_step)) if per_step.size else 0,
        tolerance=float(tolerance),
        n_steps=exact.n_steps,
        notes=notes,
    )


def require_agreement(comparison: Comparison) -> Comparison:
    """Raise unless the filter reproduced the exact posterior."""
    if not comparison.passed:
        raise ReferenceDisagreement(comparison.describe())
    return comparison
