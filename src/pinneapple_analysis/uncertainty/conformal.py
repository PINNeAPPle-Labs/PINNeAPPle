"""Split Conformal Prediction for regression.

Split conformal prediction provides *distribution-free*, *finite-sample* valid
marginal coverage for exchangeable calibration and test scores with enough
calibration points. Chronological splits alone do not imply exchangeability.

References
----------
Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a
Random World*. Springer.

Angelopoulos, A. N. & Bates, S. (2022). *A Gentle Introduction to Conformal
Prediction and Distribution-Free Uncertainty Quantification*.
arXiv:2107.07511.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor


def _conformal_quantile(scores: Tensor, alpha: float) -> float:
    """Compute the exact finite-sample conformal quantile of *scores*.

    This is the k-th order statistic of the ``n`` calibration scores, with
    ``k = ceil((n + 1) * (1 - alpha))`` clipped to ``n`` -- the finite-sample
    corrected conformal quantile of Angelopoulos & Bates (2022), Eq. (3).

    This is deliberately NOT the same as calling ``np.quantile``/
    ``torch.quantile`` at level ``(1-alpha)*(1+1/n)`` with default linear
    interpolation: that interpolates *between* order statistics, which for
    small ``n`` (exactly where a finite-sample correction matters most)
    silently returns a value *below* the correct order statistic and
    understates the interval -- breaking the distribution-free coverage
    guarantee that is conformal prediction's entire point. E.g. n=15,
    alpha=0.1: the correct k = ceil(16*0.9) = 15 = n, i.e. the quantile must
    be the *maximum* calibration score; linear interpolation at level 0.96
    instead returns a value strictly below the maximum.

    Parameters
    ----------
    scores:
        Non-conformity scores, shape ``(n_cal,)``.
    alpha:
        Miscoverage level; e.g. ``0.1`` targets 90 % coverage.

    Returns
    -------
    float
        Calibrated quantile value (the prediction interval half-width).
    """
    n = scores.numel()
    if n == 0:
        raise ValueError("scores must contain at least one calibration point")
    k = min(math.ceil((n + 1) * (1.0 - alpha)), n)
    # float64 scores stay float64: rounding to float32 can put the quantile below the order statistic it must equal
    sorted_scores, _ = torch.sort(scores if scores.is_floating_point() else scores.float())
    return float(sorted_scores[k - 1])


def conformal_quantile(scores: Any, alpha: float) -> float:
    """The split-conformal quantile of any array of non-conformity scores (NumPy, list or tensor): the
    ``ceil((n + 1)(1 - alpha))``-th smallest score, clipped to the largest (see ``_conformal_quantile``).

    A new score exchangeable with the ``n`` calibration scores exceeds it with probability at most ``alpha``
    when ``ceil((n + 1)(1 - alpha)) <= n``; ``conformal_quantile_valid`` says whether ``n`` is large enough.
    """
    t = torch.as_tensor(scores)
    return _conformal_quantile(t.reshape(-1).double() if not t.is_floating_point() else t.reshape(-1), alpha)


def conformal_quantile_valid(n: int, alpha: float) -> bool:
    """True when ``n`` calibration scores are enough for the finite-sample guarantee at level ``alpha``
    (``n >= ceil(1 / alpha) - 1``); otherwise the quantile is clipped to the largest score and the guarantee
    does not hold."""
    return math.ceil((n + 1) * (1.0 - alpha)) <= n


class ConformalPredictor:
    """Split conformal predictor for regression tasks.

    Given a calibration set ``(x_cal, y_cal)`` and a coverage level
    ``1 - alpha``, :meth:`calibrate` computes the smallest prediction-interval
    half-width that achieves the target marginal coverage.

    :meth:`predict` then returns symmetric prediction intervals
    ``[y_hat - q, y_hat + q]`` for new inputs.

    Parameters
    ----------
    model:
        Any callable ``f: Tensor -> Tensor`` that returns point predictions.
        Typically a trained ``nn.Module``.
    alpha:
        Miscoverage level.  The predictor targets ``(1 - alpha)`` marginal
        coverage.  Must be in ``(0, 1)``.

    Raises
    ------
    ValueError
        If *alpha* is not in ``(0, 1)``.

    Examples
    --------
    >>> cp = ConformalPredictor(model, alpha=0.1)
    >>> cp.calibrate(x_cal, y_cal)
    >>> y_pred, lower, upper = cp.predict(x_test)
    >>> cov = cp.coverage(x_test, y_test)
    >>> print(f"Empirical coverage: {cov:.3f}")  # should be ≈ 0.90
    """

    def __init__(self, model: Callable[[Tensor], Tensor], alpha: float = 0.1) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(
                f"alpha must be in (0, 1); got {alpha}."
            )
        self.model = model
        self.alpha = alpha
        self._quantile: float | None = None
        self._n_cal: int | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_calibrated(self) -> bool:
        """``True`` after :meth:`calibrate` has been called successfully."""
        return self._quantile is not None

    @property
    def quantile(self) -> float:
        """Calibrated prediction-interval half-width.

        Raises
        ------
        RuntimeError
            If the predictor has not been calibrated yet.
        """
        if self._quantile is None:
            raise RuntimeError(
                "ConformalPredictor has not been calibrated. "
                "Call calibrate(x_cal, y_cal) first."
            )
        return self._quantile

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    @torch.no_grad()
    def calibrate(self, x_cal: Tensor, y_cal: Tensor) -> None:
        """Compute non-conformity scores on the calibration set.

        Stores the ``(1 - alpha)`` quantile of the absolute residuals as the
        prediction-interval half-width for future calls to :meth:`predict`.

        Parameters
        ----------
        x_cal:
            Calibration inputs, shape ``(n_cal, ...)``.
        y_cal:
            Calibration targets, shape ``(n_cal, ...)`` or ``(n_cal,)``.
            Must be broadcastable against the model's output shape.

        Notes
        -----
        The non-conformity score used here is the per-sample L∞ (max absolute)
        residual across output dimensions, which yields a single scalar score
        per sample regardless of output dimensionality.
        """
        device = x_cal.device
        if isinstance(self.model, torch.nn.Module):
            self.model.eval()
            self.model.to(device)

        y_hat = self.model(x_cal)
        if hasattr(y_hat, "y"):
            # Unwrap ModelOutput/PINNOutput-style wrapper dataclasses.
            y_hat = y_hat.y
        y_hat = y_hat.detach()
        y_cal_d = y_cal.to(device).detach()

        # Flatten output dims and take the max absolute residual per sample.
        residuals = (y_hat - y_cal_d).abs()
        if residuals.dim() > 1:
            scores = residuals.flatten(start_dim=1).max(dim=1).values
        else:
            scores = residuals

        self._quantile = _conformal_quantile(scores, self.alpha)
        self._n_cal = x_cal.shape[0]

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self, x: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return point prediction and calibrated prediction intervals.

        Parameters
        ----------
        x:
            Test inputs, shape ``(N, ...)``.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            ``(y_pred, lower, upper)`` where each tensor has the same shape as
            the model output for *x*.

        Raises
        ------
        RuntimeError
            If the predictor has not been calibrated.
        """
        q = self.quantile  # Raises if not calibrated.

        device = x.device
        if isinstance(self.model, torch.nn.Module):
            self.model.eval()
            self.model.to(device)

        y_pred = self.model(x)
        if hasattr(y_pred, "y"):
            # Unwrap ModelOutput/PINNOutput-style wrapper dataclasses.
            y_pred = y_pred.y
        y_pred = y_pred.detach()
        q_tensor = torch.tensor(q, dtype=y_pred.dtype, device=device)
        lower = y_pred - q_tensor
        upper = y_pred + q_tensor
        return y_pred, lower, upper

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def coverage(self, x_test: Tensor, y_test: Tensor) -> float:
        """Compute empirical marginal coverage on a held-out test set.

        Coverage is defined as the fraction of test samples for which the true
        target falls within the prediction interval on **all** output
        dimensions simultaneously.

        Parameters
        ----------
        x_test:
            Test inputs, shape ``(N, ...)``.
        y_test:
            Ground-truth targets, shape ``(N, ...)`` or ``(N,)``.

        Returns
        -------
        float
            Empirical coverage in ``[0, 1]``.
        """
        _y_pred, lower, upper = self.predict(x_test)
        y_test_d = y_test.to(lower.device).detach()

        # A sample is covered if y is in [lower, upper] for all dimensions.
        covered = (y_test_d >= lower) & (y_test_d <= upper)
        if covered.dim() > 1:
            # All output dims must be covered.
            covered = covered.all(dim=1)
        return float(covered.float().mean().item())

    def __repr__(self) -> str:  # pragma: no cover
        status = (
            f"quantile={self._quantile:.4g}, n_cal={self._n_cal}"
            if self.is_calibrated
            else "not calibrated"
        )
        return f"ConformalPredictor(alpha={self.alpha}, {status})"

