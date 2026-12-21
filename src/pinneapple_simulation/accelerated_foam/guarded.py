"""Residual-guarded pressure proposals for GuessServer."""
import numpy as np


class GuardedWarmStart:
    """Wrap a guesser or callable(system, previous) on uncoupled pressure systems.

    Try progressively damped corrections. Compare raw L1 residuals, equivalent
    to using a common OpenFOAM norm factor for both fields. Never skip the solve.
    """

    def __init__(self, predictor, *, min_gain=0.01):
        if not 0 <= min_gain < 1:
            raise ValueError("min_gain must be in [0, 1)")
        self.predictor = predictor
        self.min_gain = min_gain
        self.last = {}

    def guess(self, system, x_prev):
        x = np.asarray(x_prev, dtype=float).copy()
        self.last = {"accepted": False, "reason": "coupled"}
        if system.n_coupled:
            return x
        r = system.source - system.amul(x)
        baseline = np.abs(r).sum()
        self.last = {"accepted": False, "reason": "baseline", "before": float(baseline)}
        if not np.isfinite(baseline) or baseline == 0:
            return x
        try:
            predict = getattr(self.predictor, "guess", self.predictor)
            proposal = np.asarray(predict(system, x.copy()), dtype=float)
        except Exception as exc:
            self.last["reason"] = type(exc).__name__
            return x
        if proposal.shape != x.shape or not np.isfinite(proposal).all():
            self.last["reason"] = "invalid"
            return x
        self.last["reason"] = "insufficient gain"
        with np.errstate(over="ignore", invalid="ignore"):
            direction = proposal - x
            delta = system.amul(direction)
            fractions = (1.0, 0.5, 0.25, 0.125)
            fraction = min(fractions, key=lambda f: np.abs(r - f * delta).sum())
            candidate = x + fraction * direction
            if np.isfinite(candidate).all():
                residual = np.abs(system.source - system.amul(candidate)).sum()
                if residual < baseline * (1 - self.min_gain):
                    self.last.update(accepted=True, reason="improved", fraction=fraction, after=float(residual))
                    return candidate
        return x

    def update(self, x):
        if hasattr(self.predictor, "update"):
            self.predictor.update(x)
