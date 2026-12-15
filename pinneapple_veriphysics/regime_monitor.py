"""Online Bayesian regime monitoring (Adams & MacKay, arXiv:0710.3742).

Scalar Gaussian observations with normal-inverse-gamma prior. The reset
hypothesis assigns the current observation to the new segment.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegimeEvidence:
    change_probability: float
    run_length: int
    predictive_mean: float
    predictive_std: float
    requires_revalidation: bool


class BayesianRegimeMonitor:
    """Bounded-memory BOCPD; update with observations or physical residuals."""

    def __init__(self, hazard=0.01, mean=0., kappa=1., alpha=3.,
                 beta=1., max_run=512, threshold=0.5):
        if not (0 < hazard < 1 and kappa > 0 and alpha > 1
                and beta > 0 and max_run >= 2 and 0 < threshold < 1):
            raise ValueError("Invalid BOCPD configuration")
        if not all(map(math.isfinite, (hazard, mean, kappa, alpha, beta, threshold))):
            raise ValueError("Non-finite configuration")
        self.hazard, self.max_run, self.threshold = hazard, int(max_run), threshold
        self.prior = np.array([mean, kappa, alpha, beta], dtype=float)
        self.reset()

    def reset(self):
        self.states = self.prior[None, :].copy()
        self.log_weights = np.array([0.])
        self.count = 0

    @staticmethod
    def _log_predict(x, states):
        m, k, a, b = states.T
        scale2 = b * (k + 1) / (a * k)
        return (np.array([math.lgamma(v + .5) - math.lgamma(v) for v in a])
                - .5 * np.log(2 * a * np.pi * scale2)
                - (a + .5) * np.log1p((x - m)**2 / (2 * a * scale2)))

    @staticmethod
    def _update(x, states):
        m, k, a, b = states.T
        return np.column_stack(((k*m+x)/(k+1), k+1, a+.5,
                                b+k*(x-m)**2/(2*(k+1))))

    def forecast(self):
        """One-step mixture moments, including a possible new regime."""
        states = np.vstack((self.prior, self.states))
        weights = np.r_[self.hazard, (1-self.hazard)*np.exp(self.log_weights)]
        m, k, a, b = states.T
        mean = float(weights @ m)
        variance = float(weights @ (b*(k+1)/(k*(a-1))+(m-mean)**2))
        return mean, math.sqrt(variance)

    def update(self, observation):
        x = float(observation)
        if not math.isfinite(x):
            raise ValueError("Observation must be finite")
        if self.count == 0:
            self.states = self._update(x, self.prior[None, :])
            self.log_weights = np.array([0.])
            probability = 0.
        else:
            reset = math.log(self.hazard) + self._log_predict(x, self.prior[None, :])[0]
            growth = (self.log_weights + math.log1p(-self.hazard)
                      + self._log_predict(x, self.states))
            logs = np.r_[reset, growth][:self.max_run]
            states = np.vstack((self.prior, self.states))[:self.max_run]
            norm = np.logaddexp.reduce(logs)
            self.log_weights = logs - norm
            self.states = self._update(x, states)
            probability = float(np.exp(self.log_weights[0]))
        self.count += 1
        mean, std = self.forecast()
        return RegimeEvidence(probability, int(np.argmax(self.log_weights))+1,
                              mean, std, probability >= self.threshold)

    def update_residual(self, observed, predicted, scale=1.):
        """Monitor standardized residuals; alerts are not physical violations."""
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        return self.update((float(observed)-float(predicted))/scale)
