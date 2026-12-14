"""pinneapple_analysis.state_estimation -- Sequential state estimation
(data assimilation) building blocks.

Relocated from ``pinneapple_systems/digital_twin/assimilation/kalman.py``
(implementation code coupled to ``DigitalTwin`` only by its location in
the tree, not by its API) so any use case -- ``examples/``, other
``pinneapple_*`` packages, or standalone scripts -- can fuse a plain
physics model with streaming/batch sensor observations directly,
without building a full ``DigitalTwin``.
``pinneapple_systems/digital_twin/assimilation/kalman.py`` now contains
a thin re-export shim pointing back here (the same convention as
``pinneapple_models/registry.py``), so every existing caller keeps
working unchanged.

Sub-modules
-----------
kalman
    ``ExtendedKalmanFilter`` (linearized EKF, finite-difference or
    user-supplied Jacobians) and ``EnsembleKalmanFilter`` (stochastic
    EnKF for higher-dimensional / non-linear systems). Both drive a
    user-supplied state-transition ``f`` and observation operator ``h``
    through the classic predict -> observe -> update recursion over a
    time series of plain ``np.ndarray`` states and observations.
unscented
    ``UnscentedKalmanFilter`` (sigma points: no Jacobian and no sampling
    noise) and ``ParticleFilter`` (a full non-Gaussian belief, the only one
    that can be two modes wide).
estimator
    ``StateEstimator`` behind one name: pick the filter by ``"ekf"``,
    ``"ukf"``, ``"enkf"`` or ``"particle"``, run the stream, and get the
    states, the innovations and — when a truth is given — the error.
reference
    The exact posterior of a linear-Gaussian model, computed in closed form by one
    linear solve instead of a recursion, plus ``compare`` to state how far a filter is
    from it. A filter that only agrees with itself has not been checked; this is the
    independent answer to check it against.

Note
----
This is sequential/recursive *state* filtering, not to be confused
with ``pinneapple_analysis.inverse_problems.ensemble_kalman``'s
``EnsembleKalmanInversion`` / ``IteratedEKI`` (Ensemble Kalman
**Inversion**), a derivative-free *parameter* estimation technique that
iterates an ensemble to a converged parameter estimate rather than
filtering a state through time.
"""
from __future__ import annotations

from pinneapple_analysis.state_estimation.estimator import METHODS, EstimateReport, StateEstimator
from pinneapple_analysis.state_estimation.kalman import (
    EnsembleKalmanFilter,
    ExtendedKalmanFilter,
    enkf_analysis,
    gaspari_cohn,
)
from pinneapple_analysis.state_estimation.reference import (
    Comparison,
    LinearGaussian,
    Reference,
    compare,
    filter_trajectory,
    require_agreement,
    trajectory,
)
from pinneapple_analysis.state_estimation.unscented import ParticleFilter, UnscentedKalmanFilter

__all__ = [
    "ExtendedKalmanFilter",
    "EnsembleKalmanFilter",
    "UnscentedKalmanFilter",
    "ParticleFilter",
    "StateEstimator",
    "EstimateReport",
    "METHODS",
    "LinearGaussian",
    "Reference",
    "Comparison",
    "trajectory",
    "filter_trajectory",
    "compare",
    "require_agreement",
    "enkf_analysis",
    "gaspari_cohn",
]
