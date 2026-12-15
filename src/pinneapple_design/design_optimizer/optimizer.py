from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .pareto import crowding_distance, fast_non_dominated_sort
from .survivors import TRUST_LEVELS, TrustVerdict, constrained_select, trust_aware_survivors

# ---------------------------------------------------------------------------
# Parameter space (canonical location — pinneapple_geom.optimize.loop re-exports)
# ---------------------------------------------------------------------------


@dataclass
class ParamSpace:
    """Box-bounded design parameter space."""
    bounds: dict[str, tuple[float, float]]
    x0: dict[str, float]

    def clip(self, x: dict[str, float]) -> dict[str, float]:
        out = {}
        for k, v in x.items():
            lo, hi = self.bounds[k]
            out[k] = float(np.clip(v, lo, hi))
        return out


@dataclass
class OptState:
    """Snapshot of optimizer state at one iteration."""
    step: int
    best_x: dict[str, float]
    best_y: float
    last_x: dict[str, float]
    last_y: float


# ---------------------------------------------------------------------------
# Optimizer configuration
# ---------------------------------------------------------------------------


@dataclass
class DesignOptimizerConfig:
    """Unified configuration for all design optimizer back-ends.

    Attributes
    ----------
    method:
        Optimization engine: ``"gradient"``, ``"bayesian"``, or
        ``"evolutionary"``.
    n_iters:
        Total number of optimization iterations.
    lr:
        Learning rate (used by the gradient optimizer).
    grad_optimizer:
        Sub-method for gradient optimization: ``"adam"`` or ``"lbfgs"``.
    grad_clip:
        Gradient norm clipping threshold (0 = disabled).
    n_initial_random:
        Number of random evaluations before Bayesian optimization starts.
    acquisition:
        Acquisition function: ``"ei"`` (expected improvement) or ``"ucb"``.
    xi:
        Exploration parameter for the EI acquisition.
    kappa:
        UCB trade-off coefficient.
    population_size:
        Evolutionary optimizer population size.
    sigma0:
        CMA-ES initial step size.
    mutation_std:
        Standard deviation for GA mutation (fallback when ``cma`` is absent).
    crossover_rate:
        Probability of crossover for GA fallback.
    """

    method: str = "gradient"
    n_iters: int = 100
    lr: float = 1e-3
    # Gradient
    grad_optimizer: str = "adam"
    grad_clip: float = 1.0
    # Bayesian
    n_initial_random: int = 10
    acquisition: str = "ei"
    xi: float = 0.01
    kappa: float = 2.0
    # Evolutionary
    population_size: int = 30
    sigma0: float = 0.3
    mutation_std: float = 0.1
    crossover_rate: float = 0.7


# ---------------------------------------------------------------------------
# Gradient optimizer
# ---------------------------------------------------------------------------


class GradientDesignOptimizer:
    """Single-step gradient-based design optimizer.

    Maintains ``theta`` as an ``nn.Parameter`` and applies one Adam or
    L-BFGS update per call to :meth:`step`.

    Parameters
    ----------
    theta_init:
        Initial design-parameter vector (1-D numpy array).
    cfg:
        Optimizer configuration.
    """

    def __init__(self, theta_init: np.ndarray, cfg: DesignOptimizerConfig) -> None:
        import torch
        import torch.nn as nn

        self.cfg = cfg
        self._theta = nn.Parameter(
            torch.from_numpy(theta_init.astype(np.float32)).clone()
        )

        if cfg.grad_optimizer == "lbfgs":
            self._opt = torch.optim.LBFGS(
                [self._theta],
                lr=cfg.lr,
                max_iter=20,
                line_search_fn="strong_wolfe",
            )
        else:
            self._opt = torch.optim.Adam([self._theta], lr=cfg.lr)

    # ------------------------------------------------------------------

    def step(
        self,
        surrogate: object,
        objective: object,
        constraints: object | None,
        theta_np: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Perform one gradient update and return the new theta and loss value.

        Parameters
        ----------
        surrogate:
            :class:`~pinneapple_design_opt.surrogate.PhysicsSurrogate` instance.
        objective:
            :class:`~pinneapple_design_opt.objective.ObjectiveBase` instance.
        constraints:
            Optional :class:`~pinneapple_design_opt.constraints.ConstraintSet`.
        theta_np:
            Current parameter vector; used to warm-start ``self._theta``
            when called from the pipeline.

        Returns
        -------
        tuple
            ``(new_theta_np, objective_value)``
        """
        import torch

        with torch.no_grad():
            self._theta.copy_(torch.from_numpy(theta_np.astype(np.float32)))

        cfg = self.cfg

        def _closure() -> torch.Tensor:
            self._opt.zero_grad()
            u = surrogate.model(self._theta.unsqueeze(0)).squeeze(0)
            loss = objective(self._theta, u)
            if constraints is not None:
                loss = loss + constraints.total_penalty(self._theta, u)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([self._theta], cfg.grad_clip)
            return loss

        if isinstance(self._opt, torch.optim.LBFGS):
            loss_val = self._opt.step(_closure)
        else:
            loss_val = _closure()
            self._opt.step()

        new_theta = self._theta.detach().cpu().numpy().copy()
        obj_val = float(loss_val.item()) if loss_val is not None else float("nan")
        return new_theta, obj_val


# ---------------------------------------------------------------------------
# Pure-numpy squared-exponential GP (no sklearn required)
# ---------------------------------------------------------------------------


class _NumpyGP:
    """Minimal squared-exponential Gaussian process regressor.

    Uses a scalar length-scale estimated from the data range and a nugget
    for numerical stability.  Sufficient for acquisition-function evaluation
    when sklearn is unavailable.
    """

    def __init__(self, noise: float = 1e-4) -> None:
        self.noise = noise
        self._X: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._length_scale: float = 1.0

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # Squared-exponential kernel; broadcast over rows.
        diff = A[:, None, :] - B[None, :, :]          # (n, m, d)
        sq_dist = np.sum(diff ** 2, axis=-1)           # (n, m)
        return np.exp(-0.5 * sq_dist / self._length_scale ** 2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n, d = X.shape
        # Median heuristic for the length scale.
        if n > 1:
            diffs = X[:, None, :] - X[None, :, :]
            sq_dists = np.sum(diffs ** 2, axis=-1)
            median_sq = float(np.median(sq_dists[sq_dists > 0])) if np.any(sq_dists > 0) else 1.0
            self._length_scale = max(math.sqrt(median_sq / 2.0), 1e-3)

        self._X = X.copy()
        K = self._kernel(X, X) + self.noise * np.eye(n)

        # Cholesky solve for numerical stability.
        try:
            L = np.linalg.cholesky(K)
            self._alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
            self._L = L
        except np.linalg.LinAlgError:
            # Fall back to direct solve when Cholesky fails.
            self._alpha = np.linalg.solve(K, y)
            self._L = None

    def predict(self, X_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) predictions for *X_new*."""
        K_s = self._kernel(X_new, self._X)           # (m, n)
        mu = K_s @ self._alpha

        K_ss = np.ones(len(X_new))                    # diag of k(X*, X*)
        if self._L is not None:
            v = np.linalg.solve(self._L, K_s.T)       # (n, m)
            var = K_ss - np.sum(v ** 2, axis=0)
        else:
            K = self._kernel(self._X, self._X) + self.noise * np.eye(len(self._X))
            Kinv_Ks_T = np.linalg.solve(K, K_s.T)      # (n, m)
            # Per-point variance is the diagonal of K_s @ K^-1 @ K_s.T, not
            # its row sums -- extract it without forming the full (m, m)
            # matrix (mirrors the Cholesky path's np.sum(v**2, axis=0)).
            var = K_ss - np.sum(K_s * Kinv_Ks_T.T, axis=1)

        std = np.sqrt(np.maximum(var, 0.0))
        return mu, std


# ---------------------------------------------------------------------------
# Bayesian optimizer
# ---------------------------------------------------------------------------


class BayesianDesignOptimizer:
    """Sequential model-based optimizer using a Gaussian process surrogate.

    Prefers ``sklearn.gaussian_process.GaussianProcessRegressor`` when
    available; falls back to :class:`_NumpyGP` otherwise.

    Parameters
    ----------
    cfg:
        Optimizer configuration.
    seed:
        Random seed for reproducible random proposals.
    """

    def __init__(self, cfg: DesignOptimizerConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(int(seed))
        self._gp_seed = int(seed)
        self.X_obs: list[np.ndarray] = []
        self.y_obs: list[float] = []
        self.Y_obs: list[np.ndarray] = []
        self._penalties: list[float] = []
        self._gp: object | None = None
        self._use_sklearn = False

        try:
            from sklearn.gaussian_process import GaussianProcessRegressor  # type: ignore
            from sklearn.gaussian_process.kernels import Matern  # type: ignore

            self._sklearn_gpr_cls = GaussianProcessRegressor
            self._sklearn_kernel = Matern(nu=2.5)
            self._use_sklearn = True
        except ImportError:
            self._numpy_gp = _NumpyGP()

    # ------------------------------------------------------------------

    def _fit_gp(self) -> None:
        X = np.stack(self.X_obs)
        y = np.array(self.y_obs)
        if self._use_sklearn:
            from sklearn.gaussian_process import GaussianProcessRegressor  # type: ignore
            from sklearn.gaussian_process.kernels import Matern  # type: ignore

            gpr = GaussianProcessRegressor(
                kernel=Matern(nu=2.5),
                n_restarts_optimizer=3,
                normalize_y=True,
                random_state=self._gp_seed,     # hyper-parameter restarts: same seed, same run
            )
            gpr.fit(X, y)
            self._gp = gpr
        else:
            self._numpy_gp.fit(X, y)

    def _gp_predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._use_sklearn:
            return self._gp.predict(X, return_std=True)  # type: ignore[union-attr]
        else:
            return self._numpy_gp.predict(X)

    def _acquisition(self, x: np.ndarray) -> float:
        """Evaluate acquisition (negated because we minimise objectives)."""
        mu, sigma = self._gp_predict(x.reshape(1, -1))
        mu, sigma = float(mu[0]), float(sigma[0])
        y_best = min(self.y_obs)

        if self.cfg.acquisition == "ucb":
            # UCB for minimization: lower mu − kappa * sigma is better.
            return float(-(mu - self.cfg.kappa * sigma))

        # Expected Improvement for minimization.
        from scipy.stats import norm  # deferred: only needed for BO

        xi = self.cfg.xi
        z = (y_best - mu - xi) / (sigma + 1e-9)
        ei = (y_best - mu - xi) * norm.cdf(z) + sigma * norm.pdf(z)
        return float(ei)

    def propose(self, bounds: np.ndarray) -> np.ndarray:
        """Suggest the next design candidate to evaluate.

        During the random-exploration phase (fewer than *n_initial_random*
        observations), samples uniformly at random.  Afterwards selects the
        candidate that maximises the acquisition over a random multi-start
        search.

        Parameters
        ----------
        bounds:
            Array of shape (p, 2) with ``[lo, hi]`` per parameter.

        Returns
        -------
        np.ndarray
            1-D candidate array of shape (p,).
        """
        n = len(self.X_obs)
        lo, hi = bounds[:, 0], bounds[:, 1]

        if n < self.cfg.n_initial_random:
            return self.rng.uniform(lo, hi)

        n_obj = self.Y_obs[0].shape[0] if self.Y_obs else 1
        if n_obj > 1:
            # ParEGO: resample the scalarisation weight on every proposal
            # so successive iterations pull towards different trade-offs
            # along the Pareto front, instead of a fixed acquisition that
            # always chases the first objective alone.
            w = self.rng.exponential(size=n_obj)
            w = w / w.sum()
            Y = np.stack(self.Y_obs)
            lo_y, hi_y = Y.min(axis=0), Y.max(axis=0)
            span = np.maximum(hi_y - lo_y, 1e-12)
            normed = (Y - lo_y) / span
            self.y_obs = list(normed @ w + np.asarray(self._penalties))
        else:
            self.y_obs = [
                float(y[0]) + p for y, p in zip(self.Y_obs, self._penalties, strict=False)
            ]

        self._fit_gp()

        # Random multi-start maximisation of the acquisition.
        n_candidates = max(500, 20 * len(lo))
        Xs = self.rng.uniform(lo, hi, size=(n_candidates, len(lo)))
        acq_vals = self._acquisition_batch(Xs)
        return Xs[int(np.argmax(acq_vals))]

    def _acquisition_batch(self, X: np.ndarray) -> np.ndarray:
        """:meth:`_acquisition` for every row of ``X`` with one GP prediction (same values, one call)."""
        mu, sigma = self._gp_predict(X)
        mu, sigma = np.asarray(mu, dtype=float).ravel(), np.asarray(sigma, dtype=float).ravel()
        if self.cfg.acquisition == "ucb":
            return -(mu - self.cfg.kappa * sigma)
        from scipy.stats import norm  # deferred: only needed for BO
        imp = min(self.y_obs) - mu - self.cfg.xi
        z = imp / (sigma + 1e-9)
        return imp * norm.cdf(z) + sigma * norm.pdf(z)

    def update(self, x: np.ndarray, obj_vals: float | list[float], penalty: float = 0.0) -> None:
        """Record a new design/objective observation.

        Parameters
        ----------
        x:
            Evaluated design vector.
        obj_vals:
            Either a single scalar objective value, or the raw per-objective
            vector for multi-objective problems (unscalarized -- scalarized
            fresh with a new random weight on each :meth:`propose` call).
        penalty:
            Constraint-violation penalty, added post-scalarization.
        """
        obj_arr = np.atleast_1d(np.asarray(obj_vals, dtype=np.float64))
        self.X_obs.append(x.copy())
        self.Y_obs.append(obj_arr)
        self._penalties.append(float(penalty))
        if obj_arr.shape[0] == 1:
            self.y_obs.append(float(obj_arr[0]) + float(penalty))


# ---------------------------------------------------------------------------
# Evolutionary optimizer
# ---------------------------------------------------------------------------


class EvolutionaryDesignOptimizer:
    """Population-based optimizer with CMA-ES or simple GA fallback.

    When the ``cma`` package is installed, delegates to CMA-ES.  Otherwise
    runs a ``(μ+λ)`` genetic algorithm with tournament selection, uniform
    crossover, and Gaussian mutation.

    CMA-ES is inherently single-objective, so it is only used when
    ``multi_objective=False``; a multi-objective run always uses the GA
    path (both ``ask`` and ``tell``) so NSGA-II survivor selection in
    :meth:`tell` actually drives the population that :meth:`ask` samples
    from -- mixing CMA-ES's own internal (un-updated) distribution into
    ``ask`` while NSGA-II selects survivors elsewhere would silently
    decouple the two and reproduce the original single-objective collapse.

    Parameters
    ----------
    cfg:
        Optimizer configuration.
    seed:
        Random seed.
    multi_objective:
        When True, disables the CMA-ES backend even if ``cma`` is
        installed, so multi-objective NSGA-II survivor selection (see
        :meth:`tell`) stays in effect across both ``ask`` and ``tell``.
    """

    def __init__(
        self,
        cfg: DesignOptimizerConfig,
        seed: int = 0,
        multi_objective: bool = False,
    ) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(int(seed))
        self._multi_objective = multi_objective
        self._use_cma = False
        self._cma_es = None
        self._population: list[np.ndarray] = []
        self._fitness: list[float] = []
        self._obj_vecs: list[list[float]] | None = None
        self._penalties: list[float] | None = None
        self._trust: list[TrustVerdict] | None = None

        if not multi_objective:
            try:
                import cma  # type: ignore
                self._cma_mod = cma
                self._use_cma = True
            except ImportError:
                self._use_cma = False

    def _init_cma(self, x0: np.ndarray) -> None:
        opts = {
            "seed": int(self.rng.integers(0, 2**31)),
            "popsize": self.cfg.population_size,
            "verbose": -9,
        }
        self._cma_es = self._cma_mod.CMAEvolutionStrategy(x0.tolist(), self.cfg.sigma0, opts)

    # ------------------------------------------------------------------

    def ask(self, bounds: np.ndarray, n: int) -> list[np.ndarray]:
        """Return *n* candidate design vectors.

        Parameters
        ----------
        bounds:
            Shape (p, 2) array of ``[lo, hi]`` per parameter.
        n:
            Number of candidates to generate.

        Returns
        -------
        list of np.ndarray
        """
        lo, hi = bounds[:, 0], bounds[:, 1]

        if self._use_cma:
            if self._cma_es is None:
                x0 = self.rng.uniform(lo, hi)
                self._init_cma(x0)
            raw = self._cma_es.ask(number=n)
            return [np.clip(np.array(x, dtype=np.float64), lo, hi) for x in raw]

        # GA: bootstrap with random population if not yet initialised.
        if not self._population:
            self._population = [self.rng.uniform(lo, hi) for _ in range(self.cfg.population_size)]
            return self._population[:n]

        candidates: list[np.ndarray] = []
        pop = self._population
        fit = self._fitness if self._fitness else [0.0] * len(pop)

        for _ in range(n):
            # Tournament selection of two parents.
            def _tournament() -> np.ndarray:
                i1, i2 = self.rng.integers(0, len(pop), size=2)
                return pop[i1] if fit[i1] <= fit[i2] else pop[i2]

            p1, p2 = _tournament(), _tournament()

            # Uniform crossover.
            if self.rng.random() < self.cfg.crossover_rate:
                mask = self.rng.random(size=p1.shape) < 0.5
                child = np.where(mask, p1, p2)
            else:
                child = p1.copy()

            # Gaussian mutation.
            child = child + self.rng.normal(0, self.cfg.mutation_std, size=child.shape)
            child = np.clip(child, lo, hi)
            candidates.append(child)

        return candidates

    def tell(
        self,
        xs: list[np.ndarray],
        ys: list[float],
        obj_vecs: list[list[float]] | None = None,
        penalties: list[float] | None = None,
        trust: Sequence[TrustVerdict] | None = None,
        trust_rule: str = "front",
    ) -> None:
        """Inform the optimizer of objective values for the last candidates.

        Parameters
        ----------
        xs:
            Candidate design vectors (same list returned by :meth:`ask`).
        ys:
            Corresponding scalar objective values (used as-is for CMA-ES,
            and as the single-objective GA fallback below).
        obj_vecs:
            Raw per-objective vectors, one per candidate. When given with
            more than one objective, survivor selection uses NSGA-II
            non-dominated sorting + crowding distance over the *whole*
            objective vector instead of ``argsort(ys)`` -- otherwise the
            population only ever tracks the minimum of a single scalar and
            never spreads out along the true Pareto front.
        penalties:
            Optional total constraint-violation per candidate, used with
            Deb's constrained-domination rule (feasible always beats
            infeasible; among infeasible, lower violation wins).
        trust:
            Optional :class:`~pinneapple_design.design_optimizer.survivors.TrustVerdict` per candidate -- whether the
            surrogate's own prediction of those constraints can be vouched for. Survivor selection then runs
            through :func:`~pinneapple_design.design_optimizer.survivors.trust_aware_survivors`, on a channel of its
            own: it is ordered in front of the measured penalties, never summed into them. ``None`` (the default)
            leaves this method exactly as it was before #297.
        trust_rule:
            How that channel is applied -- ``"front"`` (default), ``"penalty"`` or ``"remove"``; see
            :func:`~pinneapple_design.design_optimizer.survivors.trust_aware_survivors`.
        """
        is_multi_objective = obj_vecs is not None and len(obj_vecs) > 0 and len(obj_vecs[0]) > 1

        if self._use_cma and self._cma_es is not None and not is_multi_objective:
            self._cma_es.tell(xs, ys)
            return

        # GA (μ+λ): merge candidates with existing population, keep best μ.
        combined_x = list(self._population) + list(xs)
        combined_y = list(self._fitness if self._fitness else [float("inf")] * len(self._population)) + list(ys)
        mu = self.cfg.population_size

        if is_multi_objective:
            n_obj = len(obj_vecs[0])
            prev_obj = self._obj_vecs if self._obj_vecs else [[float("inf")] * n_obj] * len(self._population)
            prev_pen = self._penalties if self._penalties else [0.0] * len(self._population)
            combined_obj = np.array(list(prev_obj) + list(obj_vecs), dtype=np.float64)
            combined_pen = np.array(list(prev_pen) + list(penalties or [0.0] * len(xs)), dtype=np.float64)

            if trust is None:
                idx = self._nsga2_select(combined_obj, combined_pen, mu)
                combined_trust = None
            else:
                prev_trust = self._previous_trust(xs, trust)
                combined_trust = list(prev_trust) + list(trust)
                idx = trust_aware_survivors(combined_obj, combined_pen, combined_trust, mu, trust_rule)
            self._obj_vecs = combined_obj[idx].tolist()
            self._penalties = combined_pen[idx].tolist()
            self._trust = None if combined_trust is None else [combined_trust[i] for i in idx]
            self._population = [combined_x[i] for i in idx]
            # parents are drawn by the crowded-comparison tournament of NSGA-II (rank, then crowding distance),
            # not by the first objective alone
            self._fitness = self._crowded_scores(combined_obj[idx], combined_pen[idx], self._trust).tolist()
            return
        else:
            idx = np.argsort(combined_y)[:mu]
            self._obj_vecs = None
            self._penalties = None
            self._trust = None

        self._population = [combined_x[i] for i in idx]
        self._fitness = [combined_y[i] for i in idx]

    @property
    def population(self) -> list[np.ndarray]:
        """The current population, in the order the last survivor selection left it (best band first)."""
        return [np.array(x, dtype=np.float64) for x in self._population]

    @property
    def trust(self) -> list[TrustVerdict] | None:
        """The trust verdict carried by each member of :attr:`population`, or ``None`` when none was given."""
        return None if self._trust is None else list(self._trust)

    def _previous_trust(self, xs: Sequence[np.ndarray], trust: Sequence[TrustVerdict]) -> list[TrustVerdict]:
        """The verdict of the *previous* population, for the trust-aware merge.

        Once a trust-aware :meth:`tell` has run, the verdicts are stored and this is a copy. Before that there are
        none — and the opening generation of the (mu+lambda) scheme hands back the population it has just sampled, so
        that population arrives a second time in ``xs`` with a verdict attached. Labelling those rows from ``xs`` by
        the design rather than defaulting them to "trusted" is what keeps the opening generation from vouching for a
        design the surrogate has just refused.
        """
        if self._trust is not None and len(self._trust) == len(self._population):
            return list(self._trust)
        known: dict[tuple, TrustVerdict] = {}
        for x, v in zip(xs, trust, strict=False):
            known.setdefault(tuple(np.round(np.asarray(x, dtype=float), 12)), v)
        return [known.get(tuple(np.round(np.asarray(x, dtype=float), 12)), TrustVerdict()) for x in self._population]

    @staticmethod
    def _crowded_scores(objectives: np.ndarray, penalties: np.ndarray,
                        trust: Sequence[TrustVerdict] | None = None) -> np.ndarray:
        """Lower is better: front rank among the feasible (constrained domination: every infeasible design ranks
        after them, by violation), minus a crowding bonus in [0, 1) inside the front.

        With ``trust``, the same score is computed inside each of the three bands of the trust channel and the bands
        are stacked in their order (vouched first), so the parent tournament of :meth:`ask` draws from the band the
        survivor rule preferred rather than from the whole population.
        """
        if trust is not None:
            level = np.array([v.level for v in trust], dtype=object)
            score = np.zeros(len(objectives))
            offset = 0.0
            for band in TRUST_LEVELS:
                sel = np.flatnonzero(level == band)
                if not len(sel):
                    continue
                local = EvolutionaryDesignOptimizer._crowded_scores(objectives[sel], penalties[sel])
                score[sel] = offset + local
                offset = score[sel].max() + 1.0
            return score
        n = len(objectives)
        score = np.zeros(n)
        feas = np.where(penalties <= 0.0)[0]
        infeas = np.where(penalties > 0.0)[0]
        n_fronts = 0
        if len(feas):
            for rank, front in enumerate(fast_non_dominated_sort(objectives[feas])):
                g = feas[front]
                cd = crowding_distance(objectives[g])
                fin = np.where(np.isinf(cd), 0.0, cd)
                bonus = np.where(np.isinf(cd), 0.999, fin / (1.0 + fin))
                score[g] = rank + 1.0 - bonus
                n_fronts = rank + 1
        if len(infeas):
            order = np.argsort(np.argsort(penalties[infeas]))
            score[infeas] = n_fronts + 1.0 + order
        return score

    @staticmethod
    def _nsga2_select(objectives: np.ndarray, penalties: np.ndarray, mu: int) -> np.ndarray:
        """NSGA-II survivor selection with Deb's constrained-domination rule.

        Feasible solutions (penalty <= 0) are ranked by non-dominated front
        + crowding distance; infeasible ones are only used to fill any
        remaining slots, ordered by ascending total violation.

        The selection itself is
        :func:`~pinneapple_design.design_optimizer.survivors.constrained_select`, which the trust-aware rule of #297
        also builds on: one implementation, so the two cannot drift apart.
        """
        return constrained_select(objectives, penalties, mu)
