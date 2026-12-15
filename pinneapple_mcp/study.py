"""Bounded PhysicalProblem tools for a reproducible local numerical study (#99).

The first registered case is the repository's analytic Burgers benchmark.
Neither the registry nor its workflow accepts arbitrary solver names, code,
paths, URLs, or external services.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from pinneapple_physics.physical_problem import PhysicalProblem
from pinneapple_physics.solving import solve

LOW, HIGH = 0.02, 0.10
TRAINING = np.linspace(LOW, HIGH, 9)
HELD_OUT = (TRAINING[:-1] + TRAINING[1:]) / 2


@dataclass
class BurgersStudy:
    """An explicit, fixed-domain demonstration, not a general solver-planning API."""

    problem: PhysicalProblem = field(default_factory=lambda: PhysicalProblem.from_preset("burgers_1d"))
    x: np.ndarray = field(default_factory=lambda: np.linspace(-1.0, 1.0, 41))
    time: float = 0.15

    def _reference(self, nu: float) -> tuple[PhysicalProblem, np.ndarray]:
        if not np.isfinite(nu) or not LOW <= nu <= HIGH:
            raise ValueError(f"viscosity must be finite and within [{LOW}, {HIGH}]")
        problem = self.problem.with_parameters(nu=float(nu))
        coordinates = np.column_stack((self.x, np.full_like(self.x, self.time)))
        values = solve(problem, "analytic").predict(coordinates)
        if isinstance(values, dict):
            values = values["u"]
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape != self.x.shape or not np.all(np.isfinite(values)):
            raise ValueError("benchmark reference did not produce a finite field on the declared grid")
        return problem, values

    def simulate(self, nu: float) -> dict[str, Any]:
        p, u = self._reference(nu)
        return {"nu": float(nu), "problem_fingerprint": p.fingerprint(),
                "reference": "burgers_1d / analytic", "x": self.x.tolist(),
                "time": self.time, "u": u.tolist()}

    def train(self) -> np.ndarray:
        training_fields = np.stack([self._reference(float(nu))[1] for nu in TRAINING])
        # Centre/scale the scalar viscosity for a better-conditioned least-squares fit.
        return np.polynomial.polynomial.polyfit(self._scale(TRAINING), training_fields, 3)

    @staticmethod
    def _scale(nu: Any) -> Any:
        return (2 * np.asarray(nu) - HIGH - LOW) / (HIGH - LOW)

    def evaluate(self, coefficients: np.ndarray) -> dict[str, Any]:
        errors = []
        for nu in HELD_OUT:
            reference = self._reference(float(nu))[1]
            predicted = np.polynomial.polynomial.polyval(self._scale(nu), coefficients)
            denominator = max(float(np.linalg.norm(reference)), np.finfo(float).eps)
            errors.append(float(np.linalg.norm(predicted - reference)) / denominator)
        return {"train_viscosities": TRAINING.tolist(), "held_out_viscosities": HELD_OUT.tolist(),
                "relative_l2_by_viscosity": errors, "max_relative_l2": max(errors),
                "limit": 0.02, "passed": max(errors) <= 0.02}

    def inverse(self, observation: list[float]) -> dict[str, Any]:
        observed = np.asarray(observation, dtype=float)
        if observed.shape != self.x.shape or not np.isfinite(observed).all():
            raise ValueError("observations must be finite and match the declared grid")

        def loss(nu: float) -> float:
            return float(np.mean((observed - self._reference(nu)[1]) ** 2))

        result = minimize_scalar(loss, bounds=(LOW, HIGH), method="bounded",
                                 options={"xatol": 1e-8, "maxiter": 60})
        return {"recovered_nu": float(result.x), "mean_squared_residual": float(result.fun),
                "converged": bool(result.success), "reference_evaluations": int(result.nfev)}

    def optimize(self) -> dict[str, Any]:
        # Deterministic comparison on a fixed grid; do not label it a global optimum.
        tested = [{"nu": float(nu), "mean_u_squared": float(np.mean(self._reference(float(nu))[1] ** 2))}
                  for nu in TRAINING]
        return {"objective": "minimize mean(u**2) on the declared grid and time",
                "best_tested": min(tested, key=lambda r: r["mean_u_squared"]), "tested": tested}

    def visualize(self, simulation: dict[str, Any]) -> dict[str, Any]:
        return {"type": "line", "x_label": "x", "y_label": "u",
                "x": simulation["x"], "y": simulation["u"]}

    def query(self, simulation: dict[str, Any], x: float) -> dict[str, Any]:
        if not np.isfinite(x) or not self.x[0] <= x <= self.x[-1]:
            raise ValueError("query is outside the sampled spatial domain")
        return {"x": float(x), "time": simulation["time"],
                "u": float(np.interp(x, simulation["x"], simulation["u"])),
                "method": "linear interpolation on the sampled grid"}


@dataclass(frozen=True)
class StudyTool:
    function: Callable
    purpose: str


TOOLS = {
    "simulate": StudyTool(BurgersStudy.simulate, "Evaluate the analytic reference at one viscosity"),
    "train": StudyTool(BurgersStudy.train, "Fit a cubic surrogate on nine declared samples"),
    "evaluate": StudyTool(BurgersStudy.evaluate, "Compare the surrogate against eight held-out references"),
    "inverse": StudyTool(BurgersStudy.inverse, "Recover viscosity from a field on the declared grid"),
    "optimize": StudyTool(BurgersStudy.optimize, "Select the best of nine reference-scored candidates"),
    "visualize": StudyTool(BurgersStudy.visualize, "Return a portable line-plot specification"),
    "query": StudyTool(BurgersStudy.query, "Interpolate one point within the sampled domain"),
}


def list_study_tools() -> dict[str, Any]:
    """Describe supported operations without executing a solver."""
    return {"case": "burgers_1d", "experimental": True, "nu_range": [LOW, HIGH],
            "tools": [{"name": name, "purpose": spec.purpose} for name, spec in TOOLS.items()]}


def run_study(nu: float = 0.055) -> dict[str, Any]:
    """Execute one allowlisted study and return JSON-ready evidence from all seven stages."""
    study = BurgersStudy()
    simulated = TOOLS["simulate"].function(study, nu)
    coefficients = TOOLS["train"].function(study)
    evaluation = TOOLS["evaluate"].function(study, coefficients)
    inverse = TOOLS["inverse"].function(study, simulated["u"])
    inverse["absolute_viscosity_error"] = abs(inverse["recovered_nu"] - nu)
    inverse["error_limit"] = 1e-5
    inverse["passed"] = inverse["converged"] and inverse["absolute_viscosity_error"] <= inverse["error_limit"]
    return {"case": "burgers_1d", "experimental": True,
            "scope": "synthetic analytic reference at one time; not an experimental validation",
            "passed": bool(evaluation["passed"] and inverse["passed"]),
            "stages": {"simulate": simulated, "train": {"degree": 3, "coefficients": coefficients.tolist()},
                       "evaluate": evaluation, "inverse": inverse,
                       "optimize": TOOLS["optimize"].function(study),
                       "visualize": TOOLS["visualize"].function(study, simulated),
                       "query": TOOLS["query"].function(study, simulated, 0.25)}}
