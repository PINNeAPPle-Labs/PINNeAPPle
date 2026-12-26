"""Explicit sparse linear and mixed-integer models, using SciPy's HiGHS backends.

The matrix, objective and bounds are in caller-supplied units. Names and IDs
are metadata, not transformations: no unit conversion, nonlinear inference or
model scaling is performed by this adapter.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from scipy.sparse import sparray, spmatrix

__all__ = [
    "LinearVariable",
    "LinearRow",
    "LinearModel",
    "LinearFeasibility",
    "LinearOptimizeResult",
]


def _metadata(name, id_, unit):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a nonempty string")
    if id_ is None:
        id_ = name
    if not isinstance(id_, str) or not id_.strip():
        raise ValueError(f"{name!r}: id must be a nonempty string")
    if not isinstance(unit, str):
        raise ValueError(f"{name!r}: unit must be a string")
    return id_


def _real(value, label, *, finite=True):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} is outside the supported real-number range") from exc
    if np.isnan(result) or (finite and not np.isfinite(result)):
        raise ValueError(f"{label} must be {'finite' if finite else 'non-NaN'}")
    return result


def _bounds(lower, upper, label):
    lower = _real(lower, f"{label} lower bound", finite=False)
    upper = _real(upper, f"{label} upper bound", finite=False)
    if lower == np.inf or upper == -np.inf or lower > upper:
        raise ValueError(f"{label}: require lower <= upper and correctly sided infinities")
    return lower, upper


def _nonnegative(value, label):
    value = _real(value, label)
    if value < 0:
        raise ValueError(f"{label} cannot be negative")
    return value


def _vector(value, size, label):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite real vector of length {size}") from exc
    if array.shape != (size,) or array.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a finite real vector of length {size}; no callables")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite real coefficients")
    return array


@dataclass(frozen=True)
class LinearVariable:
    """One column, with an explicit variable type, bound and stable ID.

    Continuous/integer variables default to [0, +inf); binary variables default
    to [0, 1]. Fractional integer bounds are permitted: HiGHS enforces
    integrality and can report an empty integer domain as infeasible.
    """

    name: str
    lower: float = 0.0
    upper: float | None = None
    kind: str = "continuous"
    unit: str = ""
    id: str | None = None

    def __post_init__(self):
        id_ = _metadata(self.name, self.id, self.unit)
        if not isinstance(self.kind, str) or self.kind not in ("continuous", "integer", "binary"):
            raise ValueError(f"variable {self.name!r}: unknown kind {self.kind!r}")
        upper = self.upper if self.upper is not None else (1.0 if self.kind == "binary" else np.inf)
        lower, upper = _bounds(self.lower, upper, f"variable {self.name!r}")
        if self.kind == "binary" and not (0.0 <= lower <= upper <= 1.0):
            raise ValueError(f"binary variable {self.name!r}: bounds must lie in [0, 1]")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "id", id_)


@dataclass(frozen=True)
class LinearRow:
    """One bounded row of A @ x, in the row's original units."""

    name: str
    lower: float = -np.inf
    upper: float = np.inf
    unit: str = ""
    id: str | None = None

    def __post_init__(self):
        id_ = _metadata(self.name, self.id, self.unit)
        lower, upper = _bounds(self.lower, self.upper, f"row {self.name!r}")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "id", id_)


def _descriptors(items, expected_type, label):
    items = tuple(items)
    if any(not isinstance(item, expected_type) for item in items):
        raise TypeError(f"{label} must contain only {expected_type.__name__} objects")
    for field in ("name", "id"):
        values = [getattr(item, field) for item in items]
        if len(set(values)) != len(values):
            raise ValueError(f"{label} must have unique {field}s")
    return items


@dataclass(frozen=True)
class LinearFeasibility:
    """Independent checks of an original-unit candidate, keyed by stable IDs."""

    bound_violations: dict[str, float]
    row_violations: dict[str, float]
    integrality_violations: dict[str, float]
    feasibility_tol: float
    integrality_tol: float

    @property
    def max_violation(self) -> float:
        """Largest raw component violation (not a dimensionless mixed-unit score)."""
        return max(
            max(self.bound_violations.values(), default=0.0),
            max(self.row_violations.values(), default=0.0),
        )

    @property
    def max_integrality_violation(self) -> float:
        return max(self.integrality_violations.values(), default=0.0)

    @property
    def feasible(self) -> bool:
        return (
            self.max_violation <= self.feasibility_tol
            and self.max_integrality_violation <= self.integrality_tol
        )


@dataclass(frozen=True, eq=False)
class LinearOptimizeResult:
    """Normalized HiGHS outcome, including absent evidence as None.

    The incumbent is present only when the original model's feasibility check
    passes. Solver termination and feasibility are distinct: a time-limited
    incumbent does not establish an optimum. MIP optimality is relative to
    solver tolerances and the requested relative MIP gap.
    """

    status: str
    solver_status: int
    message: str
    backend: str
    incumbent: np.ndarray | None
    params: dict[str, float] | None
    values_by_id: dict[str, float] | None
    objective_value: float | None
    dual_bound: float | None
    relative_gap: float | None
    feasibility: LinearFeasibility | None
    wall_time_s: float

    @property
    def max_violation(self) -> float | None:
        return None if self.feasibility is None else self.feasibility.max_violation

    @property
    def max_integrality_violation(self) -> float | None:
        return None if self.feasibility is None else self.feasibility.max_integrality_violation

    @property
    def feasible(self) -> bool | None:
        """Independent candidate feasibility; None if no evaluable candidate."""
        return None if self.feasibility is None else self.feasibility.feasible

    @property
    def success(self) -> bool:
        return self.status == "optimal" and self.incumbent is not None


def _violation(values, lower, upper):
    with np.errstate(over="ignore"):
        return np.maximum(np.maximum(lower - values, values - upper), 0.0)


def _status(code, message):
    if code == 1:
        normalized = message.casefold().replace("-", " ").replace("_", " ")
        return "time_limit" if "time limit" in normalized else "limit"
    if code == 4:
        lower = message.casefold()
        if "unbounded or infeasible" in lower or "infeasible or unbounded" in lower:
            return "infeasible_or_unbounded"
    return {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(code, "error")


def _finite_or_none(value):
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value):
        return float(value)
    return None


@dataclass(frozen=True, eq=False)
class LinearModel:
    """Explicit sparse LP/MILP, separate from callable PhysicsOptimizer.

    Column and row order follow the supplied descriptor sequences exactly. IDs
    are unique within their column/row namespaces and default to names. The
    objective is a finite coefficient vector without a constant term. Supply a
    real SciPy sparse matrix, including a (0, n) matrix for no rows. Inputs are
    copied to canonical CSC storage; model-owned arrays are treated as read-only.
    """

    variables: Sequence[LinearVariable]
    rows: Sequence[LinearRow]
    matrix: spmatrix | sparray
    objective: Sequence[float] | np.ndarray
    sense: str = "minimize"
    objective_unit: str = ""

    def __post_init__(self):
        from scipy import sparse

        variables = _descriptors(self.variables, LinearVariable, "variables")
        rows = _descriptors(self.rows, LinearRow, "rows")
        if not variables:
            raise ValueError("at least one variable is required")
        if not isinstance(self.sense, str) or self.sense not in ("minimize", "maximize"):
            raise ValueError("sense must be 'minimize' or 'maximize'")
        if not isinstance(self.objective_unit, str):
            raise ValueError("objective_unit must be a string")
        objective = _vector(self.objective, len(variables), "objective")
        if not sparse.issparse(self.matrix):
            raise TypeError("matrix must be a SciPy sparse matrix; no callable or dense inference")
        if self.matrix.shape != (len(rows), len(variables)):
            raise ValueError("matrix shape must match ordered row and variable counts")
        if self.matrix.dtype.kind not in "iuf":
            raise ValueError("matrix coefficients must be finite real numbers")
        coo = self.matrix.tocoo(copy=True)
        if not np.isfinite(coo.data).all():
            raise ValueError("matrix coefficients must be finite real numbers")
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = sparse.csc_matrix(coo, dtype=np.float64, copy=True)
            matrix.sum_duplicates()
        if not np.isfinite(matrix.data).all():
            raise ValueError("matrix coefficients must stay finite after canonicalization")
        matrix.eliminate_zeros()
        matrix.sort_indices()
        for array in (objective, matrix.data, matrix.indices, matrix.indptr):
            array.setflags(write=False)
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "objective", objective)

    def _variable_bounds(self):
        return np.array([v.lower for v in self.variables]), np.array(
            [v.upper for v in self.variables]
        )

    def _row_bounds(self):
        return np.array([row.lower for row in self.rows]), np.array(
            [row.upper for row in self.rows]
        )

    def check_feasibility(
        self, x, *, feasibility_tol: float = 1e-6, integrality_tol: float = 1e-6
    ) -> LinearFeasibility:
        """Check variable bounds, row bounds and integrality without solving."""
        feasibility_tol = _nonnegative(feasibility_tol, "feasibility_tol")
        integrality_tol = _nonnegative(integrality_tol, "integrality_tol")
        x = _vector(x, len(self.variables), "candidate")
        with np.errstate(over="ignore", invalid="ignore"):
            activity = self.matrix @ x
        if not np.isfinite(activity).all():
            raise ValueError("candidate has nonfinite original-unit row activity")
        bounds = _violation(x, *self._variable_bounds())
        rows = _violation(activity, *self._row_bounds())
        return LinearFeasibility(
            bound_violations={
                v.id: float(error) for v, error in zip(self.variables, bounds, strict=True)
            },
            row_violations={r.id: float(error) for r, error in zip(self.rows, rows, strict=True)},
            integrality_violations={
                v.id: float(abs(value - np.rint(value)))
                for v, value in zip(self.variables, x, strict=True)
                if v.kind != "continuous"
            },
            feasibility_tol=feasibility_tol,
            integrality_tol=integrality_tol,
        )

    def solve(
        self,
        *,
        time_limit: float | None = None,
        mip_rel_gap: float | None = None,
        presolve: bool = True,
        feasibility_tol: float = 1e-6,
        integrality_tol: float = 1e-6,
    ) -> LinearOptimizeResult:
        """Solve using SciPy HiGHS (SciPy >= 1.10, no extra solver dependency).

        LP uses sparse linprog constraints; MILP uses the original sparse
        bounded rows. Both report the original objective sense. HiGHS may report
        infeasible-or-unbounded when presolve cannot distinguish them; callers
        can set presolve=False to request a separate solve if needed.
        """
        from scipy import sparse
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp

        feasibility_tol = _nonnegative(feasibility_tol, "feasibility_tol")
        integrality_tol = _nonnegative(integrality_tol, "integrality_tol")
        if not isinstance(presolve, bool):
            raise ValueError("presolve must be a bool")
        options = {"presolve": presolve}
        if time_limit is not None:
            options["time_limit"] = _nonnegative(time_limit, "time_limit")
        integrality = np.array([int(v.kind != "continuous") for v in self.variables])
        mixed_integer = bool(integrality.any())
        if mip_rel_gap is not None:
            if not mixed_integer:
                raise ValueError("mip_rel_gap is only supported for integer/binary models")
            options["mip_rel_gap"] = _nonnegative(mip_rel_gap, "mip_rel_gap")
        sign = 1.0 if self.sense == "minimize" else -1.0
        c = sign * self.objective
        lo, hi = self._variable_bounds()
        row_lo, row_hi = self._row_bounds()
        start = time.perf_counter()
        if mixed_integer:
            constraints = (
                LinearConstraint(self.matrix.copy(), row_lo, row_hi) if self.rows else None
            )
            raw = milp(
                c,
                integrality=integrality,
                bounds=Bounds(lo, hi),
                constraints=constraints,
                options=options,
            )
            backend = "scipy-milp-highs"
        else:
            matrix = self.matrix.tocsr(copy=True)
            equal = row_lo == row_hi
            upper = np.isfinite(row_hi) & ~equal
            lower = np.isfinite(row_lo) & ~equal
            aub = (
                sparse.vstack([matrix[upper], -matrix[lower]], format="csc")
                if (upper | lower).any()
                else None
            )
            bub = np.concatenate([row_hi[upper], -row_lo[lower]]) if aub is not None else None
            raw = linprog(
                c,
                A_ub=aub,
                b_ub=bub,
                A_eq=matrix[equal] if equal.any() else None,
                b_eq=row_hi[equal] if equal.any() else None,
                bounds=np.column_stack([lo, hi]),
                method="highs",
                options=options,
            )
            backend = "scipy-linprog-highs"

        solver_status = int(raw.status)
        message = str(raw.message)
        status = _status(solver_status, message)
        incumbent = objective_value = params = values_by_id = feasibility = None
        if raw.x is not None:
            try:
                candidate = _vector(raw.x, len(self.variables), "solver candidate")
                feasibility = self.check_feasibility(
                    candidate, feasibility_tol=feasibility_tol, integrality_tol=integrality_tol
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    value = float(self.objective @ candidate)
                if (
                    feasibility.feasible
                    and np.isfinite(value)
                    and status not in ("infeasible", "unbounded")
                ):
                    incumbent = candidate
                    incumbent.setflags(write=False)
                    objective_value = value
                    params = dict(
                        zip([v.name for v in self.variables], map(float, candidate), strict=True)
                    )
                    values_by_id = dict(
                        zip([v.id for v in self.variables], map(float, candidate), strict=True)
                    )
                else:
                    message += "; no accepted incumbent (candidate feasibility, objective or solver status)"
            except ValueError as exc:
                message += f"; solver candidate rejected: {exc}"
        if status == "optimal" and (incumbent is None or not raw.success):
            status = "error"
            message += "; optimality not accepted without a verified incumbent and successful solver status"
        dual_bound = relative_gap = None
        if mixed_integer:
            bound = _finite_or_none(getattr(raw, "mip_dual_bound", None))
            if bound is not None and status not in ("infeasible", "unbounded"):
                dual_bound = sign * bound
            gap = _finite_or_none(getattr(raw, "mip_gap", None))
            if gap is not None and gap >= 0 and dual_bound is not None and incumbent is not None:
                relative_gap = gap
        elif status == "optimal":
            dual_bound, relative_gap = objective_value, 0.0
        return LinearOptimizeResult(
            status,
            solver_status,
            message,
            backend,
            incumbent,
            params,
            values_by_id,
            objective_value,
            dual_bound,
            relative_gap,
            feasibility,
            time.perf_counter() - start,
        )
