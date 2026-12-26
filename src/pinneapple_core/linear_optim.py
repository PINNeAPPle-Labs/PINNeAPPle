"""Explicit sparse linear and mixed-integer models, using SciPy's HiGHS backends.

The matrix, objective and bounds are in caller-supplied units. Names and IDs
are metadata, not transformations: no unit conversion, nonlinear inference or
model scaling is performed by this adapter.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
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
        # A homogeneous numerical ndarray has already lost the original Python
        # types. For a caller's sequence, look for booleans before NumPy promotes
        # mixed boolean/real values to a numerical dtype.
        if not isinstance(value, np.ndarray):
            original = np.asarray(value, dtype=object)
            if any(isinstance(item, (bool, np.bool_)) for item in original.flat):
                raise ValueError("boolean coefficient")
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
    passes and its objective is finite (except a definite unbounded outcome).
    A feasible point can survive an ambiguous/error/unknown termination, but
    raw bound/gap evidence is withheld for such outcomes. Contradictory
    optimality evidence becomes an error, while missing required MIP evidence
    becomes unknown. Neither establishes optimality. MIP optimality is
    relative to solver tolerances and the requested relative MIP gap.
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
    normalized = message.casefold().replace("-", " ").replace("_", " ")
    if any(
        term in normalized for term in ("model error", "numerical", "solver error", "solve error")
    ):
        return "error"
    if "unbounded or infeasible" in normalized or "infeasible or unbounded" in normalized:
        return "infeasible_or_unbounded"
    if "unknown" in normalized or "unrecognized" in normalized:
        return "unknown"
    if code == 1:
        return "time_limit" if "time limit" in normalized else "limit"
    # SciPy can map model/numerical failures to status 2. Only the actual
    # infeasibility/unboundedness messages substantiate those outcomes.
    if code in (2, 3):
        expected = "infeasible" if code == 2 else "unbounded"
        return expected if expected in normalized else "error"
    return {0: "optimal"}.get(code, "error")


def _index_vector(values, size, limit):
    array = np.asarray(values)
    if (
        array.shape != (size,)
        or array.dtype.kind not in "iu"
        or np.any(array < 0)
        or np.any(array >= limit)
    ):
        raise ValueError("invalid sparse storage indices")
    return array.astype(np.int64, copy=True)


def _compressed_storage(raw, major, minor):
    data = np.asarray(raw.data)
    pointer = np.asarray(raw.indptr)
    if (
        data.ndim < 1
        or pointer.shape != (major + 1,)
        or pointer.dtype.kind not in "iu"
        or pointer[0] != 0
        or pointer[-1] != len(data)
        or np.any(pointer[1:] < pointer[:-1])
    ):
        raise ValueError("invalid sparse storage pointer")
    indices = _index_vector(raw.indices, len(data), minor)
    return data, indices, pointer.astype(np.int64, copy=True)


def _finite_data(data):
    data = np.asarray(data)
    if data.dtype.kind not in "iuf":
        raise ValueError("matrix coefficients must be finite real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        data = data.astype(np.float64, copy=True)
    if not np.isfinite(data).all():
        raise ValueError("matrix coefficients must be finite real numbers")
    return data


def _integer_coo(data, rows, cols, shape):
    """Sum validated integer coordinates exactly before their one float64 conversion."""
    from scipy import sparse

    totals = {}
    for value, row, col in zip(data, rows, cols, strict=True):
        if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
            raise ValueError("integer sparse storage must contain integer coefficients")
        key = (int(row), int(col))
        totals[key] = totals.get(key, 0) + int(value)
    values, out_rows, out_cols = [], [], []
    for (row, col), exact in totals.items():
        if exact == 0:
            continue
        try:
            rounded = float(exact)
        except OverflowError as exc:
            raise ValueError("integer sparse sum must remain finite after conversion") from exc
        if not np.isfinite(rounded):
            raise ValueError("integer sparse sum must remain finite after conversion")
        values.append(rounded)
        out_rows.append(row)
        out_cols.append(col)
    return sparse.coo_matrix((values, (out_rows, out_cols)), shape=shape, dtype=np.float64)


def _compressed_major_indices(pointer):
    return np.repeat(np.arange(len(pointer) - 1, dtype=np.int64), np.diff(pointer))


def _canonical_sparse(raw):
    """Validate storage; coalesce integers exactly, then convert to float64."""
    from scipy import sparse

    nrow, ncol = raw.shape
    fmt = raw.format
    if fmt in ("csr", "csc"):
        major, minor = (nrow, ncol) if fmt == "csr" else (ncol, nrow)
        data, indices, pointer = _compressed_storage(raw, major, minor)
        if data.ndim != 1:
            raise ValueError("invalid sparse storage data shape")
        constructor = sparse.csr_matrix if fmt == "csr" else sparse.csc_matrix
        if data.dtype.kind in "iu":
            # The validated compressed constructor does not coalesce. Avoid a
            # Python coordinate map for already canonical integer storage.
            checked = constructor((data.copy(), indices, pointer), shape=raw.shape)
            if checked.has_canonical_format:
                converted = constructor((_finite_data(data), indices, pointer), shape=raw.shape)
            else:
                major_indices = _compressed_major_indices(pointer)
                row, col = (major_indices, indices) if fmt == "csr" else (indices, major_indices)
                converted = _integer_coo(data, row, col, raw.shape)
        else:
            converted = constructor((_finite_data(data), indices, pointer), shape=raw.shape)
    elif fmt == "coo":
        data = np.asarray(raw.data)
        if data.ndim != 1:
            raise ValueError("invalid sparse storage data shape")
        row = _index_vector(raw.row, len(data), nrow)
        col = _index_vector(raw.col, len(data), ncol)
        if data.dtype.kind in "iu":
            converted = _integer_coo(data, row, col, raw.shape)
        else:
            converted = sparse.coo_matrix((_finite_data(data), (row, col)), shape=raw.shape)
    elif fmt == "bsr":
        data = np.asarray(raw.data)
        if data.ndim != 3 or not data.shape[1] or not data.shape[2]:
            raise ValueError("invalid sparse storage block shape")
        br, bc = data.shape[1:]
        if nrow % br or ncol % bc:
            raise ValueError("invalid sparse storage block shape")
        data, indices, pointer = _compressed_storage(raw, nrow // br, ncol // bc)
        if data.dtype.kind in "iu":
            checked = sparse.bsr_matrix((data.copy(), indices, pointer), shape=raw.shape)
            if checked.has_canonical_format:
                converted = sparse.bsr_matrix(
                    (_finite_data(data), indices, pointer), shape=raw.shape
                )
            else:
                # Coordinate expansion is proportional to stored block cells,
                # not the size of the dense matrix. Distinct block cells are
                # accumulated independently, including duplicate blocks.
                block_rows = _compressed_major_indices(pointer)
                row = block_rows[:, None, None] * br + np.arange(br)[None, :, None]
                col = indices[:, None, None] * bc + np.arange(bc)[None, None, :]
                converted = _integer_coo(
                    data.ravel(),
                    np.broadcast_to(row, data.shape).ravel(),
                    np.broadcast_to(col, data.shape).ravel(),
                    raw.shape,
                )
        else:
            converted = sparse.bsr_matrix((_finite_data(data), indices, pointer), shape=raw.shape)
    elif fmt == "lil":
        if len(raw.rows) != nrow or len(raw.data) != nrow:
            raise ValueError("invalid sparse storage row count")
        row, col, values = [], [], []
        for i, (indices, data) in enumerate(zip(raw.rows, raw.data, strict=True)):
            col.extend(
                _index_vector(
                    np.asarray(indices, dtype=np.int64) if len(indices) == 0 else indices,
                    len(data),
                    ncol,
                )
            )
            if raw.dtype.kind in "iu":
                values.extend(data)
            else:
                values.extend(_vector(data, len(data), "matrix coefficients"))
            row.extend([i] * len(data))
        if raw.dtype.kind in "iu":
            converted = _integer_coo(values, row, col, raw.shape)
        else:
            converted = sparse.coo_matrix((values, (row, col)), shape=raw.shape, dtype=float)
    elif fmt == "dok":
        row, col, values = [], [], []
        for key, value in raw.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("invalid sparse storage index")
            i, j = key
            row.extend(_index_vector([i], 1, nrow))
            col.extend(_index_vector([j], 1, ncol))
            values.append(_real(value, "matrix coefficient"))
        converted = sparse.coo_matrix((values, (row, col)), shape=raw.shape, dtype=float)
    elif fmt == "dia":
        data = _finite_data(raw.data)
        offsets = np.asarray(raw.offsets)
        if (
            data.ndim != 2
            or offsets.shape != (data.shape[0],)
            or offsets.dtype.kind not in "iu"
            or len(np.unique(offsets)) != len(offsets)
            or np.any(offsets < -nrow)
            or np.any(offsets > ncol)
        ):
            raise ValueError("invalid sparse storage diagonal offsets")
        converted = sparse.dia_matrix((data, offsets.astype(np.int64, copy=True)), shape=raw.shape)
    else:
        raise TypeError(f"unsupported sparse storage format {fmt!r}")
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = sparse.csc_matrix(converted, copy=True)
        matrix.sum_duplicates()
    if not np.isfinite(matrix.data).all():
        raise ValueError("matrix coefficients must stay finite after canonicalization")
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def _reported_number(raw, field):
    """None is absent, while non-numeric/nonfinite values are invalid evidence."""
    value = getattr(raw, field, None)
    if value is None:
        return None, None
    try:
        return _real(value, field), None
    except ValueError:
        return None, f"{field}={value!r} is invalid"


def _mip_evidence(raw, status, sign, objective, requested_gap):
    """Check solver evidence without claiming an independent dual certificate."""
    bound, bound_error = _reported_number(raw, "mip_dual_bound")
    gap, gap_error = _reported_number(raw, "mip_gap")
    gap_diagnostic = None
    raw_gap = getattr(raw, "mip_gap", None)
    if (
        status in ("limit", "time_limit")
        and objective == 0
        and bound is not None
        and bound != 0
        and isinstance(raw_gap, Real)
        and raw_gap == np.inf
    ):
        gap_error = None
        gap_diagnostic = "relative gap unavailable for zero incumbent objective"
    errors = [error for error in (bound_error, gap_error) if error]
    if gap is not None and gap < 0:
        errors.append(f"negative reported gap {gap}")
    if status not in ("optimal", "limit", "time_limit"):
        # An independently feasible point may survive, but the termination
        # does not substantiate a solver bound or gap.
        if bound is not None or gap is not None or errors:
            return status, None, None, f"raw bound/gap withheld: {bound!r}, {gap!r}; {errors}"
        return status, None, None, None
    if bound is not None:
        bound *= sign
    if bound is not None and objective is not None:
        # Use scaled difference to avoid overflow when values have large
        # opposite signs. Mixed absolute/relative tolerances are in objective
        # units (not the constraint feasibility tolerance).
        scale = max(abs(objective), abs(bound), 1.0)
        difference = sign * (objective / scale - bound / scale)
        tolerance = 1e-8 / scale + 1e-7
        if difference < -tolerance:
            errors.append(f"bound {bound} contradicts incumbent objective {objective}")
        if gap is not None and gap >= 0:
            if objective == 0:
                expected_gap = 0.0 if abs(difference) <= tolerance else np.inf
            else:
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    expected_gap = float(np.divide(abs(difference), abs(objective) / scale))
            if not np.isfinite(expected_gap) or not np.isclose(
                gap, expected_gap, rtol=1e-6, atol=1e-7
            ):
                errors.append(
                    f"reported gap {gap} inconsistent with bound/incumbent gap {expected_gap}"
                )
    if status == "optimal" and gap is not None:
        gap_limit = 1e-4 if requested_gap is None else requested_gap
        if gap > gap_limit + 1e-7 + 1e-6 * gap_limit:
            errors.append(
                f"reported gap {gap} exceeds requested/default optimality gap {gap_limit}"
            )
    if errors:
        return "error", None, None, "invalid MIP evidence: " + "; ".join(errors)
    if status == "optimal" and (bound is None or gap is None):
        return "unknown", None, None, "missing MIP optimality evidence (bound or gap)"
    return (
        status,
        bound,
        gap if objective is not None and bound is not None else None,
        gap_diagnostic,
    )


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
        matrix = _canonical_sparse(self.matrix)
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
                if feasibility.feasible and np.isfinite(value) and status == "infeasible":
                    status = "error"
                    message += "; infeasibility contradicts independently feasible candidate"
                if feasibility.feasible and np.isfinite(value) and status != "unbounded":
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
            status, dual_bound, relative_gap, diagnostic = _mip_evidence(
                raw, status, sign, objective_value, mip_rel_gap
            )
            if diagnostic:
                message += "; " + diagnostic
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
