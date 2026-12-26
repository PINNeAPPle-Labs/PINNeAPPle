"""Gates on a *model*, not on its data: accuracy, conservation, boundary conditions and the PDE residual.

The gates in :mod:`pinneapple_data.schema.gates` ask whether a dataset is well-formed. These ask whether a trained
surrogate is worth believing, and they are the half the mapping calls "model-side": a network can reproduce a field
to three digits and still violate the equation it claims to solve, drift the quantity that should be conserved, or
ignore the wall it was given.

Four gates, each with a number and a tolerance:

``accuracy``
    relative L2 against the reference over the held-out region.
``conservation``
    the spatial integral of a conserved field, along the time axis, on the **prediction** -- and the same measure on
    the data. Reporting only the model's drift hides the case where the reference itself leaks; reporting both lets
    a reviewer see which of the two moved.
``boundary``
    for every Dirichlet condition the bundle declares on a structured bundle's edge (``region="x_low"``), the maximum
    deviation of the predicted values there from the declared value, relative to the field's own scale.
``residual``
    the governing equation's residual evaluated on the prediction by finite differences, normalised by the size of
    its own terms, so the number is "how much of the equation's own magnitude is left unbalanced" rather than a
    number whose size depends on the units.

The residual operators are written for a field stored ``(time, space)``. A *steady* field has no time axis: a
design-space surrogate predicts one field per design, so it hands over a ``(case, space)`` field and names the axes
with ``axes=("case", "x")``; :func:`conduction_residual` is the operator for that case.

Nothing here is imported from the data layer: a bundle is duck-typed (``.manifest``, ``.field_array``, ``.axes``,
``.array``), so this module keeps the property the rest of the package has -- it holds no physics of its own and no
dependency it does not need.

    >>> from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates
    >>> report = run_surrogate_gates(predicted, reference=data, field="density", conserved="density",
    ...                              equation="burgers", parameters={"nu": 0.01})
    >>> print(report.summary())

A gate that cannot be asked (no boundary condition declared, no equation named) is "not run", never "passed" --
the same rule the evidence ledger applies to everything else in this package.
"""
from __future__ import annotations

import datetime as _dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from dataclasses import field as _dc_field
from typing import Any

import numpy as np

__all__ = ["SurrogateGateResult", "SurrogateGateReport", "run_surrogate_gates", "run_structural_gates", "RESIDUALS",
           "advection_residual", "burgers_residual", "conduction_residual", "diffusion_residual", "relative_l2"]


class NotApplicable(Exception):
    """The model cannot be asked this question (no BCs declared, no equation named)."""


def _cut(array: np.ndarray, region: Any) -> np.ndarray:
    return array if region is None else array[region]


def relative_l2(computed: np.ndarray, reference: np.ndarray) -> float:
    a = np.asarray(computed, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: prediction {a.shape}, reference {b.shape}")
    denominator = float(np.linalg.norm(b.ravel()))
    if denominator == 0.0:
        raise ValueError("the reference is identically zero: a relative L2 has no meaning")
    return float(np.linalg.norm((a - b).ravel()) / denominator)


# ── the residual operators, by named equation ────────────────────────────────────────────────────────────────
def _grid(bundle: Any, axes: Sequence[str] = ("t", "x")) -> tuple[np.ndarray, np.ndarray]:
    """The two coordinates a residual operator differentiates over: ``axes[0]``, then ``axes[1]``.

    ``("t", "x")`` is the convention of the transient operators below. A *steady* field has no time axis and its
    first axis is the case (one field per design), so the caller names the axes instead: ``axes=("case", "x")``.
    """
    if len(axes) != 2:
        raise NotApplicable(f"a residual differentiates over exactly two axes; {len(axes)} were named")
    missing = [str(name) for name in axes if name not in bundle.axes]
    if missing:
        raise NotApplicable(f"this field has no axis {missing[0]!r} (it has {list(bundle.axes)}): name the two axes "
                            "the equation lives on with axes=('case', 'x') for a steady field, or leave the default "
                            "('t', 'x') for a transient one")
    first = np.asarray(bundle.axis_array(str(axes[0])), dtype=np.float64)
    second = np.asarray(bundle.axis_array(str(axes[1])), dtype=np.float64)
    return first, second


def _derivatives(field: np.ndarray, t: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    """Second-order finite differences on the interior; the edges are excluded from the norm, not wrapped."""
    u = np.asarray(field, dtype=np.float64)
    u_t = np.gradient(u, t, axis=0, edge_order=2)
    u_x = np.gradient(u, x, axis=1, edge_order=2)
    u_xx = np.gradient(u_x, x, axis=1, edge_order=2)
    u_tt = np.gradient(u_t, t, axis=0, edge_order=2)
    return {"u_t": u_t, "u_x": u_x, "u_xx": u_xx, "u_tt": u_tt}


def advection_residual(field: np.ndarray, t: np.ndarray, x: np.ndarray, *, c: float = 1.0) -> np.ndarray:
    """``u_t + c u_x``."""
    d = _derivatives(field, t, x)
    return d["u_t"] + c * d["u_x"]


def burgers_residual(field: np.ndarray, t: np.ndarray, x: np.ndarray, *, nu: float = 0.01) -> np.ndarray:
    """``u_t + u u_x - nu u_xx``."""
    u = np.asarray(field, dtype=np.float64)
    d = _derivatives(u, t, x)
    return d["u_t"] + u * d["u_x"] - nu * d["u_xx"]


def diffusion_residual(field: np.ndarray, t: np.ndarray, x: np.ndarray, *, alpha: float = 0.1) -> np.ndarray:
    """``u_t - alpha u_xx``."""
    d = _derivatives(field, t, x)
    return d["u_t"] - alpha * d["u_xx"]


def wave_residual(field: np.ndarray, t: np.ndarray, x: np.ndarray, *, c: float = 1.0) -> np.ndarray:
    """``u_tt - c^2 u_xx``."""
    d = _derivatives(field, t, x)
    return d["u_tt"] - (c ** 2) * d["u_xx"]


def conduction_residual(field: np.ndarray, cases: np.ndarray, x: np.ndarray, *, k: float = 1.0,
                        f: float = 0.0) -> np.ndarray:
    """``k d2u/dx2 + f`` along the last axis: steady conduction, with no time axis.

    The field is ``(n_cases, n_x)`` -- one steady field per design, which is what a design-space surrogate predicts
    -- so the equation is invariant along ``cases`` and holds along ``x`` for each row. ``cases`` is that axis'
    coordinate: accepted for the operator signature and not used, because a steady equation has no marching
    direction. Pass ``axes=("case", "x")`` to :func:`run_surrogate_gates` to select this family.
    """
    u = np.asarray(field, dtype=np.float64)
    u_x = np.gradient(u, x, axis=-1, edge_order=2)
    return k * np.gradient(u_x, x, axis=-1, edge_order=2) + f


#: The equations a bundle from PDEBench or a solver case usually names. A caller with a different one passes
#: ``residual=`` directly -- this library will not guess an equation from prose.
RESIDUALS: dict[str, Callable[..., np.ndarray]] = {
    "advection": advection_residual,
    "linear_advection": advection_residual,
    "burgers": burgers_residual,
    "conduction": conduction_residual,
    "steady_conduction": conduction_residual,
    "diffusion": diffusion_residual,
    "heat": diffusion_residual,
    "wave": wave_residual,
}


def _interior(a: np.ndarray, *, steady: bool) -> np.ndarray:
    # Case axis is a population, not a coordinate being differentiated.
    return a[:, 1:-1] if steady else a[1:-1, 1:-1]


def _field_axes(bundle: Any, field: str) -> tuple[str, ...]:
    fields = getattr(bundle.manifest, "fields", None)
    spec = fields.get(field) if hasattr(fields, "get") else None
    return tuple(getattr(spec, "axes", None) or bundle.axes)


def _strict_coordinate(coords: np.ndarray, count: int, *, minimum: int) -> bool:
    return (coords.ndim == 1 and len(coords) == count and count >= minimum
            and np.isfinite(coords).all() and bool(np.all(np.diff(coords) > 0)))


def _equation_terms(operator, values, first, second, parameters):
    # Preserve the public residual callables, but derive the scale from the
    # actual terms with the same discrete derivatives and physical coordinates.
    if operator is conduction_residual:
        k = parameters.get("k", 1.0)
        f = parameters.get("f", 0.0)
        return (conduction_residual(values, first, second, k=k, f=0),
                np.broadcast_to(f, values.shape))
    d = _derivatives(values, first, second)
    if operator is advection_residual:
        return d["u_t"], parameters.get("c", 1.0) * d["u_x"]
    if operator is burgers_residual:
        return d["u_t"], values * d["u_x"], -parameters.get("nu", 0.01) * d["u_xx"]
    if operator is diffusion_residual:
        return d["u_t"], -parameters.get("alpha", 0.1) * d["u_xx"]
    if operator is wave_residual:
        return d["u_tt"], -parameters.get("c", 1.0) ** 2 * d["u_xx"]
    return None


# ── the report ──────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class SurrogateGateResult:
    check_id: str
    passed: bool | None
    value: float | None = None
    tolerance: float | None = None
    detail: str = ""
    tool: str = "pinneapple_veriphysics.surrogate_gates"

    @property
    def status(self) -> str:
        return "not run" if self.passed is None else ("passed" if self.passed else "failed")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "status": self.status}


@dataclass
class SurrogateGateReport:
    """What was asked of a model and what came back."""

    model: str = ""
    bundle_id: str = ""
    field: str = ""
    results: list[SurrogateGateResult] = _dc_field(default_factory=list)

    def get(self, check_id: str) -> SurrogateGateResult | None:
        return next((r for r in self.results if r.check_id == check_id), None)

    @property
    def ok(self) -> bool:
        ran = [r for r in self.results if r.passed is not None]
        return bool(ran) and all(r.passed for r in ran)

    def decision(self, required: Sequence[str] | None = None) -> str:
        """Strict numerical decision for requested checks, not engineering approval.

        Legacy `ok` deliberately only summarizes checks that ran. Missing
        checks or unmeasured results cannot grant this scoped approval.
        """
        required = tuple(required) if required is not None else tuple(r.check_id for r in self.results)
        if any(r.passed is False for r in self.results):
            return "REJECT"
        ids = [r.check_id for r in self.results]
        if not required or len(set(ids)) != len(ids) or any(
            (r := self.get(name)) is None or r.passed is not True
            or r.value is None or not np.isfinite(r.value)
            for name in required
        ):
            return "REVIEW"
        return "APPROVED"

    @property
    def failed(self) -> list[str]:
        return [r.check_id for r in self.results if r.passed is False]

    def summary(self) -> str:
        width = max((len(r.check_id) for r in self.results), default=8)
        lines = [f"surrogate gates for {self.model or 'a model'} on {self.bundle_id} (field {self.field})"]
        for r in self.results:
            value = "" if r.value is None else f"{r.value:.3e}"
            tol = "" if r.tolerance is None else f" tol {r.tolerance:.1e}"
            lines.append(f"  {r.check_id:<{width}}  {r.status:<8} {value:<11}{tol} {r.detail}")
        lines.append(f"  -> {'ok' if self.ok else 'NOT ok'}"
                     + (f"; failed: {', '.join(self.failed)}" if self.failed else ""))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "bundle_id": self.bundle_id, "field": self.field, "ok": self.ok,
                "failed": self.failed, "decision": self.decision(), "gates": [r.to_dict() for r in self.results]}

    def record(self, ledger, *, inputs_sha256: str, tool_version: str = "1") -> list[Any]:
        """Seal every gate that ran into an ``EvidenceLedger`` (a gate that did not run gets no entry)."""
        stamp = _now()
        out = []
        for r in self.results:
            if r.passed is None:
                continue
            out.append(ledger.record(
                f"surrogate/{r.check_id}", passed=bool(r.passed), inputs_sha256=inputs_sha256,
                outputs={"value": r.value, "tolerance": r.tolerance, "detail": r.detail, "model": self.model,
                         "field": self.field},
                started_at=stamp, finished_at=stamp, name=r.check_id, category="verification",
                tool=r.tool, tool_version=tool_version))
        return out


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── the gates ─────────────────────────────────────────────────────────────────────────────────────────────
def _accuracy(predicted: Any, reference: Any, field: str, tolerance: float,
              region: Any = None) -> SurrogateGateResult:
    if reference is None:
        raise NotApplicable("no reference was given")
    if hasattr(reference, "field_array"):
        try:
            pa, ra = _field_axes(predicted, field), _field_axes(reference, field)
            aligned = pa == ra and all(np.array_equal(predicted.axis_array(a), reference.axis_array(a)) for a in pa)
        except (AttributeError, KeyError, TypeError):
            raise NotApplicable("reference field coordinates are not provided") from None
        if not aligned:
            raise NotApplicable("reference field coordinates are not explicitly aligned")
        pm, rm = getattr(predicted.manifest, "fields", None), getattr(reference.manifest, "fields", None)
        if hasattr(pm, "get") and hasattr(rm, "get"):
            pfield, rfield = pm.get(field), rm.get(field)
            if any(getattr(pfield, a, None) != getattr(rfield, a, None)
                   for a in ("unit", "location", "components")):
                raise NotApplicable("reference field units, location or component order do not match")
    pred = _cut(np.asarray(predicted.field_array(field), dtype=np.float64), region)
    ref = _cut(np.asarray(reference if not hasattr(reference, "field_array") else reference.field_array(field),
                          dtype=np.float64), region)
    if not pred.size or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        return SurrogateGateResult("accuracy", False, detail="nonfinite or empty comparison field")
    err = relative_l2(pred, ref)
    where = "the compared region" if region is None else f"the compared region ({pred.shape[0]} slices)"
    return SurrogateGateResult("accuracy", err <= tolerance, err, tolerance, f"relative L2 of '{field}' over {where}")


def _conserved_integral(bundle: Any, field: str, axis: str) -> np.ndarray:
    values = np.asarray(bundle.field_array(field), dtype=np.float64)
    coords = np.asarray(bundle.axis_array(axis), dtype=np.float64)
    if (values.ndim != 2 or _field_axes(bundle, field) != ("t", axis)
            or not _strict_coordinate(coords, values.shape[-1], minimum=2)):
        raise NotApplicable(f"'{field}' is {values.shape} on axis '{axis}' of {coords.shape}: not an integrable "
                            "grid field")
    return np.trapezoid(values, coords, axis=-1)


def _conservation(predicted: Any, reference: Any, field: str, tolerance: float,
                  axis: str, region: Any = None) -> SurrogateGateResult:
    if "t" not in predicted.axes:
        raise NotApplicable("a conservation check needs a time axis")
    integral = _conserved_integral(predicted, field, axis)
    if region is not None:
        integral = integral[region]
    if len(integral) < 2:
        raise NotApplicable("conservation needs at least two time steps")
    if not np.isfinite(integral).all():
        return SurrogateGateResult("conservation", False, detail="nonfinite predicted integral")
    i0 = float(integral[0])
    scale = max(abs(i0), float(np.max(np.abs(integral))))
    if scale <= 1e-12 * max(1.0, float(np.max(np.abs(predicted.field_array(field))))):
        raise NotApplicable("the integral of the prediction is zero to rounding: its drift is not a measurement")
    model_drift = float(np.max(np.abs(integral - i0)) / scale)
    detail = f"relative drift of the integral of '{field}' over {len(integral)} steps"
    worst = model_drift
    if reference is not None:
        if not hasattr(reference, "field_array"):
            raise NotApplicable("reference conservation requires a bundle with integration coordinates")
        if any(not np.array_equal(predicted.axis_array(a), reference.axis_array(a)) for a in ("t", axis)):
            raise NotApplicable("reference conservation coordinates do not match prediction")
        ref = _conserved_integral(reference, field, axis)
        ref = ref if region is None else ref[region]
        if len(ref) != len(integral) or not np.isfinite(ref).all():
            return SurrogateGateResult("conservation", False, detail="invalid reference integral")
        ref_scale = max(abs(float(ref[0])), float(np.max(np.abs(ref))))
        if ref_scale <= 1e-12 * max(1.0, float(np.max(np.abs(reference.field_array(field))))):
            raise NotApplicable("reference integral is zero to rounding")
        ref_drift = float(np.max(np.abs(ref - ref[0])) / ref_scale)
        detail += f"; the data drifts {ref_drift:.1e} over the same steps"
        worst = max(worst, ref_drift)
    return SurrogateGateResult("conservation", worst <= tolerance, worst, tolerance, detail)



def _boundary(predicted: Any, field: str, tolerance: float) -> SurrogateGateResult:
    """Dirichlet conditions on the edges of a structured bundle, checked on the prediction."""
    manifest = predicted.manifest
    declared = [bc for bc in manifest.physics.boundary_conditions if bc.kind == "dirichlet" and bc.field == field]
    if not declared:
        raise NotApplicable(f"the bundle declares no Dirichlet condition for '{field}'")
    values = np.asarray(predicted.field_array(field), dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        return SurrogateGateResult("boundary", False, detail="nonfinite or empty predicted field")
    scale = float(np.max(np.abs(values))) or 1.0
    missing: list[str] = []
    worst = 0.0
    checked = 0
    for bc in declared:
        side = _edge_index(values, bc.region, _field_axes(predicted, field))
        if side is None:
            missing.append(f"region '{bc.region}' does not name an edge of this bundle, so '{field}' there is unverified")
            continue
        if bc.value is None or getattr(bc, "expression", ""):
            missing.append(f"'{bc.region}' has no supported explicit numeric value")
            continue
        target = np.asarray(bc.value, dtype=np.float64)
        if target.ndim != 0 or not np.isfinite(target):
            missing.append(f"'{bc.region}' has no finite scalar target")
            continue
        deviation = float(np.max(np.abs(values[side] - target))) / max(scale, abs(float(target)))
        worst = max(worst, deviation)
        checked += 1
    if worst > tolerance:
        return SurrogateGateResult("boundary", False, worst, tolerance,
                                   f"{checked} Dirichlet condition(s) checked on '{field}' (max deviation)"
                                   + ("; " + "; ".join(missing) if missing else ""))
    if missing:
        raise NotApplicable("; ".join(missing))
    return SurrogateGateResult("boundary", checked > 0, worst, tolerance,
                               f"{checked} Dirichlet condition(s) checked on '{field}' (max deviation)")



def _edge_index(values: np.ndarray, region: str, axes: Sequence[str]) -> Any | None:
    """Turn ``"x_low"`` / ``"x_high"`` / ``"t_low"`` / ``"t_high"`` into an index of the field."""
    text = (region or "").lower()
    axis, _, side = text.partition("_")
    if axis not in axes or side not in ("low", "high"):
        return None
    position = list(axes).index(axis)
    index: list[Any] = [slice(None)] * values.ndim
    index[position] = 0 if side == "low" else -1
    return tuple(index)


def _residual(predicted: Any, field: str, equation: str, parameters: Mapping[str, float],
              tolerance: float, residual: Callable[..., np.ndarray] | None,
              region: Any = None, axes: Sequence[str] = ("t", "x")) -> SurrogateGateResult:
    if residual is None:
        if not equation:
            raise NotApplicable("no equation was named, and this library will not infer one from the prose in "
                                "physics.governing")
        key = equation.strip().lower().split("(")[0].strip()
        if key not in RESIDUALS:
            raise NotApplicable(f"'{equation}' is not one of the equations this module discretises "
                                f"({', '.join(sorted(RESIDUALS))}); pass residual= with your own operator")
        residual = RESIDUALS[key]
    values = _cut(np.asarray(predicted.field_array(field), dtype=np.float64), region)
    if values.ndim != 2:
        raise NotApplicable(f"'{field}' is {values.shape}: the residual operators work on a (time, space) field, or "
                            "a (case, space) one with axes=('case', 'x')")
    steady = axes[0] == "case"
    if tuple(axes) != _field_axes(predicted, field) or axes[1] == axes[0]:
        raise NotApplicable("residual axes do not match the field's declared order")
    if residual is conduction_residual and not steady:
        raise NotApplicable("steady conduction requires axes=('case', 'x')")
    if residual in (advection_residual, burgers_residual, diffusion_residual, wave_residual) and axes[0] != "t":
        raise NotApplicable("transient equation requires a time axis")
    first, second = _grid(predicted, axes)
    if region is not None:
        if not isinstance(region, slice) or (region.step is not None and region.step != 1):
            raise NotApplicable("residual requires a contiguous first-axis slice")
        first = first[region]
    if not (_strict_coordinate(second, values.shape[1], minimum=3)
            and (first.ndim == 1 and len(first) == values.shape[0] and len(first) >= 1 and np.isfinite(first).all()
                 if steady else _strict_coordinate(first, values.shape[0], minimum=3))):
        raise NotApplicable("residual requires aligned finite coordinates and sufficient grid points")
    if not np.isfinite(values).all() or any(not np.isfinite(v) for v in parameters.values()):
        return SurrogateGateResult("residual", False, detail="nonfinite field or PDE parameter")
    if residual is conduction_residual and parameters.get("k", 1.0) <= 0:
        return SurrogateGateResult("residual", False, detail="nonpositive conductivity")
    if residual is burgers_residual and parameters.get("nu", 0.01) < 0:
        return SurrogateGateResult("residual", False, detail="negative viscosity")
    if residual is diffusion_residual and parameters.get("alpha", 0.1) <= 0:
        return SurrogateGateResult("residual", False, detail="nonpositive diffusivity")
    r = np.asarray(residual(values, first, second, **dict(parameters)), dtype=np.float64)
    if r.shape != values.shape:
        raise ValueError(f"the residual operator returned {r.shape} for a field of {values.shape}")
    if not np.isfinite(r).all():
        return SurrogateGateResult("residual", False, detail="nonfinite residual")
    # Evaluate each steady design separately so a large-magnitude case cannot
    # hide another one. Spatial boundary points are checked by boundary gates.
    interior = _interior(r, steady=steady)
    def norm(a):
        return np.sqrt(np.mean(a ** 2, axis=-1)) if steady else np.sqrt(np.mean(a ** 2))

    magnitude = norm(interior)
    terms = _equation_terms(residual, values, first, second, parameters) if residual in RESIDUALS.values() else None
    if terms is None:
        # Custom residual's units are unknown; use its absolute RMS, not an
        # unrelated coordinate-index gradient or a falsely dimensionless norm.
        value = float(np.max(magnitude))
        detail = "absolute RMS in caller-provided residual units"
    else:
        scale = np.maximum.reduce([norm(_interior(term, steady=steady)) for term in terms])
        # Numerical cancellation floor in the units of the actual differentiated
        # terms; capped by the discretization precision, not a field-scale heuristic.
        dx = float(np.min(np.diff(second)))
        dt = None if steady else float(np.min(np.diff(first)))
        if residual is conduction_residual:
            k = abs(parameters.get("k", 1.0))
            coefficient = k / dx**2
            # Homogeneous conduction has just one differential term; division
            # by that term would make every nonzero curvature equal to one.
            if parameters.get("f", 0.0) == 0.0:
                scale = k * np.ptp(values, axis=-1) / (second[-1] - second[0])**2
        elif residual is advection_residual:
            coefficient = 1 / dt + abs(parameters.get("c", 1.0)) / dx
        elif residual is burgers_residual:
            coefficient = 1 / dt + np.max(np.abs(values)) / dx + abs(parameters.get("nu", 0.01)) / dx**2
        elif residual is diffusion_residual:
            coefficient = 1 / dt + abs(parameters.get("alpha", 0.1)) / dx**2
        else:
            coefficient = 1 / dt**2 + parameters.get("c", 1.0)**2 / dx**2
        amplitude = np.max(np.abs(values), axis=-1) if steady else np.max(np.abs(values))
        floor = 100 * np.finfo(np.float64).eps * amplitude * coefficient
        denominator = np.maximum(scale, floor)
        if not np.isfinite(denominator).all() or not np.isfinite(magnitude).all():
            return SurrogateGateResult("residual", False, detail="nonfinite residual normalization")
        ratio = np.divide(magnitude, denominator, out=np.where(magnitude == 0, 0.0, np.inf),
                          where=denominator > 0)
        value = float(np.max(ratio))
        detail = ("RMS residual / (k * field range / length²), worst steady case"
                  if residual is conduction_residual and parameters.get("f", 0.0) == 0.0
                  else "RMS residual / max RMS equation term (round-off floor; worst steady case)")
    name = getattr(residual, "__name__", "residual")
    return SurrogateGateResult("residual", bool(np.isfinite(value) and value <= tolerance), value, tolerance,
                               f"{name} on the prediction: {detail}")



def run_surrogate_gates(predicted: Any, *, reference: Any = None, field: str, model: str = "",
                        conserved: str | None = None, conserved_axis: str = "x",
                        equation: str = "", parameters: Mapping[str, float] | None = None,
                        residual: Callable[..., np.ndarray] | None = None,
                        gates: Sequence[str] = ("accuracy", "conservation", "boundary", "residual"),
                        region: Any = None, tolerance: float = 5e-2, conservation_tolerance: float = 1e-2,
                        boundary_tolerance: float = 5e-2, residual_tolerance: float = 1e-1,
                        axes: Sequence[str] = ("t", "x")) -> SurrogateGateReport:
    """Run the model-side gates over a prediction (a bundle whose field holds the model's answer).

    Known PDE residuals use physical-coordinate equation terms, with a
    characteristic domain-length curvature scale for homogeneous conduction.
    Custom callbacks return residuals in caller-defined units scored by absolute
    RMS. The strict report.decision(required=...) requires all named checks;
    legacy ok summarizes only executed gates. Neither certifies mesh convergence
    or independent provenance.

    ``region`` restricts accuracy, conservation and the residual to a slice of the first axis -- the held-out part,
    which is the only part a model's score means anything on. Boundary conditions are edge conditions and ignore
    it. ``axes`` names the two axes a residual differentiates over: ``("t", "x")`` for a transient field (the
    default), ``("case", "x")`` for a steady one stored as one row per design."""
    if any(not np.isfinite(t) or t < 0 for t in (tolerance, conservation_tolerance,
                                                  boundary_tolerance, residual_tolerance)):
        raise ValueError("Gate tolerances must be finite and nonnegative")
    report = SurrogateGateReport(model=model, bundle_id=getattr(predicted.manifest, "id", ""), field=field)
    for gate in gates:
        try:
            if gate == "accuracy":
                result = _accuracy(predicted, reference, field, tolerance, region)
            elif gate == "conservation":
                result = _conservation(predicted, reference, conserved or field, conservation_tolerance,
                                       conserved_axis, region)
            elif gate == "boundary":
                result = _boundary(predicted, field, boundary_tolerance)
            elif gate == "residual":
                result = _residual(predicted, field, equation, parameters or {}, residual_tolerance, residual, region,
                                   axes)
            else:
                raise ValueError(f"unknown gate '{gate}'; known: accuracy, conservation, boundary, residual")
        except NotApplicable as exc:
            result = SurrogateGateResult(gate, None, None, None, str(exc))
        report.results.append(result)
    return report


def run_structural_gates(mesh, prediction, *, material=None, reference=None,
                         bc_atol_m, equilibrium_rtol, constitutive_rtol,
                         displacement_rtol=None, stress_rtol=None, subject=""):
    """Static 3D structural verification on the same CAE mesh and field channels.

    Prediction and optional reference may be N-by-9 SI values (ux,uy,uz,
    xx,yy,zz,xy,yz,xz) or an aligned CAE result Mesh with explicit units and order.
    Returns the shared CheckReport; coverage and NOT RUN checks must be read,
    not just status. No applicability or engineering approval is implied.
    """
    from pinneapple_data.cae.static_fields import _from_mesh, _StructuralResult
    from pinneapple_physics.solid.static_field_checks import measure_static

    from .check_record import CheckReport, CheckResult
    from .findings import FAIL, NOT_RUN, PASS

    case = _from_mesh(mesh, material)

    def result(value):
        if hasattr(value, "point_data"):
            return case.result_from_mesh(value, stress_order=tuple(value.source.get("stress_components", ())))
        return _StructuralResult.from_channels(value)

    measured = measure_static(case, result(prediction),
                              reference=None if reference is None else result(reference))
    tolerances = (bc_atol_m, equilibrium_rtol, constitutive_rtol, displacement_rtol, stress_rtol)
    checks = []
    for (name, value), limit in zip(measured.items(), tolerances, strict=True):
        required = name in ("prescribed_displacement_m", "free_dof_equilibrium_relative", "constitutive_relative")
        if (required or value is not None) and (limit is None or not np.isfinite(limit) or limit < 0):
            raise ValueError(f"explicit finite nonnegative tolerance required for {name}")
        unit = "m" if name == "prescribed_displacement_m" else "1"
        if value is None:
            checks.append(CheckResult(name, NOT_RUN, unit=unit, message="required support or reference is absent"))
        else:
            status = PASS if np.isfinite(value) and value <= limit else FAIL
            checks.append(CheckResult(name, status, value, limit, unit=unit))
    return CheckReport.of("Static structural surrogate", checks, subject=subject,
                          notes=("No OOD/applicability, uncertainty or engineering certification assessed.",
                                 "Inspect check coverage and NOT RUN records before relying on a status."))
