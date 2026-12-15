"""The field rung: a surrogate trained on the solution field, compared at equal budget and held to the physics.

A study's surrogate rung has two kinds. ``response_surface`` fits a scalar regression to one swept input and scores
it on the quantity of interest; it is cheap and it answers exactly the question the ladder asks. ``field`` does
something else: it trains a model of the *field* the solver produced -- one field per design, on a common
coordinate -- so the answer to the study's question comes with the whole solution it was read from.

This module is the machinery behind that second kind, kept here rather than in a family because the export step and
the comparison are the same for every family that has a field:

* :class:`FieldSweep` holds what the solver produced (designs, one field per design, the coordinates) and exports it
  as a :class:`~pinneapple_data.schema.PhysicsDataBundle` -- the library's container for "the arrays of one case" --
  and as a :class:`~pinneapple_analysis.surrogate.SurrogateData` the trainers read;
* :func:`compare` trains the candidates **at equal budget** (``pinneapple_arena.regimes.run_regime_arena``: one
  split shared by every method and seed, the same ``ComputeBudget`` and the same stopping rule for every iterative
  method, the model seed varied while the data is not), scores each of them on designs it never trained on, and runs
  the physics checks of :mod:`pinneapple_veriphysics.surrogate_gates` on each prediction;
* :func:`select` applies the rule the report states, and ``FieldComparison.table()`` renders it.

Why that comparator and not another: ``pp.compare`` compares results that were already solved (it does not train, so
it cannot enforce a training budget), ``pinneapple_arena.pointwise`` trains registry architectures at equal epochs
but leaves the split, the budget and the physics columns to its caller, and ``pinneapple_autolab.study.benchmark``
compares its own POD / DeepONet families with a cross-conformal protocol. ``run_regime_arena`` is the one already
built for this job: it enforces equal data, equal compute and one stopping rule, reports the cost of every method,
and runs the physics-informed candidate against a declared PDE.

The rule the module keeps: a candidate whose residual or boundary gate fails is not the answer, however small its
relative L2 is. A prediction that is close in L2 and violates the equation it was trained on is exactly the failure
this rung exists to make visible.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.cost.equal_budget import ComputeBudget
from pinneapple_analysis.surrogate.data import SurrogateData
from pinneapple_analysis.surrogate.splits import make_splits

__all__ = ["CASE_AXIS", "DEFAULT_METHODS", "SELECTION_RULE", "FieldSweep", "FieldCandidate", "FieldComparison",
           "compare", "select"]

#: The axis a bundle stores the design index on. It is a real axis, not a time one: a steady field has no time to
#: march along, and calling the design index "t" would invite a transient residual on a steady problem.
CASE_AXIS = "case"

#: The candidates of the field rung. ``ridge`` is the cheap linear-in-the-design baseline the others have to beat,
#: ``mlp`` is the pointwise network with no physics, ``fno`` is a neural operator, and ``pinn`` is the same network
#: trained on the declared PDE as well as on the data.
DEFAULT_METHODS = ("ridge", "mlp", "fno", "pinn")

SELECTION_RULE = ("Eligible: every physics gate on the candidate's held-out field passed, for every seed. Among the "
                  "eligible candidates the lowest held-out relative L2 wins. A candidate with a smaller error whose "
                  "gates failed is reported with its numbers and not selected; when none is eligible the rung reports "
                  "that, and its failed checks are what the study's decision is made of.")


@dataclass
class FieldSweep:
    """What the solver produced that a field model is trained on.

    ``values`` is ``(n_designs, n_points)``: one steady field per design, all of them on the same ``coords``. That
    "same coordinate" is a decision the family makes and has to state -- for a wall it is the normalised thickness,
    because the physical grid differs from design to design and a field model needs one grid.

    ``pde`` is the declaration ``pinneapple_analysis.surrogate.pde`` trains the physics-informed candidate on (a
    coordinate map and coefficients by name); ``equation`` is the operator the gates evaluate the residual with
    (:data:`pinneapple_veriphysics.surrogate_gates.RESIDUALS`). The two vocabularies differ -- the trainer needs the
    coefficient wired to an input column, the gate needs the discretised operator -- so both are given, by name,
    rather than derived from each other.
    """
    designs: np.ndarray                       # (n, d)
    design_names: list[str]
    values: np.ndarray                        # (n, p)
    value_name: str
    coords: np.ndarray                        # (p,)
    coord_name: str = "x"
    value_unit: str = "1"
    governing: str = ""
    pde: dict[str, Any] = field(default_factory=dict)
    equation: str = ""
    boundary: dict[str, Any] | None = None     # {"region": "x_low", "value": 0.0}
    qoi_of: Callable[[np.ndarray], np.ndarray] | None = None    # (m, p) field -> (m,) quantity of interest
    qoi_name: str = ""
    qoi_unit: str = "1"
    source: str = ""
    citation: str = ""
    license: str = "CC0-1.0"

    def __post_init__(self) -> None:
        self.designs = np.asarray(self.designs, dtype=np.float64)
        self.values = np.asarray(self.values, dtype=np.float64)
        self.coords = np.asarray(self.coords, dtype=np.float64).reshape(-1)
        if self.designs.ndim == 1:
            self.designs = self.designs[:, None]
        if self.designs.shape[0] != self.values.shape[0]:
            raise ValueError(f"{len(self.designs)} designs but {self.values.shape[0]} fields")
        if self.values.ndim != 2 or self.values.shape[1] != self.coords.size:
            raise ValueError(f"values is {self.values.shape}: a field sweep needs (n_designs, {self.coords.size})")
        if len(self.design_names) != self.designs.shape[1]:
            raise ValueError(f"{len(self.design_names)} design names for {self.designs.shape[1]} columns")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("the swept fields carry non-finite values")

    # ------------------------------------------------------------------ what the trainers and the gates read
    @property
    def qoi(self) -> np.ndarray:
        """The quantity of interest each field implies -- the same number the scalar rung reports."""
        if self.qoi_of is None:
            raise ValueError("this sweep declares no qoi_of, so its fields imply no scalar answer")
        return np.asarray(self.qoi_of(self.values), dtype=np.float64).reshape(-1)

    def data(self) -> SurrogateData:
        """The sweep as the trainers read it: designs in, one field per design out, on the common coordinates."""
        return SurrogateData(self.designs.copy(), self.values.copy(), list(self.design_names), [self.value_name],
                             coords=self.coords.reshape(-1, 1), coord_names=[self.coord_name],
                             meta={"pde": dict(self.pde)} if self.pde else {})

    def bundle(self, values: np.ndarray | None = None, *, source: str = "") -> Any:
        """A :class:`~pinneapple_data.schema.PhysicsDataBundle` of the fields (the sweep, or a model's prediction).

        The bundle is the library's own container for this: axes ``case`` and the field's coordinate, the field on
        them, the governing equation, and -- when the sweep declares one -- the Dirichlet condition the boundary gate
        reads. ``case`` carries no unit because it is an index; the coordinate carries ``"1"`` when the family works
        in a normalised coordinate and its own unit otherwise, and the manifest says which.
        """
        from pinneapple_data.schema import AxisSpec, BoundaryCondition, Physics, PhysicsDataBundle
        from pinneapple_data.schema import Field as BundleField

        body = np.asarray(self.values if values is None else values, dtype=np.float64)
        if body.ndim != 2 or body.shape[1] != self.coords.size:
            raise ValueError(f"a bundle of this sweep needs (n, {self.coords.size}) fields, got {body.shape}")
        case = np.arange(body.shape[0], dtype=np.float64)
        conditions = []
        if self.boundary:
            conditions.append(BoundaryCondition(field=self.value_name, region=str(self.boundary["region"]),
                                                kind="dirichlet", value=float(self.boundary.get("value", 0.0)),
                                                unit=self.value_unit))
        return PhysicsDataBundle.from_arrays(
            {f"field:{self.value_name}": body, f"axis:{CASE_AXIS}": case, f"axis:{self.coord_name}": self.coords},
            fields=[BundleField.from_array(self.value_name, body, unit=self.value_unit,
                                           axes=(CASE_AXIS, self.coord_name))],
            axes=[AxisSpec(CASE_AXIS, "1"), AxisSpec(self.coord_name, "1")],
            physics=Physics(governing=self.governing, boundary_conditions=conditions),
            source=source or self.source or f"a sweep of {self.value_name}",
            license=self.license, citation=self.citation, kind="simulation",
            metadata={"coordinate": f"{self.coord_name} is reported in the family's own coordinate, see the study "
                                    "report for its definition"})


@dataclass
class FieldCandidate:
    """One row of the equal-budget table: what it is, how wrong it is, whether it kept the physics, what it cost."""
    method: str
    title: str = ""
    family: str = ""
    rel_l2: float | None = None             # held-out relative L2, the arena's mean over seeds
    rel_l2_std: float | None = None
    extrapolation_l2: float | None = None   # held out beyond the training range
    qoi_error: float | None = None          # relative error of the study's quantity, on the held-out designs
    gates: dict[str, dict[str, Any]] = field(default_factory=dict)
    train_s: float | None = None
    n_params: float | None = None
    seeds: int = 0
    eligible: bool = True
    selected: bool = False
    reason: str = ""

    @property
    def failed_gates(self) -> list[str]:
        return [name for name, gate in self.gates.items() if gate.get("passed") is False]

    @property
    def passes_gates(self) -> bool:
        """Every gate this row was asked ran and passed. A gate that could not run is not a pass."""
        return bool(self.gates) and all(gate.get("passed") is True for gate in self.gates.values())

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "title": self.title, "family": self.family, "rel_l2": self.rel_l2,
                "rel_l2_std": self.rel_l2_std, "extrapolation_l2": self.extrapolation_l2, "qoi_error": self.qoi_error,
                "gates": {k: dict(v) for k, v in self.gates.items()}, "train_s": self.train_s,
                "n_params": self.n_params, "seeds": self.seeds, "eligible": self.eligible,
                "selected": self.selected, "reason": self.reason}


@dataclass
class FieldComparison:
    """The whole table, the winner, and the arrays a family needs to turn it into its own checks."""
    rows: list[FieldCandidate]
    winner: str
    held_out: int = 0
    steps: int = 0
    steps_kind: str = ""
    seeds: int = 0
    tolerance: float = 5e-2
    rule: str = SELECTION_RULE
    notes: list[str] = field(default_factory=list)
    held_out_rows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    prediction: np.ndarray | None = None
    reference: np.ndarray | None = None
    arena_wall_s: float = 0.0
    solver_s: float = 0.0

    def row(self, method: str) -> FieldCandidate | None:
        return next((r for r in self.rows if r.method == method), None)

    @property
    def winner_row(self) -> FieldCandidate | None:
        return self.row(self.winner) if self.winner else None

    def to_dict(self) -> dict[str, Any]:
        return {"winner": self.winner, "rule": self.rule, "held_out": self.held_out, "steps": self.steps,
                "steps_kind": self.steps_kind, "seeds": self.seeds, "tolerance": self.tolerance,
                "arena_wall_s": self.arena_wall_s, "solver_s": self.solver_s, "notes": list(self.notes),
                "rows": [r.to_dict() for r in self.rows]}

    def table(self) -> list[dict[str, Any]]:
        """The rendered table: one row per candidate, the numbers a reader compares them on."""
        out = []
        for r in self.rows:
            gates = " ".join(f"{name}={'pass' if g.get('passed') else 'FAIL'}"
                             for name, g in r.gates.items())
            out.append({"method": r.method, "model": r.title or r.method,
                        "held-out relative L2": _number(r.rel_l2, r.rel_l2_std),
                        "QoI relative error": _number(r.qoi_error),
                        "physics gates": gates or "—", "train s": _number(r.train_s),
                        "parameters": _integer(r.n_params), "selected": "yes" if r.method == self.winner else ""})
        return out


def _number(value: float | None, spread: float | None = None) -> str:
    if value is None:
        return "—"
    text = f"{value:.3g}"
    return f"{text} ± {spread:.2g}" if spread else text


def _integer(value: float | None) -> str:
    return "—" if value is None else f"{int(round(value)):,}"


def select(rows: Iterable[FieldCandidate]) -> str:
    """The rule in :data:`SELECTION_RULE`: the lowest held-out error among the candidates that kept the physics.

    A row is eligible when this module marked it so *and* every gate on it passed -- the second test is here, and not
    only where the rows are built, so a caller that assembles its own table cannot pick a candidate whose equation it
    broke.
    """
    eligible = [r for r in rows if r.eligible and r.rel_l2 is not None and r.passes_gates]
    if not eligible:
        return ""
    return min(eligible, key=lambda r: float(r.rel_l2)).method


def compare(sweep: FieldSweep, *, methods: Sequence[str] = DEFAULT_METHODS, steps: int = 200, seeds: int = 2,
            split_seed: int = 0, extrapolation: str = "edge", tolerance: float = 5e-2,
            boundary_tolerance: float = 5e-2, residual_tolerance: float = 1e-1,
            residual_floor_factor: float = 2.0,
            extra_checks: Callable[[np.ndarray, np.ndarray, np.ndarray], list[dict[str, Any]]] | None = None,
            scalar_baseline: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
            scalar_baseline_name: str = "response_surface",
            log: Callable[[str], None] | None = None) -> FieldComparison:
    """Train every candidate at equal budget on ``sweep``, score it on held-out designs, and gate its physics.

    ``steps`` is the compute budget every iterative method gets (the same optimiser steps, the same warm-up, the same
    stopping rule); the same ``seeds`` and the same split are used for all of them, so the error columns differ by
    the model and not by the data or the effort. One-shot fits (``ridge``) report the time they needed.

    ``extra_checks(prediction, reference, rows) -> [{"name", "value", "limit", "detail"}]`` is how a family adds its
    own physics (a flux balance, a wall temperature); the row's ``passed`` comes from ``value <= limit``. ``scalar_baseline``
    is the study's cheap rung, fitted on the same training designs and scored on the same held-out ones, so the
    table answers "is the field model worth its cost for this question" with numbers instead of an opinion.

    The physics numbers are the **worst over the seeds** -- a gate has to hold for every seed, not on average --
    while the error columns are the arena's mean over seeds.

    The residual gate's limit is ``max(residual_tolerance, residual_floor_factor * floor)``, where ``floor`` is the
    residual of the **solver's own fields**, measured in the same run and reported as the first row of the table. A
    prediction is compared against the discretisation error of the data it is trained on, not against zero: a gate
    the reference itself could not pass decides nothing.
    """
    from pinneapple_arena.regimes import run_regime_arena

    say = log or (lambda message: None)
    data = sweep.data()
    started = time.perf_counter()
    arena = run_regime_arena(data, methods=tuple(methods), budget=ComputeBudget(steps=int(steps)), seeds=int(seeds),
                             regimes=("interpolation", "extrapolation"), split_seed=split_seed,
                             extrapolation=extrapolation, keep_models=True, threads=1, log=say)
    arena_s = time.perf_counter() - started
    base = make_splits(data, shift=extrapolation, seed=split_seed)
    reported = next((r for r in arena.regimes if r["id"] == "interpolation"), {})
    if reported.get("n_eval") not in (None, len(base.test)):
        raise RuntimeError(f"the arena scored {reported.get('n_eval')} held-out designs and this module split "
                           f"{len(base.test)}: the two protocols disagree, so the table would mix two questions")
    rows_idx = np.sort(base.test)
    reference = sweep.values[rows_idx]

    rows: list[FieldCandidate] = []
    # The solver's own fields, put through the same gates: without that row a reader cannot tell a gate that is
    # strict from one the immersed solution itself could not pass, and the residual floor it measures is the limit
    # the candidates are held to (see ``residual_floor_factor``).
    reference_row = _gate_row("the solver's own fields", title=f"immersed solver on {len(rows_idx)} designs",
                              family="reference", prediction=reference, reference=reference, sweep=sweep,
                              rows=rows_idx, tolerance=tolerance, boundary_tolerance=boundary_tolerance,
                              residual_tolerance=residual_tolerance, extra_checks=extra_checks)
    reference_row.eligible = False
    reference_row.reason = "the reference, reported for its own floors (residual, boundary) -- not a candidate"
    floor = reference_row.gates.get("residual", {}).get("value")
    limit = max(float(residual_tolerance),
                float(residual_floor_factor) * float(floor)) if floor is not None else float(residual_tolerance)
    if reference_row.gates.get("residual"):
        reference_row.gates["residual"].update({"limit": limit, "passed": bool(floor is not None and floor <= limit)})
    rows.append(reference_row)

    for row in arena.methods:
        method = row["id"]
        models = arena.fitted.get(method) or []
        result = (row.get("results") or {}).get("interpolation") or {}
        extrap = (row.get("results") or {}).get("extrapolation") or {}
        candidate = FieldCandidate(
            method=method, title=row.get("title", ""), family=row.get("family", ""),
            rel_l2=result.get("error_mean"), rel_l2_std=result.get("error_std"),
            extrapolation_l2=extrap.get("error_mean"),
            train_s=(row.get("cost") or {}).get("train_s"), n_params=(row.get("cost") or {}).get("n_params"),
            seeds=len(models))
        if not row.get("applicable"):
            candidate.eligible = False
            candidate.reason = row.get("reason", "")
            rows.append(candidate)
            continue
        if not models:
            candidate.eligible = False
            candidate.reason = "; ".join(f"{f['train_set']}: {f['error']}" for f in row.get("failures") or [])
            candidate.reason = candidate.reason or "no model was kept for this candidate"
            rows.append(candidate)
            continue
        gate_rows, qoi_errors = [], []
        for model in models:
            predicted = np.asarray(model.predict(sweep.designs[rows_idx]), dtype=np.float64).reshape(reference.shape)
            gate_rows.append(_gate_row(method, title=candidate.title, family=candidate.family, prediction=predicted,
                                       reference=reference, sweep=sweep, rows=rows_idx, tolerance=tolerance,
                                       boundary_tolerance=boundary_tolerance,
                                       residual_tolerance=limit, extra_checks=extra_checks))
            if sweep.qoi_of is not None:
                qoi_errors.append(_relative(sweep.qoi_of(predicted), sweep.qoi[rows_idx]))
        candidate.gates = _worst(gate_rows)
        candidate.qoi_error = float(np.mean(qoi_errors)) if qoi_errors else None
        candidate.eligible = bool(candidate.gates) and all(g["passed"] for g in candidate.gates.values())
        if not candidate.eligible:
            candidate.reason = "failed: " + ", ".join(candidate.failed_gates)
        rows.append(candidate)

    if scalar_baseline is not None and sweep.qoi_of is not None:
        train_idx = np.sort(base.train)
        started = time.perf_counter()
        predicted_qoi = np.asarray(scalar_baseline(sweep.designs[train_idx], sweep.qoi[train_idx],
                                                   sweep.designs[rows_idx]), dtype=np.float64).reshape(-1)
        baseline_s = time.perf_counter() - started
        rows.append(FieldCandidate(
            method=scalar_baseline_name, title="the cheap rung: one regression on the swept input",
            family="response surface", rel_l2=None, qoi_error=_relative(predicted_qoi, sweep.qoi[rows_idx]),
            train_s=baseline_s, seeds=1, eligible=False,
            reason="answered the quantity of interest only: it predicts no field, so the field gates do not apply "
                   "to it and it cannot be selected as the field model"))

    winner = select(rows[1:])
    prediction = None
    if winner:
        chosen = next(r for r in rows[1:] if r.method == winner)
        models = arena.fitted.get(winner) or []
        if models:
            prediction = np.asarray(models[0].predict(sweep.designs[rows_idx]), dtype=np.float64).reshape(
                reference.shape)
        chosen.selected = True
    notes = [
        f"equal budget: {int(steps)} optimiser steps per iterative method, {int(seeds)} seeds, one split shared by "
        f"every method ({len(base.train)} training designs, {len(rows_idx)} held out)",
        "the physics numbers are the worst over the seeds; the error columns are the arena's mean over seeds",
    ]
    if floor is not None:
        notes.append(f"the residual limit is {limit:.3g}: {float(residual_floor_factor):g} times the residual of the "
                     f"solver's own fields ({float(floor):.3g}), which is where that grid's discretisation error sits")
    baseline = next((r for r in rows if r.method == scalar_baseline_name), None)
    if baseline is not None:
        winner_row = next((r for r in rows[1:] if r.method == winner), None)
        if winner_row is not None and winner_row.qoi_error is not None and baseline.qoi_error is not None:
            verdict = "better" if winner_row.qoi_error <= baseline.qoi_error else "worse"
            notes.append(f"on the quantity of interest the field model ({winner_row.qoi_error:.3g} relative) is "
                         f"{verdict} than the {scalar_baseline_name} ({baseline.qoi_error:.3g}) at "
                         f"{baseline.train_s:.2f} s of fitting against {winner_row.train_s or float('nan'):.2f} s")
    if not winner:
        notes.append("no candidate kept the physics: the table above is the answer, and none of them is")
    return FieldComparison(rows=rows, winner=winner, held_out=len(rows_idx), steps=int(steps),
                           steps_kind="optimiser steps", seeds=int(seeds), tolerance=tolerance, notes=notes,
                           held_out_rows=rows_idx, prediction=prediction, reference=reference, arena_wall_s=arena_s)


def _gate_row(method: str, *, title: str, family: str, prediction: np.ndarray, reference: np.ndarray,
              sweep: FieldSweep, rows: np.ndarray, tolerance: float, boundary_tolerance: float,
              residual_tolerance: float,
              extra_checks: Callable[[np.ndarray, np.ndarray, np.ndarray], list[dict[str, Any]]] | None,
              ) -> FieldCandidate:
    """The accuracy, boundary and residual gates on one prediction, plus whatever the family adds."""
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    report = run_surrogate_gates(
        sweep.bundle(prediction, source=f"{title or method}: a field model's prediction"),
        reference=reference, field=sweep.value_name, model=method,
        equation=sweep.equation, gates=("accuracy", "boundary", "residual"), tolerance=tolerance,
        boundary_tolerance=boundary_tolerance, residual_tolerance=residual_tolerance,
        axes=(CASE_AXIS, sweep.coord_name))
    gates: dict[str, dict[str, Any]] = {}
    for gate in report.results:
        gates[gate.check_id] = {"value": gate.value, "limit": gate.tolerance, "passed": gate.passed,
                                "detail": gate.detail}
    if extra_checks is not None:
        for item in extra_checks(prediction, reference, rows):
            value = item.get("value")
            limit = item.get("limit")
            gates[str(item["name"])] = {
                "value": None if value is None else float(value), "limit": None if limit is None else float(limit),
                "passed": None if (value is None or limit is None) else bool(float(value) <= float(limit)),
                "detail": str(item.get("detail", ""))}
    return FieldCandidate(method=method, title=title, family=family, gates=gates)


def _worst(rows: Sequence[FieldCandidate]) -> dict[str, dict[str, Any]]:
    """The worst value of each gate over the seeds -- a gate holds only if it holds for every seed."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        for name, gate in row.gates.items():
            previous = out.get(name)
            if previous is None:
                out[name] = dict(gate)
                continue
            worst = _greater(gate.get("value"), previous.get("value"))
            kept = dict(gate if worst else previous)
            kept["passed"] = bool(previous.get("passed")) and bool(gate.get("passed"))
            out[name] = kept
    return out


def _greater(a: Any, b: Any) -> bool:
    if a is None:
        return True
    if b is None:
        return False
    return float(a) > float(b)


def _relative(predicted: np.ndarray, reference: np.ndarray) -> float:
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(reference))
    return float(np.linalg.norm(predicted - reference) / denominator) if denominator else float("inf")
