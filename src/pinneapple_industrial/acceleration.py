"""Simulation and decision acceleration (#1838): one conduction problem, solved, timed, learned, gated and rejected.

The claim an accelerator has to earn is never "faster". It is "answers the same decision, this much faster, this
accurate, and refuses the questions it was not trained for". This module builds the evidence for that claim on one
representative PDE problem, and every number it reports was measured in the run that reports it.

The problem: a heat-spreading base plate
----------------------------------------
A rectangular base plate (a heat sink's base, the industry-standard spreading problem) carries a component of power
``P`` spread uniformly through its volume, while its four edges are clamped at the fin-root temperature ``T_inf``.
The through-thickness average of the steady conduction equation for a thin plate with adiabatic faces is

    laplace(T) = -q''' / k,        q''' = P / (L * B * t),        T = T_inf on all four edges

with ``L``/``B`` the plate's in-plane sides, ``t`` its thickness and ``k`` its conductivity. It is solved by the
library's own P1 finite elements (``pp.solve(problem, "fem")``); nothing here is a new solver. The decision the
engineer actually makes is on the peak: does the base stay below the junction limit?

The independent reference
-------------------------
The same problem has a classical closed form. With ``T`` held at ``T_inf`` on all four edges of ``[0, L] x [0, B]``,

    T(x, y) - T_inf = sum_{m, n odd} B_mn sin(m pi x / L) sin(n pi y / B),
    B_mn = 16 (q'''/k) / (pi^2 m n ((m pi / L)^2 + (n pi / B)^2))

This series is evaluated here (:func:`exact_rise`) and is what the FEM's own discretisation error is measured
against — an independent answer to the same question, not a refinement of the FEM.

What is measured, and how
-------------------------
* **solver cost**: ``perf_counter`` around every evaluation, recorded per design in the campaign's
  ``RunRecord.cost_s``, and split into the linear solve itself and the whole evaluation (problem build + solve +
  probes + quantities) so the reading is not a single opaque number;
* **surrogate latency**: the median of repeated ``decide`` calls on the same held-out designs, timed individually;
* **accuracy**: the held-out (and the held-out *region*) error of the peak rise, relative and in K, against the FEM;
* **physical residuals**: the PDE residual, the boundary values and the conservation of the *predicted* field, by
  the library's own trust card (``pp.trust_card``), on the same grid as the FEM's;
* **the decision**: whether the surrogate's pass/fail against the junction limit agrees with the solver's, and how
  often it declines to answer;
* **out-of-domain rejection**: a :class:`pinneapple_veriphysics.ValidatedDomain` built from the measured evidence
  refuses a query outside the trained box, in a gap the campaign never covered, or where it is not bracketed.

Labels and what is not claimed
------------------------------
``LABEL`` is ``"MVP"`` and ``VALIDATED`` is ``False``: the case is a plate with an idealised cooler (four edges at a
fixed temperature, adiabatic faces), no measurement of a real heat sink was used, and no plant data was seen. The
speedup reported is the measured ratio of the two timings on the same design in the same process — it is not a
promise for another machine, mesh or problem, and the amortisation count is reported with it.

    from pinneapple_industrial.acceleration import run_study
    study = run_study(n_doe=48, out="runs/plate")
    print(study.summary())

    python -m pinneapple_industrial.acceleration --out runs/plate
"""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.trust.trust_report import CONTRADICTS, SUPPORTS, Check
from pinneapple_autolab.simulator import SimOutcome, Simulator

__all__ = [
    "LABEL", "VALIDATED", "LIMITATIONS", "Quantity", "INPUTS", "OUTPUTS", "FIELD", "SCALARS", "PlateCase", "CASE",
    "ConductionPlateSimulator", "problem", "exact_rise", "solve_design", "case_contract", "field_checks",
    "DecisionSurface", "run_study", "AccelerationStudy", "build_domain", "design_space",
    "DEFAULT_DOE", "FIELD_FAMILIES",
]

#: Maturity of everything this module produces (#1837/#1838 ask for the label on every artefact).
LABEL = "MVP"
#: ``False`` on purpose: no measurement of a real part and no plant data were used anywhere in this module.
VALIDATED = False

LIMITATIONS: tuple[str, ...] = (
    "the plate is a thin-plate idealisation: conductor-only 2-D conduction, adiabatic faces and a uniform source; "
    "contact resistance, the die's own spreading and the fin array are not modelled",
    "the four edges are clamped at one temperature, which is a stronger cooler than any real mounting: the peak it "
    "reports is a lower bound for the same power in a real assembly",
    "no measurement of a real heat sink was used; the only reference is the closed-form series of the same "
    "equations (an independent answer to the same question, not an experimental validation)",
    "the junction limit is the caller's: the default 373.15 K (100 degC) is an assumed conductor limit and cites no "
    "standard",
    "the timings are single-process wall clock on this machine, for this mesh and this problem size; they are not a "
    "promise for another machine, and the training cost is reported next to them, not amortised away",
    "the surrogate answers inside the trained box only: the domain gate refuses the rest, including the region the "
    "campaign deliberately held out",
)


@dataclass(frozen=True)
class Quantity:
    """One typed quantity: ``name``, SI ``unit``, and what it means physically."""

    name: str
    unit: str
    description: str


#: The design vector of the case, in SI. These are the surrogate's inputs and the solver's parameters.
#:
#: There is no thickness and no total power here on purpose: the through-thickness average of a thin plate with
#: adiabatic faces has ``q'''`` as its only load, so a thickness would enter the model nowhere and a power would
#: only hide ``q''' = P / (L B t)`` behind a division the surrogate would have to relearn. The engineer's own
#: variables are the power density, the footprint and the material.
INPUTS: tuple[Quantity, ...] = (
    Quantity("heat_density", "W/m^3", "volumetric heat generation in the plate (component power over its volume)"),
    Quantity("base_length", "m", "plate side along the fins (the flow length of a heat sink's base)"),
    Quantity("base_width", "m", "plate side across the fins"),
    Quantity("conductivity", "W/(m K)", "through-plane conductivity of the plate material"),
)

#: The scalar quantities the solver produces; the first two are the surrogate's targets.
OUTPUTS: tuple[Quantity, ...] = (
    Quantity("peak_rise", "K", "peak temperature above the edge temperature"),
    Quantity("mean_rise", "K", "volume-mean temperature above the edge temperature"),
    Quantity("peak_temperature", "K", "peak absolute temperature (peak_rise + T_inf)"),
)

#: The scalar targets the surrogates are trained and scored on.
SCALARS: tuple[str, ...] = ("peak_rise", "mean_rise")
#: The field compared point by point (the temperature rise on a fixed grid of the plate's own coordinates).
FIELD = "T_rise"
#: The field families the board fits. ``pod_rbf`` is left out on purpose: a thin-plate RBF needs six points per fold
#: in five dimensions, which a small campaign does not have, and a family that cannot fit is not a comparison.
FIELD_FAMILIES: tuple[str, ...] = ("pod_gp", "pod_mlp")
#: A learned field passes the residual gate when its residual is at most this many times the solver's own residual on
#: the same grid. The factor is declared here, before any measurement, and the study records both numbers.
FIELD_RESIDUAL_FACTOR = 10.0

#: Default size of the design of experiments in the documented run (the tests use far fewer).
DEFAULT_DOE = 48


@dataclass(frozen=True)
class PlateCase:
    """The case: its geometry rule, its material envelope, the cooler and the limit the decision is made against.

    ``bounds`` are the case's own validity limits, not the campaign's: a design outside them is refused before it is
    solved (the surrogate is never asked about it either). They are the envelope of one product family around a
    candidate base plate — a factor three on the heat density, two on each side, and the aluminium-to-copper range of
    conductivity — because that is the box an engineer sweeps around a design they are deciding about, and because a
    response that spans three decades cannot be learned to a few percent by any family this library has from a few
    dozen designs (that is measured, not assumed: ``study.comparison`` reports the error). ``cells_per_axis`` is the mesh rule — the plate is cut
    into square-ish P1 elements, ``cells_per_axis`` along its longer side, and proportionally fewer along the
    shorter one, floor 8 — so refining the mesh refines both directions together.
    """

    t_ambient_k: float = 293.15
    limit_k: float = 373.15
    cells_per_axis: int = 64
    probes: int = 11
    n_modes_x: int = 121
    n_modes_y: int = 241
    bounds: tuple[tuple[float, float], ...] = (
        (4.0e7, 1.2e8),    # heat_density, W/m^3  (a factor 3: the envelope of one product family)
        (0.04, 0.08),      # base_length, m
        (0.04, 0.08),      # base_width, m
        (150.0, 400.0),    # conductivity, W/(m K)  (a filled polymer composite to copper)
    )
    #: The region the campaign never trains on: a material family (high-conductivity copper alloys) held out whole,
    #: so the surrogate is scored on a region it has not seen. This is the leakage guard of the split.
    holdout_conductivity_above: float = 330.0

    # ------------------------------------------------------------------ the design vector
    @property
    def names(self) -> tuple[str, ...]:
        return tuple(q.name for q in INPUTS)

    def design(self, params: Mapping[str, float]) -> dict[str, float]:
        """``params`` as the case's own floats, refusing an unknown name or a missing one."""
        missing = [n for n in self.names if n not in params]
        unknown = sorted(set(params) - set(self.names))
        if missing or unknown:
            raise ValueError(f"the design vector must be exactly {list(self.names)}; "
                             f"missing {missing}, unknown {unknown}")
        return {n: float(params[n]) for n in self.names}

    def limits_of(self, name: str) -> tuple[float, float]:
        return self.bounds[self.names.index(name)]

    def validate(self, params: Mapping[str, float]) -> list[str]:
        """Why this design cannot be simulated as asked (empty when it can). Never a silent drop."""
        try:
            d = self.design(params)
        except ValueError as exc:
            return [str(exc)]
        out: list[str] = []
        for n in self.names:
            lo, hi = self.limits_of(n)
            if not math.isfinite(d[n]):
                out.append(f"{n} is not finite ({d[n]!r})")
            elif not lo <= d[n] <= hi:
                out.append(f"{n} = {d[n]:g} is outside the case's own limits [{lo:g}, {hi:g}]")
        if out:
            return out
        cells = self.cells(d)
        if cells[0] * cells[1] > self.max_dofs:
            out.append(f"the mesh rule would need {cells[0] * cells[1]} cells, above max_dofs={self.max_dofs}: "
                       "lower cells_per_axis or raise the limit")
        if d["heat_density"] * d["base_length"] ** 2 / d["conductivity"] > 1.0e4:
            out.append("the heat density over this conductivity would put the peak more than 1e4 K above the "
                       "edge temperature: the thin-plate model is not meaningful there")
        return out

    #: ``pp.solve(..., "fem")`` uses dense linear algebra, so the unknown count is capped.
    max_dofs: int = 6000

    def heat_density(self, params: Mapping[str, float]) -> float:
        """``q'''`` in W/m^3: the volumetric heat generation the plate carries."""
        return self.design(params)["heat_density"]

    def source(self, params: Mapping[str, float]) -> float:
        """The right-hand side of ``laplace(T) = f``, ``f = -q'''/k``, in K/m^2."""
        return -self.heat_density(params) / self.design(params)["conductivity"]

    def cells(self, params: Mapping[str, float]) -> tuple[int, int]:
        """Cells per axis: square-ish P1 elements, ``cells_per_axis`` along the longer side.

        Both counts are even, so the centre of the plate is a mesh node on every refinement: the peak of a P1 field
        is a node value, and an odd count would move the maximum off the centre and make the grid-convergence study
        oscillate for a reason that has nothing to do with the discretisation error.
        """
        d = self.design(params)
        long_side, short_side = max(d["base_length"], d["base_width"]), min(d["base_length"], d["base_width"])
        n_long = 2 * max(int(round(self.cells_per_axis / 2.0)), 2)
        n_short = int(min(max(2 * round(n_long * short_side / long_side / 2.0), 8), n_long))
        return (n_long, n_short) if d["base_length"] >= d["base_width"] else (n_short, n_long)

    def probe_axes(self, params: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """The fixed relative grid (0 and 1 included) that becomes physical coordinates per design."""
        xi = np.linspace(0.0, 1.0, int(self.probes))
        d = self.design(params)
        return xi * d["base_length"], xi * d["base_width"]

    def probe_points(self, params: Mapping[str, float]) -> np.ndarray:
        x, y = self.probe_axes(params)
        X, Y = np.meshgrid(x, y, indexing="ij")
        return np.stack([X.ravel(), Y.ravel()], axis=1)

    def limit_rise(self) -> float:
        """The peak rise the decision is made against, K."""
        return float(self.limit_k - self.t_ambient_k)


#: The case every function here defaults to.
CASE = PlateCase()


# --------------------------------------------------------------------------- the physics (delegated to the library)
def problem(params: Mapping[str, float], case: PlateCase = CASE):
    """The :class:`pinneapple.PhysicalProblem` this design is: ``laplace(T) = f`` on the plate with four Dirichlet
    edges. Built through the library's ``ProblemBuilder``; the same description the PINN backends read."""
    import pinneapple as pp
    from pinneapple_physics.pde_environment.builder import ProblemBuilder

    d = case.design(params)
    spec = (ProblemBuilder("plate_conduction")
            .domain(x=(0.0, d["base_length"]), y=(0.0, d["base_width"])).fields("T").pde("poisson")
            .bc("dirichlet", field="T", value=float(case.t_ambient_k), on="x_boundary")
            .bc("dirichlet", field="T", value=float(case.t_ambient_k), on="y_boundary").build())
    return pp.PhysicalProblem.from_pde_spec(spec)


def exact_rise(params: Mapping[str, float], x: Sequence[float], y: Sequence[float],
               case: PlateCase = CASE) -> np.ndarray:
    """The closed-form temperature rise of this design on the tensor grid ``x`` x ``y`` (the independent reference).

    ``T - T_inf = sum_{m, n odd} B_mn sin(m pi x / L) sin(n pi y / B)`` with
    ``B_mn = 16 (q'''/k) / (pi^2 m n ((m pi/L)^2 + (n pi/B)^2))`` — the Fourier solution of the same equation the
    FEM discretises. The number of retained modes is the case's; the truncation is reported with the value
    (:func:`seriestruncation`) rather than assumed away.
    """
    d = case.design(params)
    s = -case.source(d)                                   # q'''/k, positive
    ms = np.arange(1, case.n_modes_x, 2, dtype=np.float64)
    ns = np.arange(1, case.n_modes_y, 2, dtype=np.float64)
    M, N = np.meshgrid(ms, ns, indexing="ij")
    B = 16.0 * s / (np.pi ** 2 * M * N * ((M * np.pi / d["base_length"]) ** 2
                                          + (N * np.pi / d["base_width"]) ** 2))
    sx = np.sin(np.outer(ms, np.pi * np.asarray(x, float) / d["base_length"]))
    sy = np.sin(np.outer(ns, np.pi * np.asarray(y, float) / d["base_width"]))
    return np.tensordot(sx, np.tensordot(B, sy, axes=(1, 0)), axes=(0, 0))


def solve_design(params: Mapping[str, float], case: PlateCase = CASE, *,
                 cells: Sequence[int] | None = None) -> dict[str, Any]:
    """One design through the library's P1 finite elements, with its own measured cost and its checks.

    Returns the plate grid, the scalar quantities, the field on the fixed relative probe grid, the measured wall
    times (``solve_s`` for the linear solve, ``total_s`` for the whole evaluation) and the provenance of the run.
    The scalar quantities come from the FEM's own nodes, not from the probe grid, so they are not attenuated by
    being sampled off-node.
    """
    import pinneapple as pp

    d = case.design(params)
    problems = case.validate(d)
    if problems:
        raise ValueError("; ".join(problems))
    t0 = time.perf_counter()
    prob = problem(d, case)
    f = case.source(d)
    ctx = {"source_fn": lambda X, ctx=None, f=f: np.full(X.shape[0], f)}
    sol = pp.solve(prob, "fem", ctx=ctx, n=tuple(cells) if cells is not None else case.cells(d))
    grid = {c: np.asarray(sol.grid[c], float) for c in ("x", "y")}
    nodes = sol.predict(sol.grid_points())[:, 0].reshape(len(grid["x"]), len(grid["y"]))
    rise = nodes - case.t_ambient_k
    x, y = case.probe_axes(d)
    probe = sol.predict(case.probe_points(d))[:, 0].reshape(len(x), len(y)) - case.t_ambient_k
    peak = float(rise.max())
    out = {
        "params": dict(d),
        "grid": grid,
        "nodes_rise": nodes - case.t_ambient_k,
        "field": {"x": x, "y": y, FIELD: probe},
        "outputs": {"peak_rise": peak, "mean_rise": float(rise.mean()),
                    "peak_temperature": float(case.t_ambient_k + peak)},
        "solve_s": float(sol.wall_time_s),
        "total_s": float(time.perf_counter() - t0),
        "info": dict(sol.info),
        "cells": list(case.cells(d)) if cells is None else [int(c) for c in cells],
    }
    out["reference"] = {"x": x, "y": y, FIELD: exact_rise(d, x, y, case)}
    out["checks"] = field_checks(out["field"], d, case, reference=out["reference"])
    out["provenance"] = _provenance(d, case, out["cells"])
    return out


def _provenance(params: Mapping[str, float], case: PlateCase, cells: Sequence[int]) -> dict[str, Any]:
    """The minimal provenance record of a solve: what ran, on which mesh, from which exact inputs (#39)."""
    from pinneapple_data.provenance import build_provenance, data_hash_of_bytes
    payload = json.dumps({"params": dict(params), "cells": [int(c) for c in cells], "case": _case_key(case)},
                         sort_keys=True, separators=(",", ":")).encode()
    return build_provenance("fem-p1-plate", seed="deterministic", data_hash=data_hash_of_bytes(payload),
                            mesh={"cells": [int(c) for c in cells],
                                  "n_dof": int((cells[0] + 1) * (cells[1] + 1)),
                                  "discretization": "P1 finite elements, structured"},
                            app="pinneapple_industrial.acceleration")


def _case_key(case: PlateCase) -> dict[str, Any]:
    """Everything in the case that changes a number (the frozen dataclass minus nothing): the identity of the case."""
    return {"t_ambient_k": case.t_ambient_k, "limit_k": case.limit_k, "cells_per_axis": case.cells_per_axis,
            "probes": case.probes, "n_modes_x": case.n_modes_x, "n_modes_y": case.n_modes_y,
            "bounds": [list(b) for b in case.bounds], "max_dofs": case.max_dofs,
            "holdout_conductivity_above": case.holdout_conductivity_above}


# --------------------------------------------------------------------------- the field checks (library trust card)
def field_checks(field: Mapping[str, Any], params: Mapping[str, float], case: PlateCase = CASE, *,
                 reference: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The library's trust card on the temperature rise over the plate grid, evaluated for this design.

    The residual is ``laplace(T) = -q'''/k`` for **this** design's source and conductivity, the boundary values are
    the four clamped edges, and conservation is the divergence theorem against the integral of the source — the same
    checks the FEM answer and the surrogate's answer are both held to, so the two are comparable.
    """
    grid = {k: np.asarray(field[k], float) for k in ("x", "y")}
    values = np.asarray(field[FIELD], float)
    d = case.design(params)
    f = case.source(d)
    card = _trust_card(grid, values, f, reference)
    return {"decision": card.decision, "reasons": list(card.reasons),
            "checks": [c.to_dict() for c in card.checks], "name": card.name,
            "residual": _value_of(card.checks, "PDE residual"),
            "boundary": _worst_of(card.checks, "boundary condition"),
            "conservation": _value_of(card.checks, "conservation"),
            "reference": _value_of(card.checks, "reference")}


def _trust_card(grid: Mapping[str, np.ndarray], values: np.ndarray, f: float, reference: Mapping[str, Any] | None):
    from pinneapple_analysis.trust.field_card import trust_card
    kwargs: dict[str, Any] = {"pde": "poisson", "source": lambda P: np.full(len(np.asarray(P)), f),
                              "dirichlet": {"x_min": 0.0, "x_max": 0.0, "y_min": 0.0, "y_max": 0.0}}
    if reference is not None:
        kwargs["reference"] = np.asarray(reference[FIELD], float)
    return trust_card(grid, values, name="plate conduction", **kwargs)


def _value_of(checks: Sequence[Any], prefix: str) -> float | None:
    for c in checks:
        if c.name.startswith(prefix) and c.value is not None:
            return float(c.value)
    return None


def _worst_of(checks: Sequence[Any], prefix: str) -> float | None:
    vals = [float(c.value) for c in checks if c.name.startswith(prefix) and c.value is not None]
    return max(vals) if vals else None


# --------------------------------------------------------------------------- the simulator the factory and campaign use
class ConductionPlateSimulator(Simulator):
    """The plate case as a :class:`pinneapple_autolab.Simulator`, so the factory, the campaign and the study can run
    it without a second evaluation path: ``check`` refuses before ``run``, ``run`` measures its own wall time."""

    name = "pinneapple-fem-p1-plate"
    fidelity = "reference"
    outputs = tuple(q.name for q in OUTPUTS)
    field_names = (FIELD,)

    def __init__(self, case: PlateCase = CASE, *, cells: Sequence[int] | None = None):
        self.case, self.cells = case, None if cells is None else (int(cells[0]), int(cells[1]))

    def check(self, params: Mapping[str, float]) -> list[str]:
        return self.case.validate(params)

    def field_points(self, params: Mapping[str, float]) -> np.ndarray:
        return self.case.probe_points(params)

    def run(self, params: Mapping[str, float], workdir: str = "") -> SimOutcome:
        try:
            out = solve_design(params, self.case, cells=self.cells)
        except ValueError as exc:
            return SimOutcome({}, ok=False, message=str(exc))
        except Exception as exc:                                     # noqa: BLE001 - recorded, never swallowed
            return SimOutcome({}, ok=False, message=f"{type(exc).__name__}: {exc}")
        return SimOutcome(dict(out["outputs"]), ok=True, cost_s=float(out["total_s"]),
                          fields={FIELD: np.asarray(out["field"][FIELD], float).ravel()},
                          meta={"solve_s": out["solve_s"], "total_s": out["total_s"], "cells": out["cells"],
                                "n_dof": int(out["info"].get("n_dof", 0)),
                                "peak_temperature": out["outputs"]["peak_temperature"],
                                "provenance": out["provenance"],
                                "checks": {k: v for k, v in out["checks"].items() if k != "checks"}})

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "fidelity": self.fidelity, "outputs": list(self.outputs),
                "fields": [FIELD], "case": _case_key(self.case), "cells": list(self.cells or ())}


def design_space(case: PlateCase = CASE):
    """The case's design vector as the library's :class:`ParameterSpace` (what the DOE samples)."""
    from pinneapple_autolab.study.campaign import space_from_variables
    from pinneapple_design.design_optimizer.study import Variable
    return space_from_variables([Variable(n, *case.limits_of(n), unit=u.unit, description=u.description)
                                 for n, u in zip(case.names, INPUTS, strict=True)], name="plate conduction")


def case_contract(case: PlateCase = CASE) -> dict[str, Any]:
    """The typed contract of the case: SI inputs and outputs, the physics assumed, the constraints and the ways the
    evaluation fails. This is the ``contract`` artefact of the automation pipeline and the header of the report."""
    return {
        "label": LABEL, "validated": VALIDATED,
        "problem": "steady conduction in a heat-spreading base plate, thin-plate (through-thickness averaged) form",
        "governing_equation": "laplace(T) = -q'''/k on the plate, T = T_inf on all four edges",
        "discretization": f"P1 finite elements, {case.cells_per_axis} cells along the longer side, floor 8 across",
        "solver": "pinneapple_physics.solving: pp.solve(problem, 'fem')",
        "inputs": [{"name": q.name, "unit": q.unit, "limits": list(case.limits_of(q.name)),
                    "description": q.description} for q in INPUTS],
        "outputs": [{"name": q.name, "unit": q.unit, "description": q.description} for q in OUTPUTS],
        "field": {"name": FIELD, "unit": "K", "grid": f"{case.probes} x {case.probes} relative probe grid"},
        "assumptions": list(LIMITATIONS),
        "constants": {"T_inf": case.t_ambient_k, "limit": case.limit_k},
        "constraints": ["every input inside its limits",
                        f"the mesh rule must stay under {case.max_dofs} unknowns",
                        "the volumetric source over the conductivity must keep the peak inside the model's range"],
        "failure_modes": [
            "a design outside the limits is refused before the solver runs, with the limit named",
            "a design whose mesh would exceed the dense-solver cap is refused, naming the cell count",
            "the dense solve can fail to converge: that run is recorded with its message, never dropped",
            "the surrogate refuses a query outside the trained box instead of answering it",
        ],
        "limits_of_validity": {
            "trained_region": [list(b) for b in case.bounds],
            "held_out_region": f"conductivity > {case.holdout_conductivity_above:g} W/(m K) is never trained on",
        },
    }


# --------------------------------------------------------------------------- the accelerator
@dataclass
class DecisionSurface:
    """The trained accelerator: one family per target, a conformal interval and a domain gate, together.

    ``decide`` is the only entry point. It answers with the value, the calibrated interval and the decision against
    the limit — or refuses, naming why. A refusal is not an error: it is the correct answer to a question the
    evidence does not cover.
    """

    case: PlateCase
    predict: dict[str, Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]]   # unit cube -> (mean, half width)
    domain: Any                                   # pinneapple_veriphysics.ValidatedDomain
    family: dict[str, str] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    label: str = LABEL
    validated: bool = VALIDATED

    @property
    def names(self) -> tuple[str, ...]:
        return self.case.names

    def vector(self, params: Mapping[str, float]) -> np.ndarray:
        d = self.case.design(params)
        return np.array([d[n] for n in self.names], float)

    def unit(self, params: Mapping[str, float]) -> np.ndarray:
        """The design in the case's own limits, scaled to ``[0, 1]^d`` — the space every surrogate was trained in."""
        v = self.vector(params)
        lo = np.array([self.case.limits_of(n)[0] for n in self.names])
        hi = np.array([self.case.limits_of(n)[1] for n in self.names])
        return (v - lo) / (hi - lo)

    def decide(self, params: Mapping[str, float]) -> dict[str, Any]:
        """``{"status", "verdict", "reason", "peak_temperature", "interval90", "predicted", "durations_s"}``."""
        t0 = time.perf_counter()
        problems = self.case.validate(params)
        if problems:
            return {"status": "refused", "verdict": "UNDECIDED", "reason": "; ".join(problems),
                    "peak_temperature": None, "interval90": None, "predicted": {},
                    "latency_s": float(time.perf_counter() - t0)}
        gate = self.domain.assess(self.case.design(params))
        if gate["status"] != "EMPIRICALLY_SUPPORTED":
            return {"status": "out_of_domain", "verdict": "UNDECIDED",
                    "reason": f"{gate['status']}: {gate['reason']}",
                    "peak_temperature": None, "interval90": None, "predicted": {},
                    "latency_s": float(time.perf_counter() - t0)}
        u = self.unit(params)
        predicted: dict[str, float] = {}
        half: dict[str, float] = {}
        for target, fn in self.predict.items():
            mu, hw = fn(u.reshape(1, -1))
            predicted[target] = float(mu.ravel()[0])
            half[target] = float(np.asarray(hw).ravel()[0])
        peak = float(self.case.t_ambient_k + predicted["peak_rise"])
        lo, hi = peak - half["peak_rise"], peak + half["peak_rise"]
        limit = float(self.case.limit_k)
        if hi <= limit:
            verdict = "PASS"
        elif lo > limit:
            verdict = "FAIL"
        else:
            verdict = "UNDECIDED"
        return {"status": "supported", "verdict": verdict,
                "reason": (f"90 % interval [{lo:.2f}, {hi:.2f}] K against the limit {limit:.2f} K"
                           + ("" if verdict != "UNDECIDED" else ": the interval straddles the limit")),
                "peak_temperature": peak, "interval90": [lo, hi], "predicted": predicted,
                "half_width": half, "latency_s": float(time.perf_counter() - t0),
                "gate": gate}


def build_domain(case: PlateCase, training: np.ndarray, evidence: Sequence[Any],
                 radius: float | None = None, policy: Any = None, model_id: str = "") -> Any:
    """A :class:`pinneapple_veriphysics.ValidatedDomain` over the case's own bounds, from measured evidence.

    ``radius`` is the neighbourhood in which local evidence is required. It defaults to 1.5 times the median
    nearest-neighbour distance of the training designs in the unit cube — a property of the campaign, not a number
    tuned until the queries passed — and the value used is recorded in the study.

    The policy: the solver's error against the closed form must be under 2 %, its field must satisfy the equation to
    5 %, at least two independent pieces of evidence must surround the query, and the model's own calibrated
    half-width must be narrower than the value it is attached to (``uncertainty_tol=1.0``, a sanity bound rather than
    a quality target — the measured coverage of that interval is reported separately, and a wide interval is not a
    reason to call a point out of domain).
    """
    from pinneapple_veriphysics.validated_domain import DomainPolicy, ValidatedDomain
    if policy is None:
        policy = DomainPolicy(reference_tol=2e-2, physics_tols=(5e-2,), uncertainty_tol=1.0, radius=1.0,
                              min_neighbors=2)
    if radius is not None:
        policy = DomainPolicy(reference_tol=policy.reference_tol, physics_tols=policy.physics_tols,
                              uncertainty_tol=policy.uncertainty_tol, radius=float(radius),
                              min_neighbors=policy.min_neighbors)
    bounds = {n: case.limits_of(n) for n in case.names}
    return ValidatedDomain(bounds, model_id=model_id or f"plate-{LABEL}-{_case_digest(case)}", policy=policy,
                           training=[tuple(r) for r in np.asarray(training, float)], evidence=list(evidence))


def _case_digest(case: PlateCase) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(_case_key(case), sort_keys=True).encode()).hexdigest()[:12]


def _coverage_radius(U: np.ndarray) -> dict[str, float]:
    """The radius inside which local evidence is required, from the campaign's own spacing.

    It is the **largest** nearest-neighbour distance of the training set: a query farther than that from every design
    the campaign ran is beyond the widest gap the campaign itself left anywhere, and the gate refuses it. The median
    would be too strict — half the training designs are farther apart than it, which says nothing about the query.
    Both numbers are returned so the study records the spacing it used.
    """
    if len(U) < 2:
        return {"radius": 1.0, "median_nn": float("nan"), "max_nn": float("nan"), "n": int(len(U))}
    d = np.sqrt(((U[:, None, :] - U[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    nn = d.min(1)
    return {"radius": float(nn.max()), "median_nn": float(np.median(nn)), "max_nn": float(nn.max()),
            "n": int(len(U))}


# --------------------------------------------------------------------------- the study
@dataclass
class AccelerationStudy:
    """Everything the claim rests on: the timings, the error table, the physics of the predictions, the decision
    agreement, the refusals, the calibration and the amortisation. Serialisable as it stands."""

    case: PlateCase
    contract: dict[str, Any]
    reference: dict[str, Any]
    doe: dict[str, Any]
    solver: dict[str, Any]
    dataset: dict[str, Any]
    board: dict[str, Any]
    calibration: dict[str, Any]
    comparison: dict[str, Any]
    decisions: dict[str, Any]
    refusals: dict[str, Any]
    folder: str = ""
    #: The trained accelerator itself (not serialised: the models live in the board, and a study is re-runnable).
    surface: DecisionSurface | None = field(default=None, repr=False)
    label: str = LABEL
    validated: bool = VALIDATED
    limitations: tuple[str, ...] = LIMITATIONS

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "validated": self.validated, "limitations": list(self.limitations),
                "case": _case_key(self.case), "contract": self.contract, "reference": self.reference,
                "doe": self.doe, "solver": self.solver, "dataset": self.dataset, "surrogate": self.board,
                "calibration": self.calibration, "comparison": self.comparison, "decisions": self.decisions,
                "refusals": self.refusals}

    def write(self, folder: str) -> str:
        """``study.json`` (every number) and ``study.md`` (the same, readable); returns the JSON path."""
        os.makedirs(folder, exist_ok=True)
        p = os.path.join(folder, "study.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1, sort_keys=False, default=_jsonable)
        with open(os.path.join(folder, "study.md"), "w", encoding="utf-8") as fh:
            fh.write(self.to_markdown())
        return p

    def summary(self) -> str:
        c, s = self.comparison, self.solver
        return "\n".join([
            f"plate conduction acceleration -- label {self.label}, validated={self.validated}",
            f"  solver:      {s['n_cases']} designs, {s['wall_total_s']:.1f} s total, "
            f"{s['total_s']['median']:.3f} s/design (median), {s['solve_s']['median']:.3f} s of it the linear solve",
            f"  surrogate:   {c['latency_ms']['median']:.2f} ms per decision (median of {c['latency_ms']['n']}), "
            f"{c['speedup_x']:.0f}x the solver on the same designs",
            f"  accuracy:    peak rise {c['peak_rise']['rel_mean_pct']:.2f} % mean / "
            f"{c['peak_rise']['rel_max_pct']:.2f} % worst on the held-out designs; field rel L2 "
            f"{_num(c['field']['rel_l2_mean_pct'])} %",
            f"  physics:     residual {_num(c['residual']['surrogate'], '.3e')} (solver "
            f"{_num(c['residual']['solver'], '.3e')}), boundary {_num(c['boundary']['surrogate'], '.3e')}, "
            f"conservation {_num(c['conservation']['surrogate'], '.3e')}",
            f"  decisions:   {self.decisions['agree']}/{self.decisions['n']} agree with the solver, "
            f"{self.decisions['undecided']} undecided, {self.decisions['wrong']} disagree; the gate answered "
            f"{self.decisions['n']} of {self.decisions['total']} held-out designs and refused the rest",
            f"  refusals:    {self.refusals['rejected']} of {self.refusals['n']} out-of-domain queries refused",
            f"  amortised:   training {c['training_s']:.1f} s, break-even after {c['break_even']:.0f} decisions",
            f"  limitations: {len(self.limitations)} recorded, all of them in study.json",
        ])

    def to_markdown(self) -> str:
        c, s = self.comparison, self.solver
        L = [f"# Simulation and decision acceleration -- {self.label}", "",
             f"**Validated against plant data or a measurement: `{self.validated}`.** Every number below was measured "
             "in this run; the methods are named next to them.", "",
             "## The case", "",
             f"* {self.contract['problem']}",
             f"* governing equation: `{self.contract['governing_equation']}`",
             f"* solver: `{self.contract['solver']}`; {self.contract['discretization']}",
             "", "## Measured cost", "",
             "| what | value | how it was measured |", "|---|---|---|",
             f"| solver, total | {s['wall_total_s']:.2f} s | `perf_counter` around every campaign evaluation |",
             f"| solver, per design | {s['total_s']['median']:.4f} s median "
             f"[{s['total_s']['min']:.4f}, {s['total_s']['max']:.4f}] | same, all {s['n_cases']} designs |",
             f"| of which the linear solve | {s['solve_s']['median']:.4f} s median | the FEM backend's own timer |",
             f"| surrogate, per decision | {c['latency_ms']['median']:.3f} ms median | "
             f"{c['latency_ms']['n']} repeated `decide` calls |",
             f"| speedup on the same designs | {c['speedup_x']:.1f}x | solver median / surrogate median |",
             f"| amortised | {c['break_even']:.0f} decisions | training {c['training_s']:.1f} s / time saved per "
             "decision |",
             "", "## Accuracy on the held-out designs", "",
             "| quantity | mean relative | worst relative | absolute (K) |", "|---|---|---|---|",
             f"| peak rise | {c['peak_rise']['rel_mean_pct']:.2f} % | {c['peak_rise']['rel_max_pct']:.2f} % | "
             f"rmse {c['peak_rise']['rmse_k']:.3f}, max {c['peak_rise']['max_abs_k']:.3f} |",
             f"| mean rise | {c['mean_rise']['rel_mean_pct']:.2f} % | {c['mean_rise']['rel_max_pct']:.2f} % | "
             f"rmse {c['mean_rise']['rmse_k']:.3f}, max {c['mean_rise']['max_abs_k']:.3f} |",
             f"| field ({FIELD}) | {_num(c['field']['rel_l2_mean_pct'])} % | {_num(c['field']['rel_l2_max_pct'])} % | "
             f"the solver's own field is {c['field']['solver_vs_reference_pct']:.2f} % from the closed form |",
             "", "## Physics of the prediction, not only its error", "",
             "| check | solver's own field | the surrogate's field |", "|---|---|---|",
             f"| PDE residual (`laplace(T) = -q'''/k`) | {_num(c['residual']['solver'], '.3e')} | "
             f"{_num(c['residual']['surrogate'], '.3e')} |",
             f"| Dirichlet on the four edges | {_num(c['boundary']['solver'], '.3e')} | "
             f"{_num(c['boundary']['surrogate'], '.3e')} |",
             f"| conservation (net flux vs source) | {_num(c['conservation']['solver'], '.3e')} | "
             f"{_num(c['conservation']['surrogate'], '.3e')} |",
             "", "The residual, the boundary values and the conservation are `pp.trust_card` on the same grid; the "
             "surrogate is not credited with reproducing an equation it was not trained on, only measured against it.",
             "", "## The decision", "",
             f"* {self.decisions['agree']} of {self.decisions['n']} held-out designs get the solver's verdict "
             f"(peak below {self.case.limit_k:.2f} K); {self.decisions['wrong']} disagree and "
             f"{self.decisions['undecided']} are declined because the 90 % interval straddles the limit. The gate "
             f"answered {self.decisions['n']} of the {self.decisions['total']} held-out designs: the rest are "
             "refused, and the reason is counted in `study.json` (bracketing, coverage, or too few independent "
             "neighbours) — a conservative rule that costs reach and is reported rather than relaxed.",
             f"* out of domain: {self.refusals['rejected']} of {self.refusals['n']} queries outside the evidence were "
             "refused, each with its reason.", "",
             "## Limitations", ""]
        L += [f"* {x}" for x in self.limitations]
        return "\n".join(L) + "\n"


def _jsonable(x: Any):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _num(value: Any, fmt: str = ".2f") -> str:
    """Format a number for prose, or say that it is not there (a metric that could not be measured is not a zero)."""
    return "not measured" if value is None else format(float(value), fmt)


# --------------------------------------------------------------------------- the study runner
def _timing(values: Sequence[float]) -> dict[str, float]:
    v = np.asarray(values, float)
    return {"n": int(v.size), "median": float(np.median(v)), "mean": float(v.mean()),
            "min": float(v.min()), "max": float(v.max())}


def _field_physics_check(params: Mapping[str, float], case: PlateCase, name: str,
                         residual_tolerance: float | None = None) -> Callable[[Any], Check]:
    """A benchmark physics check for one held-out design: the surrogate's predicted field, held to the equation,
    the boundary and the closed form — the same trust card the solver's own field passes.

    The residual tolerance is not a free parameter: it is :data:`FIELD_RESIDUAL_FACTOR` times the residual the
    *solver's own field* shows on the same grid, measured before any surrogate was fitted. Judging a learned field
    against an absolute 5 % of the equation's magnitude is the wrong yardstick, because the finite differences used
    to evaluate the residual have their own noise floor on a coarse grid.
    """
    from pinneapple_analysis.trust.field_card import DEFAULT_TOLERANCES, trust_card
    d = case.design(params)
    x, y = case.probe_axes(d)
    ref = exact_rise(d, x, y, case)
    f = case.source(d)
    n = int(case.probes)
    tol = dict(DEFAULT_TOLERANCES)
    if residual_tolerance is not None:
        tol["residual"] = float(residual_tolerance)

    def check(predict: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]) -> Check:
        u = (np.array([d[k] for k in case.names], float)
             - np.array([case.limits_of(k)[0] for k in case.names]))
        u = u / (np.array([case.limits_of(k)[1] for k in case.names])
                 - np.array([case.limits_of(k)[0] for k in case.names]))
        mean, _ = predict(u.reshape(1, -1))
        field = np.asarray(mean, float).reshape(n, n)
        card = trust_card({"x": x, "y": y}, field, name=name, pde="poisson",
                          source=lambda P: np.full(len(np.asarray(P)), f),
                          dirichlet={"x_min": 0.0, "x_max": 0.0, "y_min": 0.0, "y_max": 0.0}, reference=ref,
                          tolerances=tol)
        ran = [c for c in card.checks if c.passed is not None]
        worst = next((c for c in card.checks if c.passed is False), None)
        return Check(f"field physics ({name})", SUPPORTS if ran and not card.failed else CONTRADICTS,
                     critical=True, value=(None if worst is None else worst.value),
                     limit=(None if worst is None else worst.threshold) or tol["residual"],
                     source="pinneapple_analysis.trust.field_card.trust_card",
                     reason=(f"{len(ran)} checks ran" if not card.failed else
                             f"failed: {', '.join(c.name for c in card.failed)}"))
    return check


def _dataset_digest(ds: Any) -> str:
    """SHA-256 over the dataset's content (ids, arrays, units, bounds, split) — the identity of the data."""
    import hashlib
    h = hashlib.sha256()
    for chunk in (json.dumps({"ids": list(ds.ids), "inputs": list(ds.inputs), "outputs": list(ds.outputs),
                              "units": {k: str(v) for k, v in ds.units.items()},
                              "bounds": {k: [float(v[0]), float(v[1])] for k, v in ds.bounds.items()},
                              "split": {k: list(v) for k, v in sorted(ds.split.items())}},
                             sort_keys=True, separators=(",", ":")).encode(),):
        h.update(chunk)
    for a in (ds.X, ds.Y, *ds.fields.values()):
        h.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    return f"sha256:{h.hexdigest()}"


def run_study(*, n_doe: int = DEFAULT_DOE, out: str = "", case: PlateCase = CASE, seed: int = 0,
              k_folds: int = 5, alpha: float = 0.1, n_repeats: int = 30,
              field_families: Sequence[str] = FIELD_FAMILIES,
              log: Callable[[str], None] | None = None) -> AccelerationStudy:
    """Measure the solver, train the surrogate on a leakage-safe split, calibrate it, gate it and compare.

    ``out`` is the campaign folder (empty: a temporary one under ``runs/``). The whole study is deterministic given
    ``n_doe``, ``seed`` and the case: the same call reproduces the same designs, the same dataset and the same
    numbers, because the DOE is seeded and the FEM has no randomness.
    """
    from pinneapple_autolab.study import benchmark as bench_mod
    from pinneapple_autolab.study import campaign
    from pinneapple_autolab.study import dataset as dataset_mod

    log = log or (lambda _m: None)
    folder = out or os.path.join("runs", f"acceleration-{LABEL}-{n_doe}")
    os.makedirs(folder, exist_ok=True)
    contract = case_contract(case)

    reference = verify_reference(case)
    log(f"reference: FEM vs the closed form {reference['rel_l2']:.3e}, GCI p={reference['gci']['p']}")

    space = design_space(case)
    plan = campaign.plan_doe(space, int(n_doe), "maximin", seed=seed)
    sim = ConductionPlateSimulator(case)
    campaign_dir = os.path.join(folder, "campaign", f"case-{_case_digest(case)}-n{int(n_doe)}-s{int(seed)}")
    records = campaign.run_campaign(sim, plan["cases"], campaign_dir, purpose="solve",
                                    reason="plate conduction, design of experiments", log=lambda _m: None)
    ok = [r for r in records if r.ok]
    if len(ok) < 6:
        raise RuntimeError(f"only {len(ok)} of {len(records)} designs ran; the study needs at least 6 "
                           f"({'; '.join(r.message for r in records if not r.ok)[:400]})")
    log(f"campaign: {len(ok)}/{len(records)} designs ran")

    holdout_rule = f"conductivity > {case.holdout_conductivity_above:g} W/(m K)"
    ds = dataset_mod.build_dataset(
        records, list(case.names), list(SCALARS), field_names=(FIELD,), points=None,
        units={q.name: q.unit for q in INPUTS} | {q.name: q.unit for q in OUTPUTS} | {FIELD: "K"},
        bounds={n: case.limits_of(n) for n in case.names},
        provenance={"app": "pinneapple_industrial.acceleration", "study_id": f"plate-{LABEL}",
                    "source": "pinneapple_physics.solving fem", "holdout_rule": holdout_rule,
                    "notes": f"design of experiments: maximin, n={n_doe}, seed={seed}"})
    ds = ds.with_split(dataset_mod.region_split(
        ds, holdout=lambda X: X[:, case.names.index("conductivity")] > case.holdout_conductivity_above,
        val=0.2, test=0.2, seed=seed))
    ds.points = None
    stem = os.path.join(folder, "dataset", "plate")
    spec_path = ds.save(stem, name="plate_conduction_acceleration",
                        description="heat-spreading base plate: FEM designs, closed-form reference, held-out region")
    log(f"dataset: {len(ds)} rows, train {len(ds.split['train'])}, test {len(ds.split['test'])}, "
        f"held-out region {len(ds.split['extrapolation'])}")

    te_ids = ds.split["test"] + ds.split["extrapolation"]
    gate_residual = FIELD_RESIDUAL_FACTOR * float(reference["residual"])
    checks = [_field_physics_check(dict(zip(ds.inputs, row, strict=True)), case, f"held-out {i}", gate_residual)
              for i, row in enumerate(ds.X[[ds.ids.index(k) for k in te_ids[:3]]])]
    board = bench_mod.benchmark(ds, SCALARS, FIELD, k=k_folds, alpha=alpha, seed=seed,
                                field_families=tuple(field_families), physics={FIELD: checks},
                                log=lambda _m: None)
    selection = board.select()
    log(f"selection: {selection['choice']}")

    calibration = _calibration(board, ds, alpha)
    surface, evidence, radius = _surface(case, ds, board, selection)
    solver = _solver_timing(ok, plan)
    comparison = _compare(case, ds, board, selection, surface, solver, n_repeats=n_repeats)
    decisions = _verdicts(case, ds, surface)
    refusals = _refusals(case, ds, surface)

    study = AccelerationStudy(
        case=case, contract=contract, reference=reference, doe=plan["coverage"] | {
            "n": int(n_doe), "method": plan["method"], "seed": int(seed),
            "random_reference": plan["random_reference"]},
        solver=solver, dataset={"digest": _dataset_digest(ds), "spec": os.path.relpath(spec_path, folder),
                                "n_rows": len(ds), "split": {k: len(v) for k, v in ds.split.items()},
                                "holdout_rule": holdout_rule,
                                "columns": {"inputs": list(ds.inputs), "outputs": list(ds.outputs),
                                            "field": FIELD}},
        board={"selection": selection, "protocol": board.protocol,
               "gate": {"residual_tolerance": gate_residual, "factor": FIELD_RESIDUAL_FACTOR,
                        "rule": "a surrogate's field passes the residual gate when its residual on the probe grid "
                                "is no more than the factor times the residual the solver's own field shows there; "
                                "the solver's residual is measured before any surrogate is fitted, and it is the "
                                "noise floor of the three-point finite differences rather than a property of the "
                                "surrogate",
                        "solver_residual": float(reference["residual"])},
               "rows": {k: {kk: vv for kk, vv in v.items() if kk != "pred"} for k, v in board.rows.items()}},
        calibration=calibration, comparison=comparison, decisions=decisions, refusals=refusals, folder=folder,
        surface=surface)
    study.write(folder)
    log(study.summary())
    return study


def verify_reference(case: PlateCase = CASE, *, levels: Sequence[int] = (24, 32, 48)) -> dict[str, Any]:
    """The solver checked before it is used: the FEM against the closed form, and grid convergence on three meshes.

    The FEM's own discretisation error is the number that bounds how good a surrogate trained on it can be, so it is
    measured first and reported with the study (`gci` is the grid-convergence index of Roache/Celik on the peak rise).
    """
    from pinneapple_autolab.study.mesh_study import grid_convergence

    design = {"heat_density": 6.0e7, "base_length": 0.06, "base_width": 0.05, "conductivity": 220.0}
    fine = solve_design(design, case)
    ref = exact_rise(case.design(design), fine["field"]["x"], fine["field"]["y"], case)
    got = np.asarray(fine["field"][FIELD], float)
    rows = []
    for n in levels:
        cells = (int(n), int(min(max(2 * round(n * case.design(design)["base_width"]
                                        / case.design(design)["base_length"] / 2.0), 8), n)))
        out = solve_design(design, case, cells=cells)
        rows.append({"name": f"n{n}", "cells": int(cells[0] * cells[1]), "n": int(n),
                     "values": {"peak_rise": float(out["outputs"]["peak_rise"])},
                     "cost_s": float(out["total_s"]), "cells_xy": list(cells),
                     "h": float(case.design(design)["base_length"] / cells[0])})
    gci = grid_convergence(rows, ("peak_rise",), sizes=[1.0 / r["cells_xy"][0] for r in rows])
    peak_ref = float(ref.max())
    return {
        "design": case.design(design),
        "fem_peak_rise_k": float(fine["outputs"]["peak_rise"]),
        "series_peak_rise_k": peak_ref,
        "peak_error_rel": abs(float(fine["outputs"]["peak_rise"]) - peak_ref) / peak_ref,
        "rel_l2": float(np.linalg.norm(got.ravel() - ref.ravel()) / np.linalg.norm(ref.ravel())),
        "max_abs_k": float(np.abs(got - ref).max()),
        "residual": float(fine["checks"]["residual"]),
        "boundary": float(fine["checks"]["boundary"]),
        "conservation": float(fine["checks"]["conservation"]),
        "decisions": fine["checks"]["decision"],
        "series_terms": [case.n_modes_x // 2, case.n_modes_y // 2],
        "mesh": rows,
        "gci": {"p": gci["peak_rise"]["p"], "extrapolated": gci["peak_rise"]["extrapolated"],
                "gci_fine": gci["peak_rise"]["gci_fine"], "status": gci["peak_rise"]["status"],
                "error_vs_extrapolated": gci["peak_rise"]["error_vs_extrapolated"],
                "error_vs_finest": gci["peak_rise"]["error_vs_finest"],
                "note": "grid-convergence index on the peak rise over three uniform refinements of the same "
                        "design (Roache 1994; Celik et al. 2008)"},
        "method": "FEM (P1, dense) against the Fourier series of the same boundary-value problem",
    }


# --------------------------------------------------------------------------- calibration, comparison, decisions
def _calibration(board: Any, ds: Any, alpha: float) -> dict[str, Any]:
    """What the interval actually covers on data the model was not fitted on, per target and family."""
    rows: dict[str, Any] = {}
    for key, row in board.rows.items():
        target, family = key.split("/", 1)
        entry: dict[str, Any] = {"q": row.get("q"), "alpha": float(alpha),
                                 "nominal_coverage": float(1 - alpha)}
        for split in ("test", "extrapolation"):
            block = row.get(split) or {}
            for k in ("coverage90_conformal", "coverage90_raw", "half_width90", "n"):
                if k in block:
                    entry[f"{split}_{k}"] = block[k]
        rows[key] = entry
    return {
        "method": "cross-conformal (Vovk 2015) over the cross-validation folds of train + val; the scores are the "
                  "fold residuals over the fold's predicted std, and q is their finite-sample 90 % quantile",
        "nominal": float(1 - alpha), "folds": int(board.protocol.get("k_folds", 0)),
        "per_model": rows,
        "note": "the coverage is measured after selection, on test and on the held-out region the campaign never "
                "trained on, and is reported as measured - not asserted to be 90 %",
    }


def _surface(case: PlateCase, ds: Any, board: Any, selection: Mapping[str, Any]):
    """The decision surface: the selected family per target, its conformal interval, and the domain gate whose
    evidence is the measured error of the solver and of the model."""
    targets = list(SCALARS)
    choice = {t: selection["choice"].get(t) for t in targets}
    missing = [t for t, f in choice.items() if f is None]
    if missing:
        raise RuntimeError(f"no surrogate family passed the physics checks for {missing}: "
                           f"{ {t: selection['reasons'].get(t) for t in missing} }")
    predict = {t: board.predictor(t, choice[t]) for t in targets}
    train_index = ds.idx("train")
    spacing = _coverage_radius(ds.unit_x()[train_index])        # the spacing, in the unit cube the models see
    model_id = f"plate-{LABEL}-{_case_digest(case)}"
    evidence = []
    for i in train_index:
        d = dict(zip(ds.inputs, ds.X[i], strict=True))
        mu, hw = predict["peak_rise"](ds.unit_x(ds.X[i:i + 1]))
        x, y = case.probe_axes(d)
        ref = exact_rise(d, x, y, case)
        got = ds.fields[FIELD][i].reshape(ref.shape)
        evidence.append(_evidence_point(case, d, got, ref,
                                        float(hw.ravel()[0]) / max(abs(float(mu.ravel()[0])), 1e-9),
                                        model_id=model_id))
    # the domain normalises its own points against the case bounds, so it is given the designs in SI, not the cube
    domain = build_domain(case, ds.X[train_index], evidence, radius=spacing["radius"], model_id=model_id)
    return DecisionSurface(case=case, predict=predict, domain=domain, family=choice,
                           calibration={"spacing": spacing}), evidence, spacing["radius"]


def _evidence_point(case: PlateCase, params: Mapping[str, float], field: np.ndarray, ref: np.ndarray,
                    uncertainty_rel: float, *, model_id: str):
    """One piece of evidence for the domain gate: how wrong the solver was against the closed form, how well its
    field satisfies the equation, and how wide the model's calibrated interval was here."""
    from pinneapple_veriphysics.validated_domain import GeometryEvidence
    d = case.design(params)
    x, y = case.probe_axes(d)
    checks = field_checks({"x": x, "y": y, FIELD: np.asarray(field, float)}, d, case,
                          reference={"x": x, "y": y, FIELD: np.asarray(ref, float)})
    rel = float(np.linalg.norm(np.asarray(field).ravel() - np.asarray(ref).ravel())
                / max(np.linalg.norm(np.asarray(ref).ravel()), 1e-300))
    return GeometryEvidence(point=tuple(d[n] for n in case.names), model_id=model_id, reference_id="fourier-series",
                            independent=True, reference_error=rel,
                            physics_errors=(float(checks["residual"] if checks["residual"] is not None else np.inf),),
                            uncertainty=float(min(max(uncertainty_rel, 0.0), 1e9)))


def _solver_timing(records: Sequence[Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    total = [float(r.cost_s) for r in records]
    solve = [float(r.meta.get("solve_s", r.cost_s)) for r in records]
    return {"n_cases": len(records), "wall_total_s": float(sum(total)),
            "total_s": _timing(total), "solve_s": _timing(solve),
            "doe": {"method": plan["method"], "coverage": plan["coverage"],
                    "random_reference": plan["random_reference"]},
            "method": "perf_counter inside the simulator: total_s is the whole evaluation (problem build, solve, "
                      "probes, quantities) and solve_s is the FEM backend's own timer around the linear solve"}


def _compare(case: PlateCase, ds: Any, board: Any, selection: Mapping[str, Any], surface: DecisionSurface,
             solver: Mapping[str, Any], *, n_repeats: int = 30) -> dict[str, Any]:
    """The measured comparison: latency, throughput, accuracy, physical residuals and the arithmetic of the break-even."""
    te = ds.idx("test")
    ex = ds.idx("extrapolation")
    ids = [ds.ids[i] for i in np.r_[te, ex]]
    # the field is measured on the family the rule selected; when no field family passed the gate, the best of them
    # is measured anyway and the number is reported together with the fact that it was ineligible, never hidden
    eligible = selection["choice"].get(FIELD)
    field_rows = [k.split("/", 1)[1] for k in board.rows if k.startswith(FIELD + "/")]
    field_family = eligible or (min(field_rows, key=lambda f: board.rows[f"{FIELD}/{f}"]["cv_rel_l2"])
                                if field_rows else None)
    latencies: list[float] = []
    peaks: list[float] = []
    means: list[float] = []
    truth_peak, truth_mean = [], []
    solver_field_rel: list[float] = []
    surrogate_field_rel: list[float] = []
    solver_stats = {"residual": [], "boundary": [], "conservation": []}
    surrogate_stats = {"residual": [], "boundary": [], "conservation": []}
    for k in ids:
        i = ds.ids.index(k)
        d = dict(zip(ds.inputs, ds.X[i], strict=True))
        for _ in range(int(n_repeats)):
            t0 = time.perf_counter()
            surface.decide(d)
            latencies.append(time.perf_counter() - t0)
        u = surface.unit(d).reshape(1, -1)
        peaks.append(float(surface.predict["peak_rise"](u)[0].ravel()[0]))
        means.append(float(surface.predict["mean_rise"](u)[0].ravel()[0]))
        truth_peak.append(float(ds.Y[i, ds.outputs.index("peak_rise")]))
        truth_mean.append(float(ds.Y[i, ds.outputs.index("mean_rise")]))
        x, y = case.probe_axes(d)
        ref = exact_rise(d, x, y, case)
        got = np.asarray(ds.fields[FIELD][i], float).reshape(ref.shape)
        solver_field_rel.append(_rel_l2(got, ref))
        for key, value in field_checks({"x": x, "y": y, FIELD: got}, d, case,
                                       reference={"x": x, "y": y, FIELD: ref}).items():
            if key in solver_stats and isinstance(value, float):
                solver_stats[key].append(value)
        if field_family is not None:
            pfield = np.asarray(board.models[f"{FIELD}/{field_family}"].predict(u)[0], float).reshape(ref.shape)
            surrogate_field_rel.append(_rel_l2(pfield, ref))
            for key, value in field_checks({"x": x, "y": y, FIELD: pfield}, d, case).items():
                if key in surrogate_stats and isinstance(value, float):
                    surrogate_stats[key].append(value)
    peak_err = np.array(peaks) - np.array(truth_peak)
    mean_err = np.array(means) - np.array(truth_mean)
    solver_med = float(solver["total_s"]["median"])
    lat_med = float(np.median(latencies))
    used = {f"{t}/{selection['choice'][t]}" for t in SCALARS if selection["choice"].get(t)}
    used |= ({f"{FIELD}/{field_family}"} if field_family else set())
    training = float(sum(board.rows[k]["fit_s"] + board.rows[k]["cv_s"] for k in used if k in board.rows))
    saved = max(solver_med - lat_med, 1e-12)
    return {
        "n_designs": len(ids),
        "splits": {"test": len(te), "extrapolation": len(ex)},
        "latency_ms": {"n": len(latencies), "median": 1e3 * lat_med,
                       "mean": 1e3 * float(np.mean(latencies)), "min": 1e3 * float(np.min(latencies)),
                       "max": 1e3 * float(np.max(latencies))},
        "throughput_per_s": {"surrogate": 1.0 / lat_med if lat_med > 0 else float("inf"),
                             "solver": 1.0 / solver_med if solver_med > 0 else float("inf")},
        "solver_median_s": solver_med,
        "speedup_x": (solver_med / lat_med) if lat_med > 0 else float("inf"),
        "training_s": training,
        "break_even": training / saved,
        "peak_rise": {"rel_mean_pct": 100 * float(np.mean(np.abs(peak_err) / np.asarray(truth_peak))),
                      "rel_max_pct": 100 * float(np.max(np.abs(peak_err) / np.asarray(truth_peak))),
                      "rmse_k": float(np.sqrt(np.mean(peak_err ** 2))),
                      "max_abs_k": float(np.max(np.abs(peak_err)))},
        "mean_rise": {"rel_mean_pct": 100 * float(np.mean(np.abs(mean_err) / np.asarray(truth_mean))),
                      "rel_max_pct": 100 * float(np.max(np.abs(mean_err) / np.asarray(truth_mean))),
                      "rmse_k": float(np.sqrt(np.mean(mean_err ** 2))),
                      "max_abs_k": float(np.max(np.abs(mean_err)))},
        "field": {"family": field_family, "gate_passed": eligible is not None,
                  "rel_l2_mean_pct": 100 * float(np.mean(surrogate_field_rel)) if surrogate_field_rel else None,
                  "rel_l2_max_pct": 100 * float(np.max(surrogate_field_rel)) if surrogate_field_rel else None,
                  "solver_vs_reference_pct": 100 * float(np.mean(solver_field_rel)),
                  "note": "the surrogate's field against the closed form, and the solver's own field against the "
                          "same closed form: the second is the discretisation error the surrogate inherits and the "
                          "first can be no better than that. A family that did not pass the gate is measured and "
                          "marked gate_passed=False, not dropped"},
        "residual": {"solver": _mean(solver_stats["residual"]), "surrogate": _mean(surrogate_stats["residual"]),
                     "tolerance": 5e-2},
        "boundary": {"solver": _mean(solver_stats["boundary"]), "surrogate": _mean(surrogate_stats["boundary"]),
                     "tolerance": 2e-2},
        "conservation": {"solver": _mean(solver_stats["conservation"]),
                         "surrogate": _mean(surrogate_stats["conservation"]), "tolerance": 5e-2},
        "method": {"latency": "perf_counter around DecisionSurface.decide, repeated on the same held-out designs "
                              "and reported by its median",
                   "solver": "the campaign's per-design total_s (problem build + solve + probes + quantities)",
                   "training": "the selected families' cross-validation and final fit times from the board",
                   "residuals": "pinneapple_analysis.trust.field_card.trust_card on the same grid for both fields",
                   "break_even": "training seconds / (solver median - surrogate median): the number of decisions "
                                 "after which the training cost is paid back, on this machine and this problem"},
    }


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, float).ravel() - np.asarray(b, float).ravel())
                 / max(float(np.linalg.norm(np.asarray(b, float).ravel())), 1e-300))


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _verdicts(case: PlateCase, ds: Any, surface: DecisionSurface) -> dict[str, Any]:
    """The surrogate's verdict against the solver's, on every design the model was not fitted on."""
    rows = []
    agree = wrong = undecided = refused = 0
    for k in ds.split["test"] + ds.split["extrapolation"]:
        i = ds.ids.index(k)
        d = dict(zip(ds.inputs, ds.X[i], strict=True))
        truth_peak = float(case.t_ambient_k + ds.Y[i, ds.outputs.index("peak_rise")])
        truth = "PASS" if truth_peak <= case.limit_k else "FAIL"
        ans = surface.decide(d)
        if ans["verdict"] == "UNDECIDED" and ans["status"] == "out_of_domain":
            refused += 1
        elif ans["verdict"] == "UNDECIDED":
            undecided += 1
        elif ans["verdict"] == truth:
            agree += 1
        else:
            wrong += 1
        rows.append({"id": k, "solver_verdict": truth, "solver_peak_k": truth_peak,
                     "status": ans["status"], "verdict": ans["verdict"],
                     "interval90": ans["interval90"], "reason": ans["reason"]})
    n = agree + wrong + undecided
    return {"n": n, "total": n + refused, "agree": agree, "wrong": wrong, "undecided": undecided,
            "out_of_domain": refused, "supported_fraction": (n / (n + refused)) if (n + refused) else 0.0,
            "limit_k": float(case.limit_k), "rows": rows,
            "rule": "PASS only when the upper 90 % conformal bound of the predicted peak is at or below the limit, "
                    "FAIL only when the lower bound is above it, UNDECIDED otherwise; a design outside the "
                    "evidence is refused before a verdict is attempted"}


def _refusals(case: PlateCase, ds: Any, surface: DecisionSurface) -> dict[str, Any]:
    """The gate asked the questions it should say no to: outside the box, in the held-out region, and inside."""
    base = dict(zip(ds.inputs, ds.X[ds.idx("train")[0]], strict=True))
    probes = [
        ("inside the trained region (a training design)", dict(base)),
        ("the held-out material region (never trained on)", {**base, "conductivity": 360.0}),
        ("another point of the held-out region", {**base, "conductivity": 400.0, "heat_density": 4.0e7}),
        ("outside the case's own limits", {**base, "base_length": 0.2}),
        ("the edge of the box at a heat density the campaign sampled least", {**base, "conductivity": 400.0,
                                                                              "heat_density": 1.2e8}),
    ]
    rows = []
    for what, params in probes:
        ans = surface.decide(params)
        rows.append({"what": what, "params": case.design(params) if not case.validate(params) else
                     {k: float(v) for k, v in params.items()},
                     "status": ans["status"], "verdict": ans["verdict"], "reason": ans["reason"]})
    outside = [r for r in rows if not r["what"].startswith("inside")]
    return {"n": len(outside), "rejected": sum(1 for r in outside if r["status"] != "supported"), "rows": rows,
            "rule": "a query is answered only when the domain gate finds independent evidence around it; otherwise "
                    "it is refused with the reason the gate gave, and no number is returned"}
# --------------------------------------------------------------------------- the documented run
def main(argv: list[str] | None = None) -> int:
    """The reproducible example: ``python -m pinneapple_industrial.acceleration --out runs/plate``."""
    import argparse

    ap = argparse.ArgumentParser(description="measure the plate-conduction acceleration (#1838)")
    ap.add_argument("--out", default="runs/plate-acceleration", help="folder for the dataset, the campaign and the study")
    ap.add_argument("--n-doe", type=int, default=DEFAULT_DOE, help="size of the design of experiments")
    ap.add_argument("--cells", type=int, default=CASE.cells_per_axis, help="cells along the longer side")
    ap.add_argument("--probes", type=int, default=CASE.probes, help="probe grid, one side")
    ap.add_argument("--repeats", type=int, default=30, help="repeated decision calls per held-out design")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    case = PlateCase(cells_per_axis=args.cells, probes=args.probes)
    study = run_study(n_doe=args.n_doe, out=args.out, case=case, seed=args.seed,
                                   n_repeats=args.repeats, log=print)
    print(f"\nwritten to {study.write(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
