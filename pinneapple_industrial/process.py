"""Constrained process optimisation on a library rating model — concept / MVP (#1836).

The plant is the ``shell_tube_cooler`` preset of :mod:`pinneapple_presets`: a TEMA E shell-and-tube closed-loop water
cooler rated by epsilon-NTU, with Kern (shell) and Gnielinski (tube) coefficients, TEMA fouling allowances and the
source of every input (Incropera, TEMA, Kern, Sinnott). This module adds the layer a process engineer needs on top of
that rating model and nothing else: an operating envelope, hard process / physics / safety constraints, a baseline
operating point, a constrained optimiser that rejects operating points it cannot make feasible, the Pareto record of
what extra cooling water buys, an uncertainty statement, and the re-run of the winner through the preset itself so
that the number a user reads is the number the trusted model produced.

    import pinneapple_industrial as ind
    r = ind.optimize_process()
    print(r.summary())

The controlled variable is the cooling-water flow to the exchanger; the supply temperature is the scenario. The
objective is the **hydraulic pumping power of the tube side**, ``P = m_dot * dp / rho`` (W) — the pressure drop is
the preset's own (Sinnott eq. 12.18, Gnielinski friction factor) and the density is the one the preset uses for the
tube velocity — not money, which this MVP does not price.

**Status: MVP.** Every number comes from the preset's model and the optimum is re-solved and re-checked by it, but
nothing here is validated against plant data: no flow measured on a real exchanger, no pump curve, no calibration,
no priced energy, and the baseline operating point is an assumption rather than a logged condition. No gain is
claimed that is not measured against that baseline in this module, and the result object says so (``label``,
``validated``, ``limitations``).

Physics assumptions and failure modes:
    * steady state, constant properties at the mean temperature, no shell-side pressure drop (the preset's stated
      limitation), one shell pass / two tube passes;
    * the correlations are used only inside their ranges (Gnielinski ``Re >= 3000``, Kern ``2e3 < Re_sh < 1e6``);
      outside them the design is not a legal operating point and the optimiser rejects it rather than extrapolating;
    * the pumping power ignores the pump and motor efficiency and the control valve, so it is a lower bound on the
      electrical energy the loop costs;
    * the model error of the correlations is not propagated: what the module quantifies is the numerical bracket of
      the optimum and the spread over the supply-temperature and fouling scenarios it measures.
"""
from __future__ import annotations

import functools
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from pinneapple_analysis.trust import Check, TrustReport
from pinneapple_design.design_optimizer.methods import run as run_method
from pinneapple_design.design_optimizer.pareto import compute_pareto_front
from pinneapple_design.design_optimizer.study import (
    VALID,
    Constraint,
    DesignProblem,
    DesignSpace,
    FunctionEvaluator,
    Objective,
    Variable,
)
from pinneapple_presets import load as load_preset

__all__ = [
    "LABEL", "RHO_WATER", "Envelope", "Quantity", "ProcessSpec", "ProcessResult",
    "constraints", "constraints_of", "operating_point", "scan", "pareto_record", "optimize_process", "with_supply",
    "with_target",
]

#: what an artefact of this module is: a reproducible MVP on a library model, never a validated plant result
LABEL = "MVP"

#: density used for the tube velocity by the preset, so the pumping power and the velocity come from one number:
#: water at 305 K, Incropera & DeWitt Table A.6
RHO_WATER = 995.0

#: outputs of one rating of the cooler at one operating point (the names the optimiser sees)
OUTPUTS = ("pump_power", "t_hot_out", "q", "v_tube", "dp_tube", "F", "re_tube", "re_shell")


@functools.lru_cache(maxsize=4)
def _load(name: str):
    """The preset and its defaults (the data sheet), loaded once per process."""
    preset = load_preset(name)
    return preset, preset.defaults()


@dataclass(frozen=True)
class Quantity:
    """A number with its SI unit and where it comes from: a preset input, a correlation or an assumption."""
    name: str
    value: float | tuple[float, float]
    unit: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Envelope:
    """The operating envelope: what the control room may move, and where the rating model is trusted.

    ``flow_kg_s`` is the band of cooling-water flow the tower allocation allows — the operator's envelope, inside the
    preset's own 1-300 kg/s domain, which :meth:`problems` checks. The rest are the limits an operating point has to
    respect for the equipment to survive and for the rating model to apply.
    """
    flow_kg_s: tuple[float, float] = (20.0, 50.0)
    v_tube_window_m_s: tuple[float, float] = (1.0, 2.5)
    dp_tube_max_pa: float = 70.0e3
    F_min: float = 0.75
    t_cold_in_c: float = 29.0

    def quantities(self) -> list[Quantity]:
        """Each field with its unit and its source, for the data sheet of a result."""
        return [
            Quantity("flow", self.flow_kg_s, "kg/s",
                     "assumed tower allocation, inside the preset's own 1-300 kg/s domain"),
            Quantity("v_tube", self.v_tube_window_m_s, "m/s",
                     "the preset's own decision rule: 1-2.5 m/s (fouling below, erosion above)"),
            Quantity("dp_tube_max", self.dp_tube_max_pa, "Pa",
                     "Sinnott, Coulson & Richardson vol. 6 sec. 12.8: 35-70 kPa typical for liquids"),
            Quantity("F_min", self.F_min, "-", "Kern (1950) ch. 7: below F ~ 0.75 use more shells"),
            Quantity("t_cold_in", self.t_cold_in_c, "degC", "cooling-tower water, summer design (preset default)"),
        ]

    def problems(self) -> list[str]:
        """What is wrong with this envelope (empty when it is usable): ordering, signs and the preset's domain."""
        preset, _ = _load("shell_tube_cooler")
        out = []
        lo, hi = self.flow_kg_s
        if not lo < hi:
            out.append(f"flow_kg_s must be (lo, hi) with lo < hi, got {self.flow_kg_s}")
        q = preset.param("m_cold")
        if not (q.inside(lo) and q.inside(hi)):
            out.append(f"flow_kg_s {self.flow_kg_s} leaves the preset's m_cold domain [{q.lo}, {q.hi}] kg/s")
        if not 0 < self.v_tube_window_m_s[0] < self.v_tube_window_m_s[1]:
            out.append(f"v_tube_window_m_s must be (lo, hi) with 0 < lo < hi, got {self.v_tube_window_m_s}")
        if self.dp_tube_max_pa <= 0:
            out.append("dp_tube_max_pa must be positive")
        if not 0 < self.F_min <= 1:
            out.append("F_min must be in (0, 1]")
        q = preset.param("t_cold_in")
        if not q.inside(self.t_cold_in_c):
            out.append(f"t_cold_in_c {self.t_cold_in_c} leaves the preset's domain [{q.lo}, {q.hi}] degC")
        return out


@dataclass(frozen=True)
class ProcessSpec:
    """One process-optimisation study: the plant, the process spec, the baseline and the search budget.

    ``t_hot_target_c`` is the return temperature the closed loop needs (the preset's ``t_hot_target``);
    ``baseline_flow_kg_s`` is the operating point the plant runs today — **an assumption of this MVP**, not a
    measurement: the valve set so the return holds just under the spec, which at the shipped 45 kg/s gives 35.82 degC
    — rated here with the same model and the same conditions, so the comparison is like for like.
    """
    model: str = "shell_tube_cooler"
    label: str = LABEL
    t_hot_target_c: float = 36.0
    baseline_flow_kg_s: float = 45.0
    envelope: Envelope = field(default_factory=Envelope)
    scan_step_kg_s: float = 0.25
    budget: int = 60
    seed: int = 0

    def __post_init__(self) -> None:
        preset, _ = _load(self.model)
        q = preset.param("t_hot_target")
        if not q.inside(self.t_hot_target_c):
            raise ValueError(f"t_hot_target_c {self.t_hot_target_c} leaves the preset's domain [{q.lo}, {q.hi}]")
        bad = self.envelope.problems()
        if bad:
            raise ValueError("; ".join(bad))
        lo, hi = self.envelope.flow_kg_s
        if not lo <= self.baseline_flow_kg_s <= hi:
            raise ValueError(f"baseline_flow_kg_s {self.baseline_flow_kg_s} is outside the envelope {lo}-{hi} kg/s")
        if self.scan_step_kg_s <= 0:
            raise ValueError("scan_step_kg_s must be positive")
        if self.budget < 2:
            raise ValueError("budget must be at least 2 evaluations")


def constraints(spec: ProcessSpec) -> list[Constraint]:
    """The hard constraints of an operating point: process, safety, physics and model validity.

    Each one is an output of the rating model with a bound, so the optimiser rejects an operating point instead of
    averaging it into the objective. The correlation limits (Gnielinski, Kern) are constraints on validity: an
    operating point outside them is not a cheaper answer, it is an answer the correlations do not support.
    """
    return constraints_of(spec.envelope, spec.t_hot_target_c)


def constraints_of(envelope: Envelope, t_hot_target_c: float) -> list[Constraint]:
    """The constraint set of any operating point of the plant, for the envelope and the process spec given.

    Shared with :mod:`pinneapple_industrial.multiobjective`, where a whole exchanger design has to hold the same
    limits as one operating point of the existing one.
    """
    return [
        Constraint("t_hot_out", upper=t_hot_target_c, unit="degC", kind="process",
                   label="return temperature of the closed loop"),
        Constraint("v_tube", lower=envelope.v_tube_window_m_s[0], upper=envelope.v_tube_window_m_s[1], unit="m/s",
                   kind="safety", label="tube velocity (fouling below, erosion above)"),
        Constraint("dp_tube", upper=envelope.dp_tube_max_pa, unit="Pa", kind="physical",
                   label="tube-side pressure drop the pump has to deliver"),
        Constraint("F", lower=envelope.F_min, unit="-", kind="validity",
                   label="LMTD correction factor of the 1-2 exchanger"),
        Constraint("re_tube", lower=3000.0, unit="-", kind="validity",
                   label="tube Reynolds number, the Gnielinski range"),
        Constraint("re_shell", lower=2.0e3, upper=1.0e6, unit="-", kind="validity",
                   label="shell Reynolds number, the Kern range"),
    ]


# --------------------------------------------------------------------------- the rating, one operating point
def _rate(preset, base: dict, spec: ProcessSpec, flow: float, *, t_cold_in_c: float | None = None,
          fouling: float = 1.0) -> tuple[dict, dict]:
    """Solve the preset at one cooling-water flow and return (params, outputs).

    ``t_cold_in_c`` and ``fouling`` are the scenario knobs of the uncertainty statement: the supply temperature and a
    scale on the two TEMA fouling resistances (1.0 = the data sheet, 2.0 = fouled to twice the allowance). Both are
    preset inputs, so a scenario is re-solved by the same model, never extrapolated.
    """
    env = spec.envelope
    params = {**base,
              "m_cold": float(flow),
              "t_cold_in": env.t_cold_in_c if t_cold_in_c is None else float(t_cold_in_c),
              "t_hot_target": float(spec.t_hot_target_c)}
    if fouling != 1.0:
        params["rf_hot"] = base["rf_hot"] * fouling
        params["rf_cold"] = base["rf_cold"] * fouling
    return params, preset.solve(params)


def operating_point(spec: ProcessSpec, flow: float, *, t_cold_in_c: float | None = None,
                    fouling: float = 1.0) -> dict[str, Any]:
    """The measured operating point at one cooling-water flow: every constraint value, and whether each one holds."""
    preset, base = _load(spec.model)
    params, out = _rate(preset, base, spec, flow, t_cold_in_c=t_cold_in_c, fouling=fouling)
    values = {"pump_power": flow * out["dp_tube"] / RHO_WATER, "t_hot_out": out["t_hot_out"], "q": out["q"],
              "v_tube": out["v_tube"], "dp_tube": out["dp_tube"], "F": out["F"], "re_tube": out["re_tube"],
              "re_shell": out["re_shell"]}
    rules = []
    for c in constraints(spec):
        v = float(values[c.name])
        margin = float(c.margin(np.array([v]))[0])
        bound = c.upper if (c.upper is not None and (c.lower is None or c.upper - v <= v - c.lower)) else c.lower
        rules.append({"constraint": c.name, "label": c.label, "kind": c.kind, "unit": c.unit, "value": v,
                      "rule": c.describe(), "bound": bound, "margin": margin,
                      "margin_rel": margin / (abs(bound) or 1.0), "holds": bool(margin >= 0)})
    outside = preset.outside(params)
    return {"flow_kg_s": float(flow), "pump_power_w": values["pump_power"], "q_w": out["q"],
            "t_hot_out_c": out["t_hot_out"], "t_cold_out_c": out["t_cold_out"], "U_w_m2k": out["U"],
            "v_tube_m_s": out["v_tube"], "dp_tube_pa": out["dp_tube"], "F": out["F"], "re_tube": out["re_tube"],
            "re_shell": out["re_shell"], "feasible": bool(all(r["holds"] for r in rules) and not outside),
            "outside_validity": list(outside), "constraints": rules}


# --------------------------------------------------------------------------- the optimiser's view
def _problem(spec: ProcessSpec, *, t_cold_in_c: float | None = None, fouling: float = 1.0) -> DesignProblem:
    """The design problem the library optimiser works on: one controlled variable, the pumping power, the limits."""
    preset, base = _load(spec.model)

    def rate(X: np.ndarray) -> dict[str, np.ndarray]:
        rows = {k: [] for k in OUTPUTS}
        valid = []
        for (flow,) in np.atleast_2d(X):
            params, out = _rate(preset, base, spec, float(flow), t_cold_in_c=t_cold_in_c, fouling=fouling)
            rows["pump_power"].append(float(flow) * out["dp_tube"] / RHO_WATER)
            rows["t_hot_out"].append(out["t_hot_out"])
            rows["q"].append(out["q"])
            rows["v_tube"].append(out["v_tube"])
            rows["dp_tube"].append(out["dp_tube"])
            rows["F"].append(out["F"])
            rows["re_tube"].append(out["re_tube"])
            rows["re_shell"].append(out["re_shell"])
            valid.append(not preset.outside(params))
        out = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
        out[VALID] = np.asarray(valid, dtype=bool)
        return out

    lo, hi = spec.envelope.flow_kg_s
    return DesignProblem(
        name=f"{spec.model}:process",
        space=DesignSpace([Variable("m_cold", lo, hi, "continuous", "kg/s",
                                    "cooling-water flow to the exchanger (the controlled variable)")]),
        objectives=[Objective("pump_power", "min", "W", "tube-side hydraulic pumping power")],
        constraints=constraints(spec),
        evaluator=FunctionEvaluator(rate, OUTPUTS, name=f"{spec.model}:rating", fidelity="model",
                                    description="epsilon-NTU rating of the preset at one cooling-water flow"),
        description=f"minimum pumping power of the {spec.model} that holds every operating constraint",
        notes=[f"scenario: supply water {spec.envelope.t_cold_in_c} degC, fouling x{fouling} the TEMA allowance"])


# --------------------------------------------------------------------------- scan, Pareto record, diagnosis
def scan(spec: ProcessSpec, *, step_kg_s: float | None = None, t_cold_in_c: float | None = None,
         fouling: float = 1.0) -> list[dict[str, Any]]:
    """Every operating point of the envelope on a uniform grid — the independent benchmark and the Pareto record.

    The grid is the yardstick the optimiser has to meet: it uses no gradients and no model of the objective, so a
    constrained optimiser that finds a cheaper feasible point than the grid is doing its job, and one that finds a
    more expensive one has failed on a one-dimensional problem.
    """
    step = step_kg_s or spec.scan_step_kg_s
    lo, hi = spec.envelope.flow_kg_s
    flows = np.arange(lo, hi + 0.5 * step, step)
    return [operating_point(spec, float(f), t_cold_in_c=t_cold_in_c, fouling=fouling) for f in flows]


def pareto_record(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The Pareto front of the feasible operating points: pumping power against return temperature.

    Both objectives are minimised (less pumping, colder return). Every point is a rating the preset produced, and the
    front is what the extra cooling water buys: moving along it trades pumping power for a colder return. The reported
    optimum is its first point, and that is only an optimum because the return-temperature spec is a constraint --
    nothing cheaper is allowed to be reported as an answer.
    """
    feas = [r for r in rows if r["feasible"]]
    if not feas:
        return []
    F = np.array([[r["pump_power_w"], r["t_hot_out_c"]] for r in feas])
    front = compute_pareto_front(F)
    keep = [r for r, on in zip(feas, front, strict=True) if on]
    return sorted(keep, key=lambda r: r["pump_power_w"])


def _diagnose(rows: list[dict[str, Any]], spec: ProcessSpec) -> list[str]:
    """Why no operating point in the envelope is usable: the violated constraints of the least-bad rating."""
    def violation(r: dict) -> float:
        return -sum(min(0.0, c["margin_rel"]) for c in r["constraints"])

    worst = min(rows, key=violation)
    reasons = [f"no operating point in {spec.envelope.flow_kg_s[0]:g}-{spec.envelope.flow_kg_s[1]:g} kg/s holds "
               f"every constraint: the closest one is {worst['flow_kg_s']:.2f} kg/s, and it violates"]
    for c in worst["constraints"]:
        if not c["holds"]:
            reasons.append(f"  - {c['rule']}: measured {c['value']:.4g} {c['unit']}, short by "
                           f"{abs(c['margin']):.4g} {c['unit']}")
    if worst["outside_validity"]:
        reasons.append("  - outside the preset's validity domain: " + "; ".join(worst["outside_validity"]))
    edge = operating_point(spec, spec.envelope.flow_kg_s[1])
    reasons.append(f"  the envelope's maximum flow, {edge['flow_kg_s']:g} kg/s, returns "
                   f"{edge['t_hot_out_c']:.2f} degC at {edge['v_tube_m_s']:.2f} m/s and "
                   f"{edge['dp_tube_pa'] / 1e3:.1f} kPa")
    return reasons


# --------------------------------------------------------------------------- the study
@dataclass
class ProcessResult:
    """One process-optimisation study: the numbers, the constraints behind them, and what they do not say.

    ``baseline`` and ``optimum`` are operating points measured by the same model under the same conditions;
    ``verification`` is the preset's own run of the winner (its outputs, its decision, its trust report and the
    provenance of that run: versions, hardware and date), so the optimised result is the one the trusted model
    re-solved. ``status`` is ``"ok"`` or ``"rejected"``; a rejected study carries the measured reason in ``reasons``
    and no gain.
    """
    spec: ProcessSpec
    label: str
    validated: bool
    status: str
    objective: str
    baseline: dict[str, Any]
    optimum: dict[str, Any] | None
    gain: dict[str, Any] | None
    benchmark: dict[str, Any]
    pareto: list[dict[str, Any]]
    uncertainty: dict[str, Any]
    verification: dict[str, Any] | None
    trust: TrustReport
    reasons: list[str]
    notes: list[str]
    n_evaluations: int
    wall_s: float
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        from pinneapple_core.jsonable import to_jsonable
        return to_jsonable({
            "label": self.label, "validated": self.validated, "status": self.status, "objective": self.objective,
            "spec": {**asdict(self.spec), "envelope": asdict(self.spec.envelope)},
            "envelope": [q.to_dict() for q in self.spec.envelope.quantities()],
            "baseline": self.baseline, "optimum": self.optimum, "gain": self.gain, "benchmark": self.benchmark,
            "pareto": self.pareto, "uncertainty": self.uncertainty, "verification": self.verification,
            "trust": {"decision": self.trust.decisao, "score": self.trust.score, "coverage": self.trust.cobertura,
                      "checks": [asdict(c) for c in self.trust.checks]},
            "reasons": self.reasons, "notes": self.notes, "n_evaluations": self.n_evaluations,
            "wall_s": self.wall_s, "limitations": list(self.limitations)})

    def summary(self) -> str:
        lines = [f"process optimisation ({self.label}): {self.status} | trust {self.trust.decisao}"]
        b = self.baseline
        lines.append(f"  baseline  {b['flow_kg_s']:.2f} kg/s -> {b['pump_power_w']:.0f} W, return "
                     f"{b['t_hot_out_c']:.2f} degC, {'feasible' if b['feasible'] else 'INFEASIBLE'}")
        if self.optimum is not None:
            o = self.optimum
            lines.append(f"  optimum   {o['flow_kg_s']:.2f} kg/s -> {o['pump_power_w']:.0f} W, return "
                         f"{o['t_hot_out_c']:.2f} degC, {'feasible' if o['feasible'] else 'INFEASIBLE'}")
        if self.gain:
            lines.append(f"  gain      {self.gain['relative'] * 100:+.1f} % pumping power "
                         f"({self.gain['absolute']:+.0f} W)")
        lines.append(f"  pareto    {len(self.pareto)} feasible operating points")
        if self.benchmark["gap_rel"] is not None:
            lines[-1] += (f"; benchmark gap vs the {self.benchmark['grid_step_kg_s']:g} kg/s grid "
                          f"{self.benchmark['gap_rel'] * 100:+.2f} %")
        if self.verification:
            v = self.verification
            lines.append(f"  verified  preset decision {v['decision']} | trust {v['trust']}")
        lines += [f"  ! {r}" for r in self.reasons]
        lines.append(f"  note: {self.label} on the preset's model only, not validated against plant data")
        return "\n".join(lines)

    __str__ = summary


LIMITATIONS = (
    "not validated against plant data: no measured flow, pump curve or outlet temperature is used anywhere",
    "the baseline operating point (45 kg/s) is an assumption of this MVP, not a logged plant condition; the gain "
    "is the difference between two ratings of the same model, so it is as good as that assumption",
    "the objective is the tube-side hydraulic power m_dot*dp/rho; the pump and motor efficiency, the control valve "
    "and the price of energy are not included, so the gain is in hydraulic energy, not in money",
    "only the cooling-water flow is optimised; the geometry, the hot-side flow and the supply temperature are the "
    "scenario, not decision variables (see pinneapple_industrial.multiobjective for the geometry search)",
    "the error of the correlations themselves (Kern, Gnielinski, epsilon-NTU) is not propagated; the uncertainty "
    "statement quantifies the numerical bracket and the scenario and fouling spread that this module measures",
)


def _trust(spec: ProcessSpec, checks: list[Check]) -> TrustReport:
    return TrustReport(checks, model=f"pinneapple_industrial.process:{spec.label}")


def optimize_process(spec: ProcessSpec | None = None) -> ProcessResult:
    """Optimise the cooling-water flow for pumping energy under the process, safety and validity constraints.

    The flow is the decision variable and the supply temperature is the scenario. The study

    1. measures the baseline operating point with the same model and the same conditions,
    2. scans the whole envelope (:func:`scan`) as an independent benchmark and diagnoses infeasibility,
    3. runs the library's constrained optimiser (``scipy-slsqp`` on the design study of
       :mod:`pinneapple_design.design_optimizer`) with the baseline as its first evaluation, and rejects any answer
       that violates a constraint or leaves the model's validity domain,
    4. records the Pareto front of the feasible operating points (:func:`pareto_record`),
    5. states the uncertainty it measured (grid bracket, supply-temperature scenarios, doubled fouling), and
    6. re-runs the winner through :meth:`pinneapple_presets.Preset.run`, keeping that run's decision and trust report.

    Returns a :class:`ProcessResult`; a study whose envelope holds no feasible operating point returns
    ``status="rejected"`` with the measured reason and no gain.
    """
    t0 = time.perf_counter()
    spec = spec or ProcessSpec()
    preset, base = _load(spec.model)
    problem = _problem(spec)
    rows = scan(spec)
    feasible = [r for r in rows if r["feasible"]]
    baseline = operating_point(spec, spec.baseline_flow_kg_s)

    result = run_method(problem, "scipy-slsqp", budget=spec.budget, seed=spec.seed,
                        initial=np.array([[spec.baseline_flow_kg_s]]))
    ev = result.evaluations
    ok = np.where(ev.feasible & ~ev.relaxed)[0] if ev is not None else np.array([], int)
    notes = list(result.notes)
    optimum = None
    if len(ok):
        best = int(ok[int(np.argmin(ev.Y["pump_power"][ok]))])
        optimum = operating_point(spec, float(ev.X[best, 0]))

    grid_best = min(feasible, key=lambda r: r["pump_power_w"]) if feasible else None
    benchmark = {"grid_step_kg_s": float(spec.scan_step_kg_s), "n_grid": len(rows), "n_feasible": len(feasible),
                 "grid_best_flow_kg_s": grid_best["flow_kg_s"] if grid_best else None,
                 "grid_best_power_w": grid_best["pump_power_w"] if grid_best else None,
                 "optimizer_power_w": optimum["pump_power_w"] if optimum else None,
                 "gap_rel": (None if (optimum is None or grid_best is None)
                             else optimum["pump_power_w"] / grid_best["pump_power_w"] - 1.0),
                 "n_evaluations": int(result.n_evals), "method": result.method, "optimizer_status": result.status}
    pareto = pareto_record(rows)

    if optimum is None or not feasible:
        checks = [Check("a feasible operating point exists in the envelope", "contradicts",
                        critical=True, source="exhaustive scan of the operating envelope"),
                  Check(f"baseline runs at {spec.baseline_flow_kg_s:g} kg/s", "not_run",
                        reason="the study was rejected before the comparison")]
        return ProcessResult(
            spec=spec, label=spec.label, validated=False, status="rejected",
            objective="tube-side hydraulic pumping power [W] (min)",
            baseline=baseline, optimum=None, gain=None, benchmark=benchmark, pareto=pareto,
            uncertainty={"label": spec.label, "statement": "no uncertainty is stated for a rejected study"},
            verification=None, trust=_trust(spec, checks), reasons=_diagnose(rows, spec), notes=notes,
            n_evaluations=int(result.n_evals), wall_s=time.perf_counter() - t0, limitations=LIMITATIONS)

    verification = _verify(spec, optimum["flow_kg_s"])
    gain = {"objective": "pump_power", "unit": "W", "baseline": baseline["pump_power_w"],
            "optimized": optimum["pump_power_w"],
            "absolute": optimum["pump_power_w"] - baseline["pump_power_w"],
            "relative": optimum["pump_power_w"] / baseline["pump_power_w"] - 1.0,
            "baseline_feasible": baseline["feasible"]}
    uncertainty = _uncertainty(spec, baseline, optimum, benchmark, gain["relative"])

    checks = [
        Check("every constraint holds at the optimum", "supports" if optimum["feasible"] else "contradicts",
              critical=True, source="the optimum re-rated by the preset",
              reason="; ".join(f"{c['label']} = {c['value']:.4g} {c['unit']}" for c in optimum["constraints"])),
        Check("the baseline satisfies the same constraints", "supports" if baseline["feasible"] else "contradicts",
              source=f"preset rating at {baseline['flow_kg_s']:g} kg/s",
              reason="the comparison is like for like only if the baseline could run at all"),
        Check("the optimised point costs less pumping than the baseline",
              "supports" if gain["relative"] < 0 else "contradicts", value=gain["relative"], limit=0.0,
              source="same model, same supply temperature and geometry"),
        Check("an independent exhaustive scan does not beat the optimiser",
              "supports" if (benchmark["gap_rel"] is not None and benchmark["gap_rel"] <= 1e-9) else "contradicts",
              value=benchmark["gap_rel"], limit=0.0,
              source=f"{benchmark['n_grid']} grid points at {benchmark['grid_step_kg_s']:g} kg/s"),
        Check("the preset re-solves the winner and keeps its decision",
              "supports" if verification["decision"] == "OK" else "contradicts",
              critical=True, source="pinneapple_presets.Preset.run on the optimised flow",
              reason="; ".join(verification["reasons"])),
        Check("the preset's trust report approves the winner",
              "supports" if verification["trust"] == "APPROVED" else "contradicts",
              source="the checks of the preset's own run"),
    ]
    return ProcessResult(
        spec=spec, label=spec.label, validated=False, status="ok",
        objective="tube-side hydraulic pumping power [W] (min)",
        baseline=baseline, optimum=optimum, gain=gain, benchmark=benchmark, pareto=pareto,
        uncertainty=uncertainty, verification=verification, trust=_trust(spec, checks),
        reasons=[], notes=notes, n_evaluations=int(result.n_evals), wall_s=time.perf_counter() - t0,
        limitations=LIMITATIONS)


def _verify(spec: ProcessSpec, flow: float) -> dict[str, Any]:
    """Re-run the winner through the preset itself: its outputs, its decision, its trust report and its provenance."""
    preset, _ = _load(spec.model)
    res = preset.run(m_cold=float(flow), t_cold_in=spec.envelope.t_cold_in_c, t_hot_target=spec.t_hot_target_c)
    return {"flow_kg_s": float(flow), "decision": res.decision["verdict"], "reasons": list(res.decision["reasons"]),
            "trust": res.trust.decisao, "checks": [asdict(c) for c in res.trust.checks],
            "outputs": {k: v for k, v in res.outputs.items() if isinstance(v, (int, float))},
            "warnings": list(res.warnings), "fidelity": res.fidelity, "meta": res.meta}


def _optimum_flow(spec: ProcessSpec, *, t_cold_in_c: float | None = None, fouling: float = 1.0) -> dict[str, Any]:
    """The optimiser's answer under one scenario (same method, same budget), for the uncertainty statement."""
    problem = _problem(spec, t_cold_in_c=t_cold_in_c, fouling=fouling)
    res = run_method(problem, "scipy-slsqp", budget=spec.budget, seed=spec.seed)
    ev = res.evaluations
    ok = np.where(ev.feasible & ~ev.relaxed)[0] if ev is not None else np.array([], int)
    if not len(ok):
        hi = spec.envelope.flow_kg_s[1]
        coldest = operating_point(spec, hi, t_cold_in_c=t_cold_in_c, fouling=fouling)
        return {"feasible": False, "coldest_return_c": coldest["t_hot_out_c"], "at_flow_kg_s": hi}
    best = int(ok[int(np.argmin(ev.Y["pump_power"][ok]))])
    return {"feasible": True, **operating_point(spec, float(ev.X[best, 0]), t_cold_in_c=t_cold_in_c,
                                                fouling=fouling)}


def _uncertainty(spec: ProcessSpec, baseline: dict, optimum: dict, benchmark: dict,
                 gain_rel: float) -> dict[str, Any]:
    """What this study can and cannot say about its own numbers — measured, not asserted."""
    scenarios = []
    for t in (27.0, 29.0, 31.0, 33.0):
        if t == spec.envelope.t_cold_in_c:
            # the nominal scenario is the study itself, not a second run of the optimiser
            r = {"feasible": True, "flow_kg_s": optimum["flow_kg_s"], "pump_power_w": optimum["pump_power_w"],
                 "t_hot_out_c": optimum["t_hot_out_c"], "gain_vs_baseline": gain_rel}
        else:
            r = _optimum_flow(spec, t_cold_in_c=t)
        scenarios.append({"supply_c": t, "feasible": r["feasible"],
                          "flow_kg_s": r.get("flow_kg_s"), "pump_power_w": r.get("pump_power_w"),
                          "t_hot_out_c": r.get("t_hot_out_c"), "coldest_return_c": r.get("coldest_return_c"),
                          "gain_vs_baseline": (None if not r["feasible"]
                                               else r["pump_power_w"] / baseline["pump_power_w"] - 1.0)})
    fouled = _optimum_flow(spec, fouling=2.0)
    gains = [s["gain_vs_baseline"] for s in scenarios if s["gain_vs_baseline"] is not None]
    nominal = [s for s in scenarios if s["supply_c"] == spec.envelope.t_cold_in_c]
    statement = (
        f"the optimiser lands {abs(benchmark['gap_rel']) * 100:.2f} % below the best of the {benchmark['n_grid']}-point "
        f"exhaustive scan at {benchmark['grid_step_kg_s']:g} kg/s, so the optimum is not a grid artefact; "
        f"across supply temperatures 27-33 degC the optimum flow stays within "
        f"{min(s['flow_kg_s'] for s in scenarios if s['feasible']):.2f}-"
        f"{max(s['flow_kg_s'] for s in scenarios if s['feasible']):.2f} kg/s and the gain against the same baseline "
        f"stays between {min(gains) * 100:+.1f} % and {max(gains) * 100:+.1f} %" if gains else
        "no supply-temperature scenario is feasible, so no spread is stated")
    if not all(s["feasible"] for s in scenarios):
        missing = ", ".join(f"{s['supply_c']:g} degC" for s in scenarios if not s["feasible"])
        statement += (f"; the spec cannot be met at {missing}: at the envelope's maximum flow of "
                      f"{spec.envelope.flow_kg_s[1]:g} kg/s the return is still warmer than "
                      f"{spec.t_hot_target_c:g} degC")
    if fouled["feasible"]:
        statement += (f"; at twice the TEMA fouling the optimum moves to {fouled['flow_kg_s']:.2f} kg/s and "
                      f"{fouled['pump_power_w']:.0f} W")
    else:
        statement += (f"; at twice the TEMA fouling the return at the envelope's maximum flow is "
                      f"{fouled['coldest_return_c']:.2f} degC, above the {spec.t_hot_target_c:g} degC spec, so the "
                      f"plant would need cleaning rather than more flow")
    return {"label": spec.label,
            "numerical": {"grid_step_kg_s": benchmark["grid_step_kg_s"], "grid_best_power_w":
                          benchmark["grid_best_power_w"], "optimizer_power_w": benchmark["optimizer_power_w"],
                          "gap_rel": benchmark["gap_rel"]},
            "supply_temperature": scenarios,
            "fouling": {"scale": 2.0, **{k: fouled.get(k) for k in
                                         ("feasible", "flow_kg_s", "pump_power_w", "t_hot_out_c",
                                          "coldest_return_c")}},
            "nominal_supply_c": spec.envelope.t_cold_in_c,
            "nominal_gain": nominal[0]["gain_vs_baseline"] if nominal else None,
            "not_quantified": ["the correlation error of Kern, Gnielinski and epsilon-NTU",
                               "the pump and motor efficiency and the price of energy",
                               "any plant measurement: this is the preset's model, not an operating exchanger"],
            "statement": statement}


def with_supply(spec: ProcessSpec, t_cold_in_c: float) -> ProcessSpec:
    """The same study at another cooling-water supply temperature (the scenario knob)."""
    return replace(spec, envelope=replace(spec.envelope, t_cold_in_c=float(t_cold_in_c)))


def with_target(spec: ProcessSpec, t_hot_target_c: float) -> ProcessSpec:
    """The same study with another return-temperature spec."""
    return replace(spec, t_hot_target_c=float(t_hot_target_c))
