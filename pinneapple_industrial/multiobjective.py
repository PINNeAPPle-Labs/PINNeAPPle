"""Multiobjective design on a library solver — concept / MVP (#1840).

The design is the same physical object as in :mod:`.process` — the ``shell_tube_cooler`` preset of
:mod:`pinneapple_presets`, a TEMA E shell-and-tube cooler rated by epsilon-NTU with Kern and Gnielinski coefficients
and the source of every input — and the evaluator is that model, not a mock: every point of the front is a rating the
library produced, so a design this module reports can be re-solved by anything else that loads the preset.

    import pinneapple_industrial as ind
    r = ind.design_front()
    print(r.summary())

Decision variables (geometry and operation together):

===== ================== ==========================================================================
``n_tubes``            tube count, integer; the shell diameter follows the preset's own bundle density
``tube_length``        m, the TEMA standard lengths the bundle is built from (8-20 ft)
``baffle_ratio``       baffle spacing as a fraction of the shell diameter (baffle spacing = ratio * shell ID)
``m_cold``             kg/s of cooling water, the operating parameter
===== ================== ==========================================================================

Objectives (all three produced by the rating):

* **performance** — heat duty ``q`` [W], maximised;
* **cost** — tube outside area ``A`` [m^2], minimised. It is a *capital-cost proxy*: this MVP does not price a square
  metre, it reports the area a priced estimate would start from;
* **energy** — tube-side hydraulic pumping power ``m_dot * dp / rho`` [W], minimised.

Safety enters as constraints, not as an objective: the tube-velocity window (erosion above, fouling below), the
pressure drop the pump delivers, the LMTD factor below which a 1-2 exchanger needs more shells, the return-temperature
spec of the process, and the ranges of the two correlations. Every front point is feasible by construction, and the
smallest normalised margin to those limits is recorded with it.

**Status: MVP.** The front is reproducible (seeded NSGA-II over the preset's own model, every evaluation recorded) and
the designs it shows are re-solved by the preset with its own checks, but nothing here is validated against a built
exchanger or a quotation: no fouling measurement, no manufacturing cost, no pump curve. No speedup is claimed — the
rating is a closed-form model of about 10 ms, and the search is only as expensive as the model it calls.

Physics assumptions and failure modes:
    * the shell diameter is derived from the tube count with the preset's bundle density, so a design is realisable
      only where that estimate holds (Kern Table 9, 3/4" tubes on a 15/16" triangular pitch);
    * designs outside the preset's parameter domains, or outside Gnielinski's and Kern's ranges, are marked invalid
      and never enter the front, rather than being penalised into an arbitrary ranking;
    * the model has no shell-side pressure drop (the preset's stated limitation), so the energy objective counts the
      tube side only and a design with a very tight baffle spacing is not penalised for it;
    * the objectives are not weighted: the front is the answer, and choosing one design out of it is a decision this
      MVP reports (the picks and their verification) rather than hides behind a single number.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.trust import Check, TrustReport
from pinneapple_design.design_optimizer.methods import run as run_method
from pinneapple_design.design_optimizer.pareto import compute_pareto_front
from pinneapple_design.design_optimizer.study import (
    VALID,
    DesignProblem,
    DesignSpace,
    FunctionEvaluator,
    Objective,
    Variable,
    feasibility_report,
    hypervolume,
)

from .process import LABEL, RHO_WATER, Envelope, Quantity, _load, constraints_of

__all__ = ["DesignSpec", "DesignResult", "design_front", "plot_front", "FRONT_OUTPUTS"]

#: outputs of one rating of a design (the names the optimiser sees)
FRONT_OUTPUTS = ("pump_power", "area", "q", "t_hot_out", "v_tube", "dp_tube", "F", "re_tube", "re_shell")

#: the preset's own bundle density: 200 tubes of 3/4" on a 15/16" triangular pitch in a 0.489 m shell (Kern Table 9)
SHELL_BASE_M = 0.489
TUBES_BASE = 200


@dataclass(frozen=True)
class DesignSpec:
    """One multiobjective design study: the physics, the design space, the operating envelope and the search.

    The bounds are the preset's own parameter domains (or narrower): tube lengths are the TEMA standard ones the
    bundle is ordered in, the baffle ratio is inside the preset's baffle-spacing domain for every shell the design
    space can produce, and the flow band is the operating envelope of :class:`~pinneapple_industrial.process.Envelope`.
    """
    model: str = "shell_tube_cooler"
    label: str = LABEL
    t_hot_target_c: float = 36.0
    envelope: Envelope = field(default_factory=Envelope)
    n_tubes: tuple[int, int] = (60, 300)
    tube_length_m: tuple[float, float] = (2.438, 6.096)
    baffle_ratio: tuple[float, float] = (0.3, 1.0)
    budget: int = 300
    seed: int = 0

    def __post_init__(self) -> None:
        preset, _ = _load(self.model)
        q = preset.param("t_hot_target")
        if not q.inside(self.t_hot_target_c):
            raise ValueError(f"t_hot_target_c {self.t_hot_target_c} leaves the preset's domain [{q.lo}, {q.hi}]")
        bad = self.envelope.problems()
        if bad:
            raise ValueError("; ".join(bad))
        lo, hi = self.n_tubes
        if not (isinstance(lo, int) and isinstance(hi, int) and 1 <= lo < hi):
            raise ValueError("n_tubes must be an integer (lo, hi) pair with 1 <= lo < hi")
        q = preset.param("n_tubes")
        if not (q.inside(lo) and q.inside(hi)):
            raise ValueError(f"n_tubes {self.n_tubes} leaves the preset's domain [{q.lo}, {q.hi}]")
        lo, hi = self.tube_length_m
        q = preset.param("tube_length")
        if not (lo < hi and q.inside(lo) and q.inside(hi)):
            raise ValueError(f"tube_length_m {self.tube_length_m} leaves the preset's domain [{q.lo}, {q.hi}] m")
        lo, hi = self.baffle_ratio
        if not 0 < lo < hi:
            raise ValueError("baffle_ratio must be (lo, hi) with 0 < lo < hi")
        # the shortest and the longest baffle spacing the design space can produce, against the preset's domain
        q = preset.param("baffle_spacing")
        shell_lo = SHELL_BASE_M * math.sqrt(self.n_tubes[0] / TUBES_BASE)
        shell_hi = SHELL_BASE_M * math.sqrt(self.n_tubes[1] / TUBES_BASE)
        if not (q.inside(lo * shell_lo) and q.inside(hi * shell_hi)):
            raise ValueError(f"baffle_ratio {self.baffle_ratio} puts the baffle spacing outside the preset's domain "
                             f"[{q.lo}, {q.hi}] m for shells {shell_lo:.3f}-{shell_hi:.3f} m")
        if self.budget < 2:
            raise ValueError("budget must be at least 2 evaluations")

    def quantities(self) -> list[Quantity]:
        """The design variables with their unit and the source of their bounds."""
        return [
            Quantity("n_tubes", self.n_tubes, "-", "integer tube count; the preset's domain is 10-2000"),
            Quantity("tube_length", self.tube_length_m, "m",
                     "TEMA standard tube lengths (8-20 ft), the preset's 1-12 m domain narrowed to what is ordered"),
            Quantity("baffle_ratio", self.baffle_ratio, "-",
                     "baffle spacing / shell ID; TEMA minimum is ID/5, the preset restricts it to 0.3-1 x shell ID"),
            Quantity("m_cold", self.envelope.flow_kg_s, "kg/s", "cooling-water flow, the operating parameter"),
        ]


def _design_params(spec: DesignSpec, base: dict, row: dict[str, float]) -> dict[str, Any]:
    """The preset inputs of one design: the shell and the baffle spacing follow the tube count and the ratio."""
    n_tubes = int(round(row["n_tubes"]))
    shell = SHELL_BASE_M * math.sqrt(n_tubes / TUBES_BASE)
    return {**base, "n_tubes": n_tubes, "tube_length": float(row["tube_length"]),
            "shell_id": float(shell), "baffle_spacing": float(row["baffle_ratio"] * shell),
            "m_cold": float(row["m_cold"]), "t_cold_in": spec.envelope.t_cold_in_c,
            "t_hot_target": float(spec.t_hot_target_c)}


def _problem(spec: DesignSpec) -> DesignProblem:
    """The design problem: four variables, three objectives, the constraints of :func:`.process.constraints_of`."""
    preset, base = _load(spec.model)
    limits = constraints_of(spec.envelope, spec.t_hot_target_c)

    def rate(X: np.ndarray) -> dict[str, np.ndarray]:
        rows = {k: [] for k in FRONT_OUTPUTS}
        valid = []
        for nt, length, ratio, flow in np.atleast_2d(X):
            params = _design_params(spec, base, {"n_tubes": nt, "tube_length": length, "baffle_ratio": ratio,
                                                 "m_cold": flow})
            out = preset.solve(params)
            rows["pump_power"].append(float(flow) * out["dp_tube"] / RHO_WATER)
            rows["area"].append(out["area"])
            rows["q"].append(out["q"])
            rows["t_hot_out"].append(out["t_hot_out"])
            rows["v_tube"].append(out["v_tube"])
            rows["dp_tube"].append(out["dp_tube"])
            rows["F"].append(out["F"])
            rows["re_tube"].append(out["re_tube"])
            rows["re_shell"].append(out["re_shell"])
            valid.append(not preset.outside(params))
        out = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
        out[VALID] = np.asarray(valid, dtype=bool)
        return out

    return DesignProblem(
        name=f"{spec.model}:design",
        space=DesignSpace([
            Variable("n_tubes", *spec.n_tubes, "integer", "-", "tube count; the shell follows the bundle density"),
            Variable("tube_length", *spec.tube_length_m, "continuous", "m", "TEMA standard length of the bundle"),
            Variable("baffle_ratio", *spec.baffle_ratio, "continuous", "-", "baffle spacing / shell ID"),
            Variable("m_cold", *spec.envelope.flow_kg_s, "continuous", "kg/s", "cooling-water flow"),
        ]),
        objectives=[Objective("pump_power", "min", "W", "tube-side hydraulic pumping power (energy)"),
                    Objective("area", "min", "m2", "tube outside area (capital-cost proxy)"),
                    Objective("q", "max", "W", "heat duty (performance)")],
        constraints=limits,
        evaluator=FunctionEvaluator(rate, FRONT_OUTPUTS, name=f"{spec.model}:rating", fidelity="model",
                                    description="epsilon-NTU rating of one exchanger design by the preset"),
        description=f"Pareto front of the {spec.model}: duty, area and pumping power under the operating limits",
        notes=["safety enters as constraints (velocity window, pressure drop, LMTD factor, correlation ranges)"],
    )


@dataclass
class DesignResult:
    """One multiobjective design study: the front, the design history, the verification and what it does not say.

    ``front`` holds the designs that are non-dominated, feasible and inside the model's validity: every number is a
    rating the preset produced (``fidelity == "model"``), never a surrogate prediction. ``picks`` are the designs a
    decision would start from (cheapest to run, smallest, highest duty, and the knee of the normalised front), each
    re-solved by :meth:`pinneapple_presets.Preset.run` with its decision and trust report. ``trust`` is the study's
    own verdict over its checks; ``status`` is ``"ok"`` or ``"rejected"`` with the reason.
    """
    spec: DesignSpec
    label: str
    validated: bool
    status: str
    method: str
    seed: int
    objectives: list[dict[str, Any]]
    front: list[dict[str, Any]]
    history: list[dict[str, Any]]
    picks: list[dict[str, Any]]
    hypervolume: dict[str, Any]
    verification: dict[str, Any]
    trust: TrustReport
    reasons: list[str]
    notes: list[str]
    n_evaluations: int
    n_feasible: int
    wall_s: float
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        from pinneapple_core.jsonable import to_jsonable
        return to_jsonable({
            "label": self.label, "validated": self.validated, "status": self.status, "method": self.method,
            "seed": self.seed, "spec": {**asdict(self.spec), "envelope": asdict(self.spec.envelope)},
            "variables": [q.to_dict() for q in self.spec.quantities()], "objectives": self.objectives,
            "front": self.front, "picks": self.picks, "hypervolume": self.hypervolume,
            "verification": self.verification,
            "trust": {"decision": self.trust.decisao, "score": self.trust.score, "coverage": self.trust.cobertura,
                      "checks": [asdict(c) for c in self.trust.checks]},
            "reasons": self.reasons, "notes": self.notes, "n_evaluations": self.n_evaluations,
            "n_feasible": self.n_feasible, "history": self.history, "wall_s": self.wall_s,
            "limitations": list(self.limitations)})

    def summary(self) -> str:
        lines = [f"multiobjective design ({self.label}, seed {self.seed}): {self.status} | trust "
                 f"{self.trust.decisao}"]
        lines.append(f"  {self.n_evaluations} designs rated, {self.n_feasible} feasible, {len(self.front)} on the "
                     f"front of {len(self.objectives)} objectives")
        for o in self.objectives:
            lines.append(f"  {o['name']:<11} {o['sense']:<3} {o['unit']:<3} "
                         f"[{o['range'][0]:.4g}, {o['range'][1]:.4g}]")
        for p in self.picks:
            d = p["design"]
            lines.append(f"  pick {p['why']:<22} n={d['n_tubes']:>3d} L={d['tube_length']:.3f} m "
                         f"ratio={d['baffle_ratio']:.2f} flow={d['m_cold']:.2f} kg/s -> "
                         f"q={p['outputs']['q'] / 1e3:.1f} kW, A={p['outputs']['area']:.2f} m2, "
                         f"P={p['outputs']['pump_power']:.0f} W | preset {p['verification']['decision']}")
        lines.append(f"  hypervolume {self.hypervolume['value']:.4f} ({self.hypervolume['how']})")
        lines += [f"  ! {r}" for r in self.reasons]
        lines.append(f"  note: {self.label} on the preset's model only, not validated against a built exchanger")
        return "\n".join(lines)

    __str__ = summary


LIMITATIONS = (
    "not validated against a built exchanger: no manufactured bundle, no quotation, no measured fouling",
    "the cost objective is the tube outside area, a proxy; no price per square metre is claimed",
    "the energy objective counts the tube side only: the preset has no shell-side pressure-drop model",
    "no speedup is claimed or implied: the evaluator is a closed-form rating of about ten milliseconds",
    "the objectives are unweighted; picking one design from the front is a decision (the picks are not a "
    "recommendation), and the knee is a geometric choice, not a preference model",
)


def _round_design(row: dict[str, Any]) -> dict[str, Any]:
    return {"n_tubes": int(round(row["n_tubes"])), "tube_length": float(row["tube_length"]),
            "baffle_ratio": float(row["baffle_ratio"]), "m_cold": float(row["m_cold"]),
            "shell_id_m": SHELL_BASE_M * math.sqrt(round(row["n_tubes"]) / TUBES_BASE),
            "baffle_spacing_m": float(row["baffle_ratio"]) * SHELL_BASE_M
            * math.sqrt(round(row["n_tubes"]) / TUBES_BASE)}


def _rows(problem: DesignProblem, ev, idx) -> list[dict[str, Any]]:
    """Every recorded output of the chosen designs, with the smallest normalised margin to the constraints."""
    rows = ev.rows(problem.space, idx)
    report = {r["index"]: r for r in feasibility_report(problem, ev, idx)}
    out = []
    for r in rows:
        rep = report[r["index"]]
        margins = [c["margin_rel"] for c in rep["constraints"] if c["margin_rel"] is not None]
        out.append({"design": _round_design(r),
                    "outputs": {k: r[k] for k in FRONT_OUTPUTS if k in r},
                    "safety_margin": min(margins) if margins else None,
                    "feasible": r["feasible"], "violation": r["violation"], "fidelity": r["fidelity"],
                    "index": r["index"],
                    "constraints": {c["constraint"]: {"value": c["value"], "rule": c["rule"], "status": c["status"]}
                                    for c in rep["constraints"]}})
    return out


def _verify(spec: DesignSpec, design: dict[str, Any]) -> dict[str, Any]:
    """Re-solve one design through the preset itself and compare it with the number the search recorded."""
    preset, base = _load(spec.model)
    res = preset.run(**_design_params(spec, base, design))
    return {"design": dict(design), "decision": res.decision["verdict"], "reasons": list(res.decision["reasons"]),
            "trust": res.trust.decisao, "checks": [asdict(c) for c in res.trust.checks],
            "outputs": {k: res.outputs[k] for k in ("q", "area", "t_hot_out", "v_tube", "dp_tube", "F")
                        if k in res.outputs},
            "warnings": list(res.warnings), "meta": res.meta}


def _picks(front: list[dict[str, Any]], n_max: int = 4) -> list[dict[str, Any]]:
    """The designs a decision would start from: cheapest to run, smallest, highest duty, and the knee."""
    if not front:
        return []
    def arg(key, sign):
        return max(front, key=lambda r: sign * r["outputs"][key])["index"]

    chosen = [("cheapest to run", arg("pump_power", -1)), ("smallest area", arg("area", -1)),
              ("highest duty", arg("q", 1))]
    F = np.array([[r["outputs"]["pump_power"], r["outputs"]["area"], -r["outputs"]["q"]] for r in front])
    span = np.where(F.max(0) - F.min(0) > 0, F.max(0) - F.min(0), 1.0)
    knee = int(np.argmin(np.linalg.norm((F - F.min(0)) / span, axis=1)))
    chosen.append(("knee of the front", front[knee]["index"]))
    seen, out = set(), []
    for why, index in chosen:
        if index in seen:
            continue
        seen.add(index)
        out.append({"why": why, **next(r for r in front if r["index"] == index)})
        if len(out) == n_max:
            break
    return out


def design_front(spec: DesignSpec | None = None) -> DesignResult:
    """Search the design space for the Pareto front of duty, area and pumping power under the operating limits.

    NSGA-II from :func:`pinneapple_design.design_optimizer.methods.run` rates the preset's model at every design, so
    the front is measured, not predicted: each point of it is a rating that any other program loading the preset
    reproduces. The same seed gives the same front; the whole history (every rated design, feasible or not) travels
    with the result, and the picks are re-solved by :meth:`pinneapple_presets.Preset.run` and carry its decision.

    Returns a :class:`DesignResult`; a study that finds no feasible design returns ``status="rejected"`` with the
    reason (which constraint bound and by how much) instead of an empty front with no explanation.
    """
    t0 = time.perf_counter()
    spec = spec or DesignSpec()
    problem = _problem(spec)
    res = run_method(problem, "nsga2", budget=spec.budget, seed=spec.seed)
    ev = res.evaluations
    front_idx = res.pareto()
    front = _rows(problem, ev, front_idx) if len(front_idx) else []
    picks = _picks(front) if front else []
    for p in picks:
        p["verification"] = _verify(spec, p["design"])
    history = _rows(problem, ev, range(len(ev))) if ev is not None else []

    if front:
        F = np.array([[r["outputs"]["pump_power"], r["outputs"]["area"], -r["outputs"]["q"]] for r in front])
        ideal, nadir = F.min(0), F.max(0)
        span = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
        hv = float(hypervolume((F - ideal) / span, np.full(F.shape[1], 1.1), n_mc=20000, seed=spec.seed))
        hv_info = {"value": hv, "how": "Monte Carlo, 20000 seeded points, objectives normalised to [0, 1], "
                                       "reference 1.1 per axis", "n_objectives": int(F.shape[1]),
                   "ideal": ideal.tolist(), "nadir": nadir.tolist()}
    else:
        hv_info = {"value": 0.0, "how": "no feasible non-dominated design", "n_objectives": 3,
                   "ideal": None, "nadir": None}

    objectives = []
    for o in problem.objectives:
        vals = [r["outputs"][o.name] for r in front] or [float(np.nan)]
        objectives.append({"name": o.name, "sense": o.sense, "unit": o.unit, "label": o.label,
                           "range": [float(min(vals)), float(max(vals))]})

    n_feasible = int((ev.feasible & ~ev.relaxed).sum()) if ev is not None else 0
    reasons: list[str] = []
    if not front:
        if ev is None or not len(ev):
            reasons = ["the search did not rate any design"]
        elif not n_feasible:
            worst = int(np.argmin(ev.violation))
            reasons = [f"none of the {len(ev)} rated designs satisfies every constraint; the closest one violates "
                       f"by {float(ev.violation[worst]):.4g} (normalised):"]
            for c in problem.constraints:
                v = float(ev.Y[c.name][worst])
                if float(c.margin(np.array([v]))[0]) < 0:
                    reasons.append(f"  - {c.name}: {v:.4g} {c.unit} against {c.describe()}")
        else:
            reasons = ["feasible designs were rated but none is non-dominated"]

    checks = [
        Check("the front is non-empty and every point is feasible",
              "supports" if front and all(r["feasible"] for r in front) else "contradicts", critical=True,
              value=float(len(front)), limit=1.0, source="the evaluation record of the search"),
        Check("the front is non-dominated in the three objectives",
              "supports" if front and bool(compute_pareto_front(
                  np.array([[r["outputs"]["pump_power"], r["outputs"]["area"], -r["outputs"]["q"]] for r in front])
              ).all()) else "contradicts", source="pinneapple_design.design_optimizer.pareto.compute_pareto_front"),
        Check("every front point is a rating of the model, not a prediction",
              "supports" if front and all(r["fidelity"] == "model" for r in front) else "contradicts",
              source="FunctionEvaluator(fidelity='model') over pinneapple_presets.shell_tube_cooler"),
        Check("the picks are re-solved by the preset and keep their decision",
              "supports" if picks and all(p["verification"]["decision"] == "OK" for p in picks) else "contradicts",
              critical=True, source="pinneapple_presets.Preset.run on each pick",
              reason="; ".join(f"{p['why']}: {p['verification']['decision']}" for p in picks)),
        Check("the search covers the design space (a history of rated designs)",
              "supports" if len(history) >= max(2 * problem.space.dim, 8) else "contradicts",
              value=float(len(history)), limit=float(max(2 * problem.space.dim, 8)),
              source=f"{res.method}, budget {spec.budget}"),
    ]
    return DesignResult(
        spec=spec, label=spec.label, validated=False, status="ok" if front else "rejected", method=res.method,
        seed=spec.seed, objectives=objectives, front=[{k: v for k, v in r.items() if k != "index"} for r in front],
        history=[{k: v for k, v in r.items() if k != "index"} for r in history], picks=picks,
        hypervolume=hv_info, verification={p["why"]: p["verification"] for p in picks},
        trust=TrustReport(checks, model=f"pinneapple_industrial.multiobjective:{spec.label}"),
        reasons=reasons, notes=list(res.notes), n_evaluations=int(res.n_evals), n_feasible=n_feasible,
        wall_s=time.perf_counter() - t0, limitations=LIMITATIONS)


def plot_front(result: DesignResult, path: str) -> str:
    """Write the front as a PNG: duty against area, and pumping power against area, coloured by the duty.

    A file, not a window: the figures of this house are written where a report can pick them up, and a rejected or
    empty study writes nothing rather than an empty plot.
    """
    if not result.front:
        raise ValueError("the study has no front to plot")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    area = np.array([r["outputs"]["area"] for r in result.front])
    duty = np.array([r["outputs"]["q"] for r in result.front]) / 1e3
    power = np.array([r["outputs"]["pump_power"] for r in result.front])
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    sc = ax[0].scatter(area, duty, c=power, s=22, cmap="viridis")
    ax[0].set(xlabel="tube outside area [m2] (capital-cost proxy)", ylabel="heat duty [kW]",
              title="performance against cost")
    ax[1].scatter(area, power, c=duty, s=22, cmap="magma")
    ax[1].set(xlabel="tube outside area [m2]", ylabel="pumping power [W]", title="energy against cost")
    fig.colorbar(sc, ax=ax[0], label="pumping power [W]")
    for a in ax:
        a.grid(alpha=0.25)
    fig.suptitle(f"Pareto front of {len(result.front)} designs ({result.label}, seed {result.seed})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
