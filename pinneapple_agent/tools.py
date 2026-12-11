"""The six tools an engineering agent drives, each over a typed API the library already owns.

==========================  ====================================================================================
tool                        what it calls
==========================  ====================================================================================
``problem``                 :func:`pinneapple_intent.compile_study` — a sentence becomes a typed
                            :class:`~pinneapple_intent.contract.StudyContract` with the provenance of every value.
``simulate``                :func:`pinneapple_intent.run_study` — the solver ladder (closed form, immersed solve,
                            refinement), each rung's own checklines, and the run's trust decision.
``train``                   the same ladder's surrogate rung: a sweep through the solver, a regression fitted to it,
                            and its error on the designs held out of the fit.
``optimize``                a search over one design value on the closed form, confirmed by the solver *at the
                            optimum* — the number it reports is the solver's, not the search's.
``validate``                the library :class:`~pinneapple_analysis.trust.trust_report.TrustReport`, fed by the
                            rungs' checks and extended by the agent's own (the surrogate, the optimum).
``report``                  the :class:`~pinneapple_agent.report.EngineeringReport`, whose decision is computed from
                            the validation and the call log.
==========================  ====================================================================================

The tools share one ``state`` dict (the pattern :mod:`pinneapple_autolab.core` already uses): the request, the mode,
the answers, the output folder and the objects each step produced (kept under a ``_`` key, out of the log). A tool
never invents a number: every value it returns is read from a contract, a solver call, a fit or a check, and every
output declares a ``decision`` — the word the call log records next to it.
"""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Any

from pinneapple_analysis.trust.trust_report import (
    CONTRADICTS,
    NOT_RUN,
    SUPPORTS,
    Check,
    TrustReport,
)
from pinneapple_design.intent.spec import DERIVED, from_si
from pinneapple_intent import (
    MODE_SIMULATION,
    READY,
    StudyContract,
    compile_study,
    get_family,
    run_study,
)
from pinneapple_intent.family import (
    ANALYTIC,
    CONVERGENCE,
    NUMERICAL,
    SURROGATE,
    StudyFamily,
    check,
    relative_error,
)

from .log import calls_from_evidence
from .report import EngineeringReport
from .schema import CHOICE, NUMBER, TEXT, Param, Registry, Tool, ToolSchema

# The words a tool reports as its verdict, one per outcome, so a log line says what the call concluded.
REFUSED = "refused"
PASS, FAIL = "pass", "fail"
CONFIRMED, UNCONFIRMED, UNMET, NOT_APPLICABLE = "confirmed", "unconfirmed", "unmet", "not_applicable"
SIMPLE_RUNGS = (ANALYTIC, NUMERICAL, CONVERGENCE)


# ================================================================================================ problem
def _problem(state: dict[str, Any]) -> dict[str, Any]:
    """Compile the request into a typed contract. Reads the request from the run, never from an argument."""
    text = state.get("intent", "")
    mode = state.get("mode", MODE_SIMULATION)
    out_dir = state.get("out_dir") or ""
    contract = compile_study(text, answers=state.get("answers") or None, mode=mode)
    if not isinstance(contract, StudyContract):
        return {"decision": REFUSED,
                "refusal": {"kind": contract.kind, "reason": contract.reason, "needs": contract.needs},
                "questions": [], "quantities": [], "ladder": [],
                "checks": [check("the request compiled into a typed study", False, detail=contract.reason)]}
    family = get_family(contract.family)
    state["_contract"], state["_family"] = contract, family
    files = {}
    if out_dir:
        files["contract"] = contract.write(os.path.join(out_dir, "contract.json"))
    labels = {s.name: s.label for s in family.slots}
    quantities = [{"name": labels.get(q.name, q.name), "value": _shown(q), "provenance": q.provenance,
                   "source": q.quote or q.source} for q in contract.values.values()]
    missing = [q.name for q in contract.values.values() if not q.known]
    checks = [check("every value the study uses is known and records where it came from",
                    not missing, value=len(missing), limit=0,
                    detail="values nobody gave and the family cannot default become questions, not numbers"),
              check("the request names a family the library can run", True, detail=contract.family)]
    return {"decision": READY if contract.status == READY else contract.status,
            "family": contract.family, "mode": contract.mode, "contract_id": contract.id,
            "title": contract.title, "quantities": quantities,
            "questions": [q.to_dict() for q in contract.questions],
            "equations": list(contract.equations), "assumptions": list(contract.assumptions),
            "limitations": list(contract.limitations), "references": list(contract.references),
            "ladder": [{"name": r.name, "label": r.label, "available": r.availability()[0],
                        "reason": r.availability()[1]} for r in contract.ladder],
            "checks": checks, "files": files}


# ================================================================================================ simulate
def _simulate(state: dict[str, Any]) -> dict[str, Any]:
    """Run the solver ladder on the compiled contract and report the quantity of interest with its checks."""
    contract: StudyContract = state["_contract"]
    family: StudyFamily = state["_family"]
    out_dir = os.path.join(state["out_dir"], "simulate") if state.get("out_dir") else None
    run = run_study(contract, out_dir=out_dir, rungs=SIMPLE_RUNGS)
    state["_sim"] = run
    return {"decision": run.decision,
            "qoi": {"name": family.qoi, "label": family.qoi_label, "unit": family.qoi_unit,
                    "value": run.qoi, "rung": _best_rung(run)},
            "rungs": {name: {"ran": m.ran, "reason": m.reason, "outputs": m.outputs, "notes": m.notes,
                             "checks": m.checks, "wall_s": m.wall_s} for name, m in run.measurements.items()},
            "checks": run.checks, "files": run.files, "wall_s": run.wall_s}


# ================================================================================================ train
def _train(state: dict[str, Any]) -> dict[str, Any]:
    """Train the surrogate on the solver and score it on the designs held out of the fit."""
    contract: StudyContract = state["_contract"]
    family: StudyFamily = state["_family"]
    out_dir = os.path.join(state["out_dir"], "train") if state.get("out_dir") else None
    run = run_study(contract, out_dir=out_dir, rungs=(SURROGATE,))
    measurement = run.measurements[SURROGATE]
    held_out = measurement.outputs.get("held_out_relative_error")
    tolerance = family.tolerance
    ok = bool(measurement.ran and held_out is not None and held_out <= tolerance)
    designs = measurement.outputs.get("n_designs")
    state["_train"] = {"held_out_relative_error": held_out,
                       "n_designs": None if designs is None else int(designs),
                       "tolerance": tolerance, "ran": measurement.ran,
                       "note": measurement.notes[0] if measurement.notes else ""}
    state["_surrogate"] = measurement
    return {"decision": PASS if ok else (NOT_RUN if not measurement.ran else FAIL),
            "held_out_relative_error": held_out, "tolerance": tolerance,
            "n_designs": None if designs is None else int(designs),
            "note": measurement.notes[0] if measurement.notes else "",
            "checks": measurement.checks, "files": run.files, "wall_s": run.wall_s}


# ================================================================================================ optimize
def _optimize(state: dict[str, Any], variable: str | None = None, limit: float | None = None,
              limit_sense: str = "at_most", prefer: str = "smallest", lo: float | None = None,
              hi: float | None = None) -> dict[str, Any]:
    """Search one design value on the closed form and confirm the answer on the solver at that value.

    With ``limit`` set, the search looks for the extreme value of the design variable that keeps the quantity of
    interest on the allowed side of it (``at_most``: ``qoi <= limit``); without it, for the extreme value of the
    quantity itself. Either way the value it reports is measured by the solver, and the agreement between the search
    and the solver is a check, not a remark.
    """
    contract: StudyContract = state["_contract"]
    family: StudyFamily = state["_family"]
    slots = family.slot_map()
    chosen, why = _design_variable(family, variable)
    if chosen is None:
        return _not_applicable(state, why)
    slot = slots[chosen]
    declared = slot.bounds or (None, None)
    low = float(lo if lo is not None else declared[0]) if (lo is not None or declared[0] is not None) else None
    high = float(hi if hi is not None else declared[1]) if (hi is not None or declared[1] is not None) else None
    if low is None or high is None or not (0 < low < high):
        return _not_applicable(state, f"the family declares no usable range for {chosen!r}; give lo and hi")
    if lo is not None or hi is not None:
        slot.check(low)
        slot.check(high)

    def measured(value: float) -> float:
        out = family.evaluate(ANALYTIC, _at(contract, slot, value), options={})
        return float(out.outputs[family.qoi])

    grid = _grid(low, high)
    if limit is None:
        at, reason = _extreme(grid, measured, prefer)
        target = measured(at)
    else:
        target = float(limit)
        side = (lambda q: q <= target) if limit_sense == "at_most" else (lambda q: q >= target)
        at, reason = _crossing(grid, measured, side, prefer)
        if at is None:
            state["_opt"] = {"decision": UNMET, "variable": chosen, "lo": low, "hi": high, "limit": target,
                             "limit_sense": limit_sense, "qoi_unit": family.qoi_unit, "reason": reason,
                             "checks": [check(f"a {chosen} in the family's range {reason}", False, value=None,
                                              limit=target, detail=f"the search covered {low:g} to {high:g} m and "
                                                                   f"found no value of {chosen} at which "
                                                                   f"{family.qoi} is "
                                                                   f"{limit_sense.replace('_', ' ')} "
                                                                   f"{target:g} {family.qoi_unit}")],
                             "files": {}}
            return state["_opt"]
    optimum = _at(contract, slot, at)
    solved = family.evaluate(NUMERICAL, optimum, options={"h": family.spacing(optimum, NUMERICAL)})
    solver_qoi = float(solved.outputs[family.qoi]) if solved.ran else None
    analytic_qoi = measured(at)
    error = relative_error(solver_qoi, analytic_qoi) if solver_qoi is not None else None
    checks = [check("the solver confirms the optimum the closed form located",
                    error is not None and error <= family.tolerance, value=error, limit=family.tolerance,
                    detail=f"at {chosen} = {at:.6g} m the closed form gives {analytic_qoi:.6g} {family.qoi_unit} "
                           f"and the solver {solver_qoi}")]
    meets = None
    if limit is not None and solver_qoi is not None:
        bound = target * (1 + family.tolerance) if limit_sense == "at_most" else target * (1 - family.tolerance)
        meets = solver_qoi <= bound if limit_sense == "at_most" else solver_qoi >= bound
        checks.append(check("the design the search reports meets the stated limit, within the study's tolerance",
                            bool(meets), value=solver_qoi, limit=round(bound, 6),
                            detail=f"the limit is {target:g} {family.qoi_unit} {limit_sense.replace('_', ' ')}; the "
                                   f"solver at the reported design gives {solver_qoi:.6g} {family.qoi_unit}"))
    ok = checks[0].get("passed") is True and (meets is not False)
    out_dir = state.get("out_dir") or ""
    files = {}
    if out_dir:
        files["optimum_contract"] = optimum.write(os.path.join(out_dir, "optimize", "contract.json"))
    result = {"decision": CONFIRMED if ok else UNCONFIRMED,
              "variable": chosen, "lo": low, "hi": high, "value": at,
              "unit": slot.unit, "shown": _shown_value(slot, at),
              "qoi_name": family.qoi, "qoi_unit": family.qoi_unit,
              "analytic_qoi": analytic_qoi, "solver_qoi": solver_qoi, "relative_error": error,
              "limit": limit, "limit_sense": limit_sense if limit is not None else "",
              "prefer": prefer, "meets_limit": meets, "reason": reason,
              "optimum_contract_id": optimum.id, "grid_points": len(grid),
              "checks": checks, "files": files, "wall_s": solved.wall_s}
    state["_opt"] = result          # the validation and the report read the optimum from here, not from a log
    return result


def _design_variable(family: StudyFamily, variable: str | None) -> tuple[str | None, str]:
    """The design value to search: the one named, else the family's single critical scale value."""
    if variable is not None:
        if variable not in family.slot_map():
            return None, f"this study has no value called {variable!r}; it takes {sorted(family.slot_map())}"
        return variable, "named by the run"
    scale = [s.name for s in family.slots if s.role == "scale" and s.critical]
    if len(scale) == 1:
        return scale[0], "the study's only critical length"
    if not scale:
        return None, "this study declares no scale value to search; name one with the variable argument"
    return None, (f"the study has {len(scale)} critical length values ({', '.join(scale)}); name the one to search "
                  "with the variable argument")


def _not_applicable(state: dict[str, Any], why: str) -> dict[str, Any]:
    """No design value to search: recorded in the state too, so the validation can never miss that it happened."""
    state["_opt"] = {"decision": NOT_APPLICABLE, "reason": why, "variable": None, "lo": None, "hi": None,
                     "checks": [check("a design value to search", False, detail=why)], "files": {}}
    return state["_opt"]


def _at(contract: StudyContract, slot: Any, value: float) -> StudyContract:
    """The contract with one value replaced by a derived quantity, so the search is recorded like any other value."""
    quantity = slot.quantity(value, slot.unit, DERIVED, source="the optimize step's search, confirmed by the solver")
    values = dict(contract.values)
    values[slot.name] = quantity
    return dataclasses.replace(contract, values=values)


def _grid(low: float, high: float, n: int = 9) -> list[float]:
    """Sample points across the range: geometric when it spans orders of magnitude, linear otherwise."""
    if low > 0 and high / low > 50:
        return [low * (high / low) ** (i / (n - 1)) for i in range(n)]
    return [low + (high - low) * i / (n - 1) for i in range(n)]


def _extreme(grid: list[float], measured: Any, prefer: str) -> tuple[float, str]:
    """The sampled value whose measurement is smallest (or largest), refined between its neighbours."""
    sign = 1.0 if prefer == "smallest" else -1.0
    values = [(x, sign * measured(x)) for x in grid]
    best = min(range(len(values)), key=lambda i: values[i][1])
    low = values[max(0, best - 1)][0]
    high = values[min(len(values) - 1, best + 1)][0]
    for _ in range(40):
        a = low + (high - low) / 3.0
        b = high - (high - low) / 3.0
        if sign * measured(a) <= sign * measured(b):
            high = b
        else:
            low = a
    at = 0.5 * (low + high)
    edge = "it sits at the edge of the family's range, so the closed form is monotone there" if (
        best in (0, len(values) - 1)) else "the closed form turns inside the range"
    return at, f"{'smallest' if prefer == 'smallest' else 'largest'} {edge}"


def _crossing(grid: list[float], measured: Any, side: Any, prefer: str) -> tuple[float | None, str]:
    """The extreme value of the variable on the allowed side of the limit, bisected from the sampled crossing."""
    flags = [bool(side(measured(x))) for x in grid]
    if all(flags):
        at = grid[0] if prefer == "smallest" else grid[-1]
        return at, "every value in the family's range meets the limit"
    if not any(flags):
        return None, "does not meet the limit anywhere in the family's range"
    pairs = [(grid[i], grid[i + 1]) for i in range(len(grid) - 1) if flags[i] != flags[i + 1]]
    bad, good = pairs[0] if prefer == "smallest" else pairs[-1]
    if not side(measured(good)):
        bad, good = good, bad
    geometric = bad > 0 and max(bad, good) / max(min(bad, good), 1e-300) > 1.05
    for _ in range(60):
        mid = math.sqrt(bad * good) if geometric else 0.5 * (bad + good)
        if side(measured(mid)):
            good = mid
        else:
            bad = mid
    return good, (f"the {'smallest' if prefer == 'smallest' else 'largest'} value of the design variable on the "
                  f"allowed side of the limit, bisected on the closed form over the family's range")


# ================================================================================================ validate
def _validate(state: dict[str, Any]) -> dict[str, Any]:
    """The library's trust decision over the solver run, extended by the agent's extra steps and never relaxed."""
    run = state.get("_sim")
    if run is None:
        raise ValueError("validate: the solver has not run, so there is nothing to validate")
    contract: StudyContract = state["_contract"]
    checks = list(run.trust.checks)
    if state.get("_train") is not None:
        trained = state["_train"]
        held_out = trained.get("held_out_relative_error")
        status = NOT_RUN if not trained.get("ran") or held_out is None else (
            SUPPORTS if held_out <= trained["tolerance"] else CONTRADICTS)
        checks.append(Check(name="the surrogate on designs held out of its fit", status=status, critical=False,
                            value=None if held_out is None else float(held_out),
                            limit=float(trained["tolerance"]), source="pinneapple_agent.train",
                            reason="" if status != NOT_RUN else "the surrogate rung did not run"))
    optimum = state.get("_opt")
    if optimum is not None and optimum.get("decision") in (CONFIRMED, UNCONFIRMED, UNMET, NOT_APPLICABLE):
        checks += _optimum_checks(optimum)
    trust = TrustReport(checks, model=f"pinneapple_agent/{contract.family}/{contract.mode}",
                        details={**dict(run.trust.details), "agent": "pinneapple_agent",
                                 "rungs": list(run.measurements)})
    state["_trust"] = trust
    return {"decision": trust.decisao, "score": trust.score, "coverage": trust.cobertura,
            "blockers": trust.motivos,
            "checks": [{"name": c.name, "status": c.status, "critical": c.critical, "value": c.value,
                        "limit": c.limit, "reason": c.reason} for c in checks]}


def _optimum_checks(optimum: dict[str, Any]) -> list[Check]:
    """The agent's own checks on the design search: the number is the solver's, and it meets the stated limit.

    A design the search could not answer — no value in the family's range meets the limit, or no value to search
    was named — contradicts, so the run is reviewed instead of approved. That is the point of the design step: "the
    study is right and the target is out of reach" is a finding, not an approval.
    """
    decision = optimum.get("decision")
    if decision in (UNMET, NOT_APPLICABLE):
        return [Check(name="a design that meets the stated limit was found", status=CONTRADICTS, critical=False,
                      value=None, limit=optimum.get("limit"), source="pinneapple_agent.optimize",
                      reason=f"{optimum.get('reason')}: the search covered {optimum.get('lo')} to "
                             f"{optimum.get('hi')} m for {optimum.get('limit')} "
                             f"{optimum.get('qoi_unit') or ''}".strip())]
    checks = []
    error = optimum.get("relative_error")
    checks.append(Check(name="the solver confirms the design the search reported",
                        status=SUPPORTS if (error is not None and decision == CONFIRMED) else CONTRADICTS,
                        critical=True, value=None if error is None else float(error), limit=None,
                        source="pinneapple_agent.optimize",
                        reason=f"{optimum.get('variable')} = {optimum.get('value'):.6g} m: the closed form said "
                               f"{optimum.get('analytic_qoi'):.6g}, the solver "
                               f"{optimum.get('solver_qoi')}"))
    if optimum.get("meets_limit") is not None:
        checks.append(Check(name="the reported design meets the stated limit",
                            status=SUPPORTS if optimum["meets_limit"] else CONTRADICTS, critical=False,
                            value=optimum.get("solver_qoi"), limit=optimum.get("limit"),
                            source="pinneapple_agent.optimize",
                            reason=f"the limit is {optimum.get('limit')} {optimum.get('qoi_unit')} "
                                   f"{str(optimum.get('limit_sense')).replace('_', ' ')}"))
    return checks


# ================================================================================================ report
def _report(state: dict[str, Any]) -> dict[str, Any]:
    """Assemble the report and let the object decide: the decision is computed, never written."""
    contract: StudyContract | None = state.get("_contract")
    family: StudyFamily | None = state.get("_family")
    run = state.get("_sim")
    calls = calls_from_evidence(state.get("_evidence") or ())
    report = EngineeringReport(
        intent=state.get("intent", ""),
        contract_id="" if contract is None else contract.id,
        family="" if contract is None else contract.family,
        mode="" if contract is None else contract.mode,
        title="" if family is None else family.title,
        qoi=_qoi_block(family, run),
        calls=tuple(calls),
        validation=state.get("_trust"),
        required=tuple(state.get("required") or ()),
        quantities=_quantities(contract, family),
        assumptions=() if contract is None else contract.assumptions,
        limitations=() if contract is None else contract.limitations,
        references=() if contract is None else contract.references,
        ladder=_ladder(contract, run, state.get("_surrogate")),
        optimization=state.get("_opt"),
        surrogate=state.get("_train"),
        notes=tuple(_notes(state)),
        wall_s=float(state.get("_wall_s") or 0.0),
    )
    state["_report"] = report
    files = {}
    if state.get("out_dir"):
        files = report.write(state["out_dir"])
    return {"decision": report.decision, "approved": report.approved, "blockers": report.blockers,
            "unsupported": list(report.unsupported), "files": files,
            "checks": report.checks}


# ================================================================================================ the registry
def engineering_registry() -> Registry:
    """The closed tool set of one engineering run, with the schema of every argument."""
    return Registry([
        Tool(ToolSchema(
            name="problem", title="Compile the request",
            summary="Turn the request into a typed study contract: the family, the equations, the ladder and the "
                    "provenance of every value; a value nobody gave becomes a question.",
            returns={"contract_id": "the hash of the contract", "family": "the study family it matched",
                     "quantities": "one row per value, with where it came from", "questions": "what is still open"},
            trust="the contract refuses to carry a value without provenance"), _problem),
        Tool(ToolSchema(
            name="simulate", title="Solve the study",
            summary="Run the solver ladder (closed form, immersed finite cell, refinement) and read the quantity of "
                    "interest from the most reliable rung that ran.",
            returns={"qoi": "the quantity of interest", "rungs": "each rung's outputs and checks",
                     "checks": "the solver against the closed form and against refinement"},
            requires=("problem",),
            trust="pinneapple_intent.builds the TrustReport over the rungs' checks; a solver that misses the closed "
                  "form is critical and rejects"), _simulate),
        Tool(ToolSchema(
            name="train", title="Train the surrogate",
            summary="Sweep one input through the solver, fit a regression to it and score it on the designs held out "
                    "of the fit — the surrogate is measured against the solver it replaces.",
            returns={"held_out_relative_error": "mean relative error on the held-out designs",
                     "n_designs": "how many solver runs the sweep used"},
            requires=("simulate",),
            trust="the held-out error is a non-critical check: a surrogate that misses is a review, not a passed "
                  "study"), _train),
        Tool(ToolSchema(
            name="optimize", title="Search one design value",
            summary="Search the family's range of one design variable on the closed form (the extreme value that "
                    "meets the limit, or the extreme quantity), then solve at that value so the reported number is "
                    "the solver's.",
            inputs=(Param("variable", TEXT, "the value to search; default: the study's only critical length"),
                    Param("limit", NUMBER, "a bound on the quantity of interest, in that quantity's SI unit (the "
                                            "study says which: K for a temperature, Pa for a pressure)",
                          required=False),
                    Param("limit_sense", CHOICE, "which side of the limit is allowed", choices=("at_most", "at_least"),
                          default="at_most"),
                    Param("prefer", CHOICE, "which end of the allowed designs to report",
                          choices=("smallest", "largest"), default="smallest"),
                    Param("lo", NUMBER, "the low end of the search window",
                          unit="the variable's SI unit", required=False),
                    Param("hi", NUMBER, "the high end of the search window",
                          unit="the variable's SI unit", required=False)),
            returns={"value": "the design value, SI", "shown": "the same, in the unit a reader expects",
                     "analytic_qoi": "what the search predicted", "solver_qoi": "what the solver measured there"},
            requires=("simulate",),
            trust="the solver at the optimum is a critical check on the number the report recommends"), _optimize),
        Tool(ToolSchema(
            name="validate", title="Decide",
            summary="Build the library's trust report over everything the run recorded — the rungs' checks, the "
                    "surrogate and the optimum — and report its decision and why.",
            returns={"decision": "APPROVED, REVIEW or REJECT", "score": "weighted share of the checks that passed",
                     "coverage": "share of the checks that ran", "blockers": "why it is not approved"},
            requires=("simulate",),
            trust="pinneapple_analysis.trust.trust_report owns the rule: a contradicted critical check rejects, any "
                  "other contradicted check reviews, missing coverage reviews"), _validate),
        Tool(ToolSchema(
            name="report", title="Deliver the report",
            summary="Assemble the report from what the run recorded and let the object compute the decision; every "
                    "number in it is one a tool returned.",
            returns={"decision": "the report's decision", "approved": "whether it is APPROVED",
                     "blockers": "what stands between it and approval", "files": "where it was written"},
            requires=("problem",),
            trust="pinneapple_agent.report.EngineeringReport has no decision field: it is computed from the "
                  "validation and the call log, so a failed step cannot be reported as approved"), _report),
    ])


# ================================================================================================ helpers
def _shown(quantity: Any) -> str:
    """A quantity as the report prints it: the SI value and its unit, from the contract, never reformatted."""
    return f"{quantity.value:.6g} {quantity.unit}".strip() if quantity.known else "?"


def _shown_value(slot: Any, value: float) -> str:
    """A design value in the unit the slot is read in (mm for a wall), with the SI value kept alongside."""
    unit = slot.shown_unit()
    if unit and unit != slot.unit:
        return f"{from_si(value, unit):.4g} {unit}"
    return f"{value:.6g} {slot.unit}".strip()


def _best_rung(run: Any) -> str:
    for name in (CONVERGENCE, NUMERICAL, ANALYTIC):
        measurement = run.measurements.get(name)
        if measurement is not None and measurement.ran and measurement.outputs.get(
                get_family(run.family).qoi) is not None:
            return name
    return "none"


def _qoi_block(family: StudyFamily | None, run: Any) -> dict[str, Any]:
    if family is None or run is None:
        return {}
    return {"name": family.qoi, "label": family.qoi_label, "unit": family.qoi_unit, "value": run.qoi,
            "rung": _best_rung(run)}


def _quantities(contract: StudyContract | None, family: StudyFamily | None) -> tuple[dict[str, Any], ...]:
    if contract is None or family is None:
        return ()
    labels = {s.name: s.label for s in family.slots}
    return tuple({"name": labels.get(q.name, q.name), "value": _shown(q),
                  "provenance": f"{q.provenance}{': ' + (q.quote or q.source) if (q.quote or q.source) else ''}"}
                 for q in contract.values.values())


def _notes(state: dict[str, Any]) -> list[str]:
    """Why the run is what it is: what the planner recorded, plus what the request still needs when nothing ran."""
    notes = list(state.get("notes") or [])
    problem = state.get("problem") or {}
    questions = problem.get("questions") or []
    if questions:
        notes.append("the request still needs: " + "; ".join(str(q.get("question") or q.get("slot"))
                                                             for q in questions))
    refusal = problem.get("refusal") or {}
    if refusal:
        notes.append(f"the request was refused ({refusal.get('kind')}): {refusal.get('reason')} — it needs: "
                     f"{refusal.get('needs')}")
    return notes


def _ladder(contract: StudyContract | None, run: Any, surrogate: Any = None) -> tuple[dict[str, Any], ...]:
    """Each rung of the contract's ladder with what the run did with it (the surrogate rung comes from ``train``)."""
    if contract is None:
        return ()
    out = []
    for rung in contract.ladder:
        measurement = None
        if rung.name == SURROGATE and surrogate is not None:
            measurement = surrogate
        elif run is not None:
            measurement = run.measurements.get(rung.name)
        if measurement is None:
            decision = "not attempted by this run"
        elif measurement.ran:
            decision = "ran, " + ("checks passed" if measurement.passed else "a check failed")
        else:
            decision = f"not run — {measurement.reason}"
        out.append({"name": rung.name, "label": rung.label, "decision": decision})
    return tuple(out)


__all__ = ["engineering_registry", "SIMPLE_RUNGS", "REFUSED", "PASS", "FAIL",
           "CONFIRMED", "UNCONFIRMED", "UNMET", "NOT_APPLICABLE"]
