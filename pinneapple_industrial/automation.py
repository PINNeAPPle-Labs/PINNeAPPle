"""Engineering automation (#1837): a CAD -> mesh -> solve -> dataset -> model -> report pipeline you can re-run.

The pipeline is the wiring, not a second solver: every step calls what this library already has (the geometry
template of ``pinneapple_design.fitmesh``, the grid-convergence study and the campaign/dataset/benchmark of
``pinneapple_autolab.study``, the P1 elements of :mod:`.acceleration`), and adds the four things a production
automation needs and an ad-hoc script does not:

**Idempotency, defined precisely.** A step's key is the SHA-256 of its name, the run's input record, the keys of the
steps it depends on and :data:`PIPELINE_VERSION`. A run stores each step's artefact under that key. A second
``run_pipeline`` with the same inputs into the same folder therefore *recomputes nothing*: every step comes back
``cached``, the solver is not called again (each step's ``calls`` counter stays at what it was), and ``report.json``
and ``report.md`` are byte-identical — the same SHA-256 before and after. What is *not* in that identity is anything
that is not a function of the inputs: wall times, timestamps, cache hits and retries go to ``journal.jsonl`` and
``timings.json``, and the report says so instead of carrying them.

**Determinism.** The same inputs into a *fresh* folder reproduce the same design of experiments, the same numerical
results (the finite elements have no randomness, the DOE is seeded) and a byte-identical report; the dataset is
compared by content digest rather than by file bytes, because ``np.savez`` stamps a time into the zip container.

**Failures are recorded, not swallowed.** A step that raises is a record with its reason and its attempt count, the
run ends ``failed`` naming the step, and every step that depends on it is recorded ``skipped`` — so the report still
exists and says where the chain stopped. Only a :class:`TransientFailure` is retried, up to the step's own count.

**Human approval points.** A step with ``approval="approver"`` does not run until a role allowed to sign it has
approved: the run stops ``awaiting_approval``, keeps everything already computed, and resumes from the store when
:func:`approve` has been called. A refusal ends the run ``rejected``. A role that may not sign is refused by name.

    from pinneapple_industrial.automation import approve, default_inputs, plate_pipeline, run_pipeline

    run = run_pipeline(plate_pipeline(), default_inputs(), out="runs/automation")   # stops for approval
    approve(run.folder, "report", role="approver", user="head of engineering")
    run = run_pipeline(plate_pipeline(), default_inputs(), out="runs/automation")   # cached, finishes
    run.status, run.artifact("dataset")["digest"]

Labels: ``LABEL`` is ``"MVP"``, ``VALIDATED`` is ``False``. What the pipeline does not claim: the job it runs is the
heat-spreading base plate of :mod:`.acceleration` (a thin-plate idealisation with an idealised cooler), the CAD step
checks the parametric definition and the solid only when the optional ``cadquery`` extra is installed, and nothing
here is wired to the Engineering API, to cancellation of a remote job or to the Studio's result pages — those are
listed as remaining work in the issue.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

__all__ = [
    "LABEL", "VALIDATED", "PIPELINE_VERSION", "AUTOMATION_LIMITATIONS", "Role", "Context", "Step", "StepRecord",
    "Run", "Pipeline", "TransientFailure", "StepFailure", "run_pipeline", "approve", "refuse", "plate_pipeline",
    "default_inputs", "canon", "digest",
]

#: Maturity of every artefact this module produces (#1837 asks for the label on each one).
LABEL = "MVP"
#: ``False`` on purpose: the job this pipeline runs is not validated against a measurement or plant data.
VALIDATED = False
#: Bump when a step's meaning changes: it is part of every step's key, so old artefacts stop being reused.
PIPELINE_VERSION = "1"

AUTOMATION_LIMITATIONS: tuple[str, ...] = (
    "the job is the thin-plate conduction case of pinneapple_industrial.acceleration: an idealised cooler (four "
    "edges at one temperature, adiabatic faces), no contact resistance and no fin array",
    "the CAD step checks the template's parametric definition and its validity limits; without the optional cadquery "
    "extra no solid, STEP or STL is written and the solid checks are 'not run', which is said in the artefact",
    "the mesh step chooses the mesh from a grid-convergence study of one reference design, not of every design",
    "the model step reports what the families achieved on held-out designs; nothing here is validated against a "
    "measurement of a real part or against plant data",
    "no Engineering API job, remote cancellation or Studio result page is driven from here: the run, its progress, "
    "its cancellation and its approvals are local files in the run folder",
    "the pipeline is idempotent for the same inputs and the same PIPELINE_VERSION; changing a step's meaning without "
    "bumping that version would serve an artefact computed by the old one",
)


# --------------------------------------------------------------------------- roles, failures, context
class Role(NamedTuple):
    """Who is acting: ``viewer`` may look, ``engineer`` may start a run, ``approver`` may sign one."""

    name: str
    user: str = ""

    def __str__(self) -> str:
        return f"{self.name}:{self.user}".rstrip(":")


ENGINEER, APPROVER, VIEWER = Role("engineer"), Role("approver"), Role("viewer")


class TransientFailure(RuntimeError):
    """A failure worth retrying (a lock, a timeout): the run retries it up to the step's own count."""


class StepFailure(RuntimeError):
    """A failure that will not go away by running the same step again; recorded with this reason."""


@dataclass
class Context:
    """What a step is given: the inputs, the folder, the artefacts of the steps it depends on, and its hooks."""

    inputs: dict[str, Any]
    folder: str
    outputs: dict[str, Any]
    log: Callable[[str], None]
    should_cancel: Callable[[], bool]
    count: Callable[[], None]
    key: str = ""

    def cancelled(self) -> bool:
        """Poll the operator's cancellation, between expensive calls."""
        if self.should_cancel():
            raise TransientFailure("cancelled by the operator")
        return False


@dataclass(frozen=True)
class Step:
    """One step: a function of the context returning a JSON-serialisable artefact.

    ``approval`` names the role that must sign before the step runs; ``retries`` bounds the retries of a
    :class:`TransientFailure`; ``optional`` says a failure here is recorded and the run continues.
    """

    name: str
    fn: Callable[[Context], dict[str, Any]]
    requires: tuple[str, ...] = ()
    retries: int = 0
    approval: str = ""
    optional: bool = False
    description: str = ""


@dataclass
class StepRecord:
    """What happened to one step: the key, the attempts, the artefact or the reason it is not there."""

    name: str
    status: str                       # ok | cached | failed | skipped | awaiting_approval | rejected | cancelled
    key: str = ""
    attempts: int = 0
    reason: str = ""
    artifact: dict[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0
    calls: int = 0

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "cached")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "key": self.key, "attempts": self.attempts,
                "reason": self.reason, "artifact": self.artifact, "wall_s": self.wall_s, "calls": self.calls}


@dataclass
class Pipeline:
    """An ordered list of steps with unique names and dependencies that point backwards."""

    name: str
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        names = [s.name for s in self.steps]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate step names in {self.name!r}: {names}")
        seen: set[str] = set()
        for s in self.steps:
            missing = [r for r in s.requires if r not in seen]
            if missing:
                raise ValueError(f"step {s.name!r} requires {missing}, which are not earlier steps of {self.name!r}")
            seen.add(s.name)

    def step(self, name: str) -> Step:
        for s in self.steps:
            if s.name == name:
                return s
        raise KeyError(f"no step {name!r} in {self.name!r}; it has {[s.name for s in self.steps]}")

    @property
    def approvers(self) -> tuple[str, ...]:
        return tuple(sorted({s.approval for s in self.steps if s.approval}))


@dataclass
class Run:
    """The outcome: the status, one record per step, the reasons and the folder everything lives in."""

    pipeline: str
    status: str
    inputs: dict[str, Any]
    folder: str
    steps: list[StepRecord] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    label: str = LABEL
    validated: bool = VALIDATED
    limitations: tuple[str, ...] = AUTOMATION_LIMITATIONS

    def artifact(self, name: str) -> dict[str, Any]:
        for r in self.steps:
            if r.name == name:
                if not r.ok:
                    raise StepFailure(f"step {name!r} is {r.status}: {r.reason}")
                return r.artifact
        raise KeyError(name)

    def record(self, name: str) -> StepRecord:
        return next(r for r in self.steps if r.name == name)

    @property
    def completed(self) -> list[str]:
        return [r.name for r in self.steps if r.ok]

    def to_dict(self) -> dict[str, Any]:
        return {"pipeline": self.pipeline, "status": self.status, "inputs": self.inputs, "folder": self.folder,
                "label": self.label, "validated": self.validated, "limitations": list(self.limitations),
                "reasons": list(self.reasons), "steps": [r.to_dict() for r in self.steps]}

    def summary(self) -> str:
        width = max((len(r.name) for r in self.steps), default=8)
        lines = [f"pipeline {self.pipeline}: {self.status}  (label {self.label}, validated={self.validated})"]
        for r in self.steps:
            extra = f" [{r.reason}]" if r.reason else ""
            lines.append(f"  {r.name:<{width}}  {r.status:<17} attempts {r.attempts}  {r.wall_s:.2f} s{extra}")
        for reason in self.reasons:
            lines.append(f"  ! {reason}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- identity
def canon(value: Any) -> str:
    """The canonical JSON of a value: sorted keys, no spaces — the bytes a key is computed over."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_jsonable)


def digest(value: Any) -> str:
    return f"sha256:{hashlib.sha256(canon(value).encode()).hexdigest()}"


def _jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(_jsonable(v) for v in x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if hasattr(x, "item"):
        return x.item()
    if hasattr(x, "tolist"):
        return x.tolist()
    return str(x)


def _key(step: Step, inputs: Mapping[str, Any], upstream: Mapping[str, str]) -> str:
    return digest({"step": step.name, "version": PIPELINE_VERSION, "inputs": dict(inputs),
                   "requires": {k: upstream[k] for k in step.requires}})


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, sort_keys=False, default=_jsonable)
    os.replace(tmp, path)


def _read_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# --------------------------------------------------------------------------- approvals
def _approvals(folder: str) -> dict[str, Any]:
    return _read_json(os.path.join(folder, "approvals.json"), {}) or {}


def approve(folder: str, step: str, *, role: str | Role, user: str = "", note: str = "") -> dict[str, Any]:
    """Record that ``role``/``user`` signs ``step``; refuses a role that may not sign it.

    The approvals live in ``approvals.json`` next to the run, so a run stopped for approval survives a restart of the
    process, and a re-run does not have to ask again.
    """
    role = Role(role) if isinstance(role, str) else role
    if role.name != APPROVER.name and role.name != "engineer":
        raise PermissionError(f"role {role.name!r} may not approve a pipeline step; only 'engineer' or 'approver' can")
    record = {"step": step, "decision": "approved", "role": role.name, "user": user or role.user,
              "note": note}
    data = _approvals(folder)
    data[step] = record
    _write_json(os.path.join(folder, "approvals.json"), data)
    _journal(folder, {"event": "approve", **record})
    return record


def refuse(folder: str, step: str, *, role: str | Role, user: str = "", note: str = "") -> dict[str, Any]:
    """Record that a step was refused: the run will end ``rejected`` and say who refused it and why."""
    role = Role(role) if isinstance(role, str) else role
    record = {"step": step, "decision": "refused", "role": role.name, "user": user or role.user, "note": note}
    data = _approvals(folder)
    data[step] = record
    _write_json(os.path.join(folder, "approvals.json"), data)
    _journal(folder, {"event": "refuse", **record})
    return record


def _journal(folder: str, event: Mapping[str, Any]) -> None:
    path = os.path.join(folder, "journal.jsonl")
    os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **_jsonable(dict(event))},
                            sort_keys=False) + "\n")


# --------------------------------------------------------------------------- the runner
def run_pipeline(pipeline: Pipeline, inputs: Mapping[str, Any], *, out: str, actor: str | Role = ENGINEER,
                 should_cancel: Callable[[], bool] | None = None,
                 progress: Callable[[StepRecord], None] | None = None,
                 log: Callable[[str], None] | None = None) -> Run:
    """Run every step whose key is not already stored, stopping at the first failure or approval point.

    The returned :class:`Run` is also written to ``<out>/run.json``, so a later process (or a person) can read where
    the chain stopped without re-running it.
    """
    role = Role(actor) if isinstance(actor, str) else actor
    if role.name not in (ENGINEER.name, APPROVER.name):
        raise PermissionError(f"role {role.name!r} may not start a pipeline; 'engineer' or 'approver' can")
    log = log or (lambda _m: None)
    should_cancel = should_cancel or (lambda: False)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "artifacts"), exist_ok=True)
    inputs = dict(inputs)
    run = Run(pipeline=pipeline.name, status="running", inputs=inputs, folder=out)
    _journal(out, {"event": "run_start", "pipeline": pipeline.name, "actor": str(role), "inputs": inputs})

    approvals = _approvals(out)
    outputs: dict[str, Any] = {}
    keys: dict[str, str] = {}
    counted = [0]
    for step in pipeline.steps:
        record = StepRecord(name=step.name, status="skipped")
        run.steps.append(record)
        missing = [r for r in step.requires if r not in outputs]
        if missing:
            record.status, record.reason = "skipped", f"depends on {missing}, which did not complete"
            _journal(out, {"event": "skipped", "step": step.name, "reason": record.reason})
            continue
        if should_cancel():
            record.status, record.reason = "cancelled", "cancelled by the operator before this step"
            run.status = "cancelled"
            _journal(out, {"event": "cancelled", "step": step.name})
            break
        if step.approval:
            decision = approvals.get(step.name) or {}
            if decision.get("decision") == "refused":
                record.status = "rejected"
                record.reason = f"refused by {decision.get('role')}:{decision.get('user')}" + (
                    f" ({decision['note']})" if decision.get("note") else "")
                run.status, run.reasons[:] = "rejected", [f"{step.name}: {record.reason}"]
                _journal(out, {"event": "rejected", "step": step.name, "reason": record.reason})
                break
            if decision.get("decision") != "approved":
                record.status = "awaiting_approval"
                record.reason = f"needs approval by role {step.approval!r}"
                run.status = "awaiting_approval"
                run.reasons.append(f"{step.name}: {record.reason}")
                _journal(out, {"event": "awaiting_approval", "step": step.name, "role": step.approval})
                break
            if decision.get("role") not in (step.approval, APPROVER.name):
                record.status = "rejected"
                record.reason = (f"approval by role {decision.get('role')!r} is not a signature this pipeline "
                                 f"accepts (it needs {step.approval!r})")
                run.status, run.reasons[:] = "rejected", [f"{step.name}: {record.reason}"]
                _journal(out, {"event": "rejected", "step": step.name, "reason": record.reason})
                break

        record.key = _key(step, inputs, keys)
        keys[step.name] = record.key
        stored = _read_json(os.path.join(out, "artifacts", f"{record.key}.json"))
        if stored and stored.get("status") == "ok":
            record.status, record.artifact = "cached", stored["artifact"]
            outputs[step.name] = record.artifact
            _journal(out, {"event": "cached", "step": step.name, "key": record.key})
            if progress is not None:
                progress(record)
            continue

        counted[0] = 0
        ctx = Context(inputs=inputs, folder=out, outputs=outputs, log=log, should_cancel=should_cancel,
                      count=lambda: counted.__setitem__(0, counted[0] + 1), key=record.key)
        t0 = time.perf_counter()
        reason = ""
        for attempt in range(1, int(step.retries) + 2):
            record.attempts = attempt
            try:
                artifact = step.fn(ctx)
                record.status = "ok"
                record.artifact = dict(artifact or {})
                break
            except TransientFailure as exc:                      # only this one is worth running again
                reason = f"{type(exc).__name__}: {exc}"
                _journal(out, {"event": "retry", "step": step.name, "attempt": attempt, "reason": reason})
                if attempt > step.retries:
                    record.status, record.reason = "failed", reason
                    break
            except Exception as exc:                              # noqa: BLE001 - a failure is a record
                record.status, record.reason = "failed", f"{type(exc).__name__}: {exc}"
                break
        record.wall_s = float(time.perf_counter() - t0)
        record.calls = int(counted[0])
        if record.status == "ok":
            outputs[step.name] = record.artifact
            _write_json(os.path.join(out, "artifacts", f"{record.key}.json"),
                        {"step": step.name, "key": record.key, "status": "ok", "artifact": record.artifact})
            _journal(out, {"event": "ok", "step": step.name, "key": record.key, "attempts": record.attempts,
                           "wall_s": round(record.wall_s, 6)})
        else:
            run.reasons.append(f"{step.name}: {record.reason}")
            _journal(out, {"event": "failed", "step": step.name, "attempts": record.attempts,
                           "reason": record.reason})
            if not step.optional:
                run.status = "failed"
                if progress is not None:
                    progress(record)
                break
            record.status, record.reason = "failed (optional)", record.reason
        if progress is not None:
            progress(record)

    # a run that stopped early still has a record for every step: nothing is silently missing from the answer
    reached = {r.name for r in run.steps}
    for step in pipeline.steps:
        if step.name not in reached:
            run.steps.append(StepRecord(name=step.name, status="skipped",
                                        reason=f"not reached: the run stopped before it ({run.status})"))
    if run.status == "running":
        run.status = "done"
    _write_json(os.path.join(out, "run.json"), run.to_dict())
    timings = {"wall_s": {r.name: r.wall_s for r in run.steps}, "calls": {r.name: r.calls for r in run.steps},
               "note": "wall clock and call counts are not part of the reproducible identity: re-running the same "
                       "inputs reuses the stored artefacts and these numbers become zero"}
    _write_json(os.path.join(out, "timings.json"), timings)
    _journal(out, {"event": "run_end", "status": run.status})
    return run


# --------------------------------------------------------------------------- the real job
#: The heat-sink template of ``pinneapple_design.fitmesh``; the plate of the case is its base plate, meshed in its
#: own plane. The fin parameters are the template's defaults and are not design variables of this job.
def _geometry_inputs(design: Mapping[str, Any]) -> dict[str, float]:
    return {"base_length": float(design["base_length"]), "base_width": float(design["base_width"])}


def default_inputs() -> dict[str, Any]:
    """The inputs of the documented job: the case's own limits and the campaign size.

    Every number a step may depend on is here, so the identity of a run is this dictionary: the design space, the
    number of designs, the seed, the sheet tolerance of the convergence study and who may sign the report.
    """
    from . import acceleration

    case = acceleration.CASE
    return {"case": "plate_conduction", "bounds": {n: list(case.limits_of(n)) for n in case.names},
            "n_doe": 24, "seed": 0, "cells_per_axis": 48, "probes": case.probes,
            "holdout_conductivity_above": case.holdout_conductivity_above,
            "t_ambient_k": case.t_ambient_k, "limit_k": case.limit_k,
            "gci_tolerance": 0.01, "approval_role": "approver"}


def _case_of(inputs: Mapping[str, Any]):
    from .acceleration import PlateCase

    return PlateCase(t_ambient_k=float(inputs["t_ambient_k"]), limit_k=float(inputs["limit_k"]),
                     cells_per_axis=int(inputs["cells_per_axis"]), probes=int(inputs["probes"]),
                     # the bounds dict is written in the case's own variable order by default_inputs()
                     bounds=tuple((float(b[0]), float(b[1])) for b in inputs["bounds"].values()),
                     holdout_conductivity_above=float(inputs["holdout_conductivity_above"]))


def _step_contract(ctx: Context) -> dict[str, Any]:
    from .acceleration import case_contract

    return case_contract(_case_of(ctx.inputs))


def _step_cad(ctx: Context) -> dict[str, Any]:
    """The geometry end through the factory's own interface: the template's parameters, limits, volume and feature.

    The step checks that the **whole** box the campaign will sample stays inside the template's published validity
    limits before it builds the baseline (the centre of that box): a design outside them would be refused by the
    solver's ``check`` one by one, and it is cheaper and clearer to learn that at the geometry.
    """
    from pinneapple_autolab.factory.interfaces import REFUSED, TemplateGeometry

    case = _case_of(ctx.inputs)
    geometry = TemplateGeometry("heat_sink")
    published = geometry.describe()["parameters"]
    outside = []
    for name in case.names:
        if name not in published:
            continue
        lo, hi = case.limits_of(name)
        tlo, thi = published[name]["limits"]
        if lo < tlo or hi > thi:
            outside.append(f"{name} in [{lo:g}, {hi:g}] is outside the template's validity limits [{tlo:g}, {thi:g}]")
    if outside:
        raise StepFailure("the design box is not inside the geometry's validity limits: " + "; ".join(outside))

    baseline = {n: 0.5 * (case.limits_of(n)[0] + case.limits_of(n)[1]) for n in case.names}
    art = geometry.prepare(_geometry_inputs(baseline), os.path.join(ctx.folder, "cad"))
    out = {"template": geometry.key, "describe": geometry.describe(), "artifact": art.to_dict(),
           "status": art.status, "metrics": art.metrics, "baseline": baseline,
           "box_inside_template": True, "box_problems": []}
    if art.status == REFUSED:
        raise StepFailure(f"the geometry template refused the baseline design: {'; '.join(art.reasons) or art.note}")
    ctx.log(f"cad: {art.status}, min feature {art.metrics.get('min_feature_m')} m, box inside the template")
    return out


def _step_mesh(ctx: Context) -> dict[str, Any]:
    """The mesh a grid-convergence study of one reference design allows, through the study's own ``choose_mesh``.

    The chosen mesh is what the campaign runs on: the step exists so that the mesh is a decision with a number
    attached (the error it leaves against the extrapolated value) rather than a number someone liked.
    """
    from pinneapple_autolab.study.mesh_study import choose_mesh

    from .acceleration import verify_reference

    case = _case_of(ctx.inputs)
    cells = int(ctx.inputs["cells_per_axis"])
    levels = tuple(2 * int(round(cells * f / 3.0 / 2.0)) for f in (1, 2, 3))
    ctx.count()
    study = verify_reference(case, levels=levels)
    gci = study["gci"]
    tol = float(ctx.inputs["gci_tolerance"])
    if gci.get("extrapolated") is not None:
        choice = choose_mesh({"meshes": study["mesh"], "peak_rise": gci}, "peak_rise", tol)
        per_axis = {row["name"]: row["n"] for row in study["mesh"]}.get(choice["mesh"], cells)
    else:                                  # not in the asymptotic range: the closed form is the yardstick
        errs = [(row["n"], abs(row["values"]["peak_rise"] - study["series_peak_rise_k"])
                 / study["series_peak_rise_k"]) for row in study["mesh"]]
        ok = [(n, e) for n, e in errs if e <= tol]
        per_axis = ok[0][0] if ok else cells
        choice = {"mesh": f"n{per_axis}", "error": dict(errs)[per_axis],
                  "basis": "the closed form (the family is not in the asymptotic range)", "tol": tol,
                  "cells": next(r["cells"] for r in study["mesh"] if r["n"] == per_axis)}
    ctx.log(f"mesh: {choice['mesh']} ({per_axis} cells along the longer side, error {choice['error']:.2e} "
            f"against {choice['basis']})")
    return {"levels": study["mesh"], "gci": gci, "choice": choice, "cells_per_axis": int(per_axis),
            "reference": {k: study[k] for k in ("rel_l2", "peak_error_rel", "fem_peak_rise_k",
                                               "series_peak_rise_k", "residual")}}


class _Counted:
    """A simulator wrapper that counts the evaluations it was asked for: the evidence for "the solver did not run
    again" is that this counter is zero on a cached run, not that the folder looks the same."""

    def __init__(self, inner: Any, ctx: Context):
        self.inner, self.ctx = inner, ctx

    def check(self, params):
        return self.inner.check(params)

    def run(self, params, workdir=""):
        self.ctx.count()
        self.ctx.cancelled()
        return self.inner.run(params, workdir)

    def field_points(self, params):
        return self.inner.field_points(params)

    def info(self):
        return self.inner.info()

    @property
    def name(self) -> str:
        return getattr(self.inner, "name", "simulator")

    @property
    def outputs(self):
        return getattr(self.inner, "outputs", ())

    @property
    def field_names(self):
        return getattr(self.inner, "field_names", ())


def _step_solve(ctx: Context) -> dict[str, Any]:
    """The design of experiments, measured: every design run by the simulator and recorded with its cost."""
    from pinneapple_autolab.study import campaign

    from .acceleration import ConductionPlateSimulator, design_space

    case = _case_of({**ctx.inputs, "cells_per_axis": int(ctx.outputs["mesh"]["cells_per_axis"])})
    plan = campaign.plan_doe(design_space(case), int(ctx.inputs["n_doe"]), "maximin", seed=int(ctx.inputs["seed"]))
    folder = os.path.join(ctx.folder, "campaign", ctx.key)      # keyed by the step: a stale campaign is never reused
    ctx.cancelled()
    records = campaign.run_campaign(_Counted(ConductionPlateSimulator(case), ctx), plan["cases"], folder,
                                    purpose="solve", reason="plate conduction, design of experiments",
                                    log=lambda m: ctx.log(m))
    failed = [r for r in records if not r.ok]
    rows = [{"id": r.id, "params": {k: float(v) for k, v in r.params.items()},
             "outputs": {k: float(v) for k, v in r.outputs.items()},
             "cost_s": round(float(r.cost_s), 6), "ok": bool(r.ok), "message": r.message} for r in records]
    out = {"n": len(records), "n_ok": len(records) - len(failed), "cells_per_axis": int(case.cells_per_axis),
           "designs": rows,
           "failed": [{"id": r.id, "reason": r.message} for r in failed],
           "coverage": plan["coverage"], "seed": int(ctx.inputs["seed"]), "method": plan["method"],
           "folder": os.path.relpath(folder, ctx.folder)}
    if len(records) - len(failed) < 6:
        raise StepFailure(f"{len(failed)} of {len(records)} designs failed; the dataset would not be learnable "
                          f"({'; '.join(r.message for r in failed)[:300]})")
    return out


def _step_dataset(ctx: Context) -> dict[str, Any]:
    """The campaign as a dataset with a leakage-safe split, written by the study's own writer."""
    from pinneapple_autolab.study import campaign
    from pinneapple_autolab.study import dataset as dataset_mod

    from .acceleration import FIELD, INPUTS, OUTPUTS, SCALARS

    case = _case_of(ctx.inputs)
    solve = ctx.outputs["solve"]
    records = campaign.load_records(os.path.join(ctx.folder, solve["folder"]))
    names = list(case.names)
    ds = dataset_mod.build_dataset(
        records, names, list(SCALARS), field_names=(FIELD,),
        units={q.name: q.unit for q in INPUTS} | {q.name: q.unit for q in OUTPUTS},
        bounds={n: case.limits_of(n) for n in names},
        provenance={"app": "pinneapple_industrial.automation", "study_id": f"plate-{PIPELINE_VERSION}",
                    "source": "pinneapple_physics.solving fem", "holdout_rule":
                        f"conductivity > {case.holdout_conductivity_above:g} W/(m K)",
                    "notes": f"design of experiments: maximin, n={solve['n_ok']}, seed={solve['seed']}"})
    ds = ds.with_split(dataset_mod.region_split(
        ds, holdout=lambda X: X[:, names.index("conductivity")] > case.holdout_conductivity_above,
        val=0.2, test=0.2, seed=int(ctx.inputs["seed"])))
    stem = os.path.join(ctx.folder, "dataset", "plate")
    spec = ds.save(stem, name="plate_conduction_automation")
    content = hashlib.sha256()
    content.update(canon({"ids": list(ds.ids), "split": ds.split, "inputs": list(ds.inputs),
                          "outputs": list(ds.outputs)}).encode())
    for a in (ds.X, ds.Y, *ds.fields.values()):
        content.update(a.tobytes())
    return {"spec": os.path.relpath(spec, ctx.folder), "n_rows": len(ds), "split": {k: list(v) for k, v in
                                                                                   ds.split.items()},
            "digest": f"sha256:{content.hexdigest()}", "columns": {"inputs": list(ds.inputs),
                                                                   "outputs": list(ds.outputs), "field": FIELD}}


def _finite(value: Any) -> float | None:
    """A measured number, or ``None`` when it does not exist: a report never carries a NaN pretending to be one."""
    if value is None:
        return None
    value = float(value)
    return value if value == value and value not in (float("inf"), float("-inf")) else None


def _step_model(ctx: Context) -> dict[str, Any]:
    """The families compared on the split, with their conformal intervals, through the study's own benchmark."""
    from pinneapple_autolab.study.benchmark import benchmark
    from pinneapple_autolab.study.dataset import StudyDataset

    from .acceleration import SCALARS

    ds = StudyDataset.load(os.path.join(ctx.folder, "dataset", "plate"))
    ctx.count()
    board = benchmark(ds, SCALARS, None, k=4, seed=int(ctx.inputs["seed"]), log=lambda m: ctx.log(m))
    selection = board.select()
    table = []
    for key, row in board.rows.items():
        target, family = key.split("/", 1)
        test = row.get("test") or {}
        table.append({"target": target, "family": family,
                      "cv_rel_rmse": _finite(row.get("cv_rel_rmse")), "q": _finite(row.get("q")),
                      "test_rel_rmse": _finite(test.get("rel_rmse")), "test_r2": _finite(test.get("r2")),
                      "test_coverage90": _finite(test.get("coverage90_conformal")),
                      "test_half_width90": _finite(test.get("half_width90"))})
    return {"selection": selection, "families": table, "protocol": board.protocol,
            "n_train": int(len(ds.idx("train")) + len(ds.idx("val"))), "n_test": int(len(ds.idx("test")))}


def _step_report(ctx: Context) -> dict[str, Any]:
    """The report: every artefact's numbers, the labels, the limitations and who signed it — no wall clock in it."""
    from .acceleration import FIELD

    case = _case_of(ctx.inputs)
    contract = ctx.outputs["contract"]
    cad = ctx.outputs["cad"]
    mesh = ctx.outputs["mesh"]
    solve = ctx.outputs["solve"]
    data = ctx.outputs["dataset"]
    model = ctx.outputs["model"]
    approvals = _approvals(ctx.folder)
    signature = approvals.get("report", {})
    peaks = [d["outputs"]["peak_rise"] for d in solve["designs"] if d["ok"]]
    chosen = {t: f for t, f in model["selection"]["choice"].items() if f}
    body = {
        "label": LABEL, "validated": VALIDATED, "pipeline_version": PIPELINE_VERSION,
        "job": "plate conduction, design to model",
        "contract": contract,
        "geometry": {"template": cad["template"], "status": cad["status"], "metrics": cad["metrics"],
                     "checks": cad["artifact"]["checks"], "note": cad["artifact"]["note"]},
        # the levels carry their measured wall time in the artefact; the report is the part that must be
        # reproducible, so the timing is left out of it and stays in timings.json and the journal
        "mesh": {"choice": mesh["choice"],
                 "levels": [{k: v for k, v in row.items() if k != "cost_s"} for row in mesh["levels"]],
                 "gci": mesh["gci"], "reference": mesh["reference"]},
        "campaign": {"n": solve["n"], "n_ok": solve["n_ok"], "failed": solve["failed"],
                     "coverage": solve["coverage"], "seed": solve["seed"], "method": solve["method"],
                     "peak_rise_k": {"min": min(peaks), "max": max(peaks), "median": float(
                         sorted(peaks)[len(peaks) // 2])}},
        "dataset": {"digest": data["digest"], "n_rows": data["n_rows"],
                    "split": {k: len(v) for k, v in data["split"].items()}, "spec": data["spec"]},
        "model": {"selection": chosen, "reason": model["selection"]["reasons"],
                  "families": model["families"], "n_train": model["n_train"], "n_test": model["n_test"]},
        "approval": {"step": "report", "role": signature.get("role", ""), "user": signature.get("user", ""),
                     "note": signature.get("note", "")},
        "limitations": list(AUTOMATION_LIMITATIONS),
        "field": FIELD, "limit_k": float(case.limit_k),
    }
    body["digest"] = digest({k: v for k, v in body.items() if k != "digest"})
    _write_json(os.path.join(ctx.folder, "report.json"), body)
    with open(os.path.join(ctx.folder, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(_markdown(body))
    return {"path": "report.json", "markdown": "report.md", "digest": body["digest"],
            "signed_by": f"{signature.get('role', '')}:{signature.get('user', '')}".rstrip(":")}


def _fmt(value: Any, spec: str) -> str:
    return "not measured" if value is None else format(float(value), spec)


def _markdown(body: Mapping[str, Any]) -> str:
    """The same facts as the JSON, for a person. Deterministic: no time, no host, no paths that move."""
    g, m, c, d, mo = body["geometry"], body["mesh"], body["campaign"], body["dataset"], body["model"]
    lines = [f"# Engineering automation report — {body['job']}", "",
             f"**Label `{body['label']}`, validated against a measurement or plant data: `{body['validated']}`.** "
             f"Signed by {body['approval']['role'] or 'nobody'}"
             + (f" ({body['approval']['user']})" if body["approval"]["user"] else "") + ".", "",
             "## 1. Contract", "",
             f"* {body['contract']['problem']}",
             f"* `{body['contract']['governing_equation']}`",
             f"* solver: `{body['contract']['solver']}`",
             "", "## 2. Geometry", "",
             f"* template `{g['template']}`, status **{g['status']}**: {g['note'] or 'the solid was built'}",
             f"* exact volume {g['metrics'].get('volume_m3_exact')} m3, smallest feature "
             f"{g['metrics'].get('min_feature_m')} m",
             "", "| check | status | reason |", "|---|---|---|"]
    for check in g["checks"]:
        lines.append(f"| {check['name']} | {check['status']} | {check.get('reason') or ''} |")
    lines += ["", "## 3. Mesh", "",
              f"* chosen: **{m['choice']['mesh']}** — error {m['choice']['error']:.2e} against "
              f"{m['choice']['basis']}, tolerance {m['choice']['tol']:g}",
              f"* observed order p = {m['gci'].get('p')}, fine-grid GCI {m['gci'].get('gci_fine')}",
              "", "| mesh | cells | peak rise (K) |", "|---|---|---|"]
    for level in m["levels"]:
        lines.append(f"| {level['name']} | {level['cells']} | {level['values']['peak_rise']:.6g} |")
    lines += ["", "## 4. Campaign", "",
              f"* {c['n_ok']} of {c['n']} designs ran (maximin DOE, seed {c['seed']}); "
              f"peak rise {c['peak_rise_k']['min']:.3f} to {c['peak_rise_k']['max']:.3f} K",
              f"* failures: {c['failed'] or 'none'}",
              "", "## 5. Dataset", "",
              f"* `{d['spec']}`, {d['n_rows']} rows, digest `{d['digest']}`",
              "* split: " + ", ".join(f"{k} {v}" for k, v in d["split"].items()),
              "", "## 6. Model", "",
              "* selected: " + ", ".join(f"{t} = {f}" for t, f in mo["selection"].items()),
              "", "| target | family | CV rel RMSE | test rel RMSE | R2 | 90 % coverage | half width |",
              "|---|---|---|---|---|---|---|"]
    for row in mo["families"]:
        lines.append(f"| {row['target']} | {row['family']} | {_fmt(row['cv_rel_rmse'], '.4f')} | "
                     f"{_fmt(row['test_rel_rmse'], '.4f')} | {_fmt(row['test_r2'], '.4f')} | "
                     f"{_fmt(row['test_coverage90'], '.2f')} | {_fmt(row['test_half_width90'], '.3f')} |")
    lines += ["", "## 7. Limitations", ""]
    lines += [f"* {x}" for x in body["limitations"]]
    lines += ["", f"Report digest `{body['digest']}`."]
    return "\n".join(lines) + "\n"


def plate_pipeline() -> Pipeline:
    """The documented job: contract -> CAD -> mesh -> solve -> dataset -> model -> (approval) -> report."""
    return Pipeline("plate-conduction", (
        Step("contract", _step_contract, description="the typed SI contract of the case"),
        Step("cad", _step_cad, requires=("contract",), description="the geometry template, checked"),
        Step("mesh", _step_mesh, requires=("cad",), description="the mesh a grid-convergence study allows"),
        Step("solve", _step_solve, requires=("mesh",), retries=1,
             description="the design of experiments, run and measured; a transient failure is retried once"),
        Step("dataset", _step_dataset, requires=("solve",), description="the campaign as a dataset, split"),
        Step("model", _step_model, requires=("dataset",), description="the families compared on held-out designs"),
        Step("report", _step_report, requires=("model",), approval="approver",
             description="the signed report, written only after a human approved it"),
    ))


# --------------------------------------------------------------------------- the documented run
def main(argv: list[str] | None = None) -> int:
    """``python -m pinneapple_industrial.automation --out runs/automation [--approve]``."""
    import argparse

    ap = argparse.ArgumentParser(description="run the CAD-to-report automation pipeline (#1837)")
    ap.add_argument("--out", default="runs/automation", help="the run folder: artefacts, journal, approvals")
    ap.add_argument("--n-doe", type=int, default=default_inputs()["n_doe"])
    ap.add_argument("--cells", type=int, default=default_inputs()["cells_per_axis"])
    ap.add_argument("--approve", action="store_true", help="sign the report step and finish the run")
    ap.add_argument("--user", default="head of engineering")
    args = ap.parse_args(argv)
    inputs = {**default_inputs(), "n_doe": args.n_doe, "cells_per_axis": args.cells}
    if args.approve:
        approve(args.out, "report", role=APPROVER, user=args.user, note="reviewed the campaign and the model")
    run = run_pipeline(plate_pipeline(), inputs, out=args.out, log=print)
    print(run.summary())
    if run.status == "awaiting_approval":
        print(f"\napprove with: python -m pinneapple_industrial.automation --out {args.out} --approve")
    return 0 if run.status in ("done", "awaiting_approval") else 1


if __name__ == "__main__":
    raise SystemExit(main())
