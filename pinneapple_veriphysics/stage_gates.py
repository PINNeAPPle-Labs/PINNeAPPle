"""Which pipeline stage has a gate, which does not, and what the words mean.

The program asks VeriPhysics to cover eleven stages — geometry, mesh, problem, solver, dataset,
surrogate, inverse, uncertainty, multiphysics, twin, deployment. Before this module nothing said
which of those a user could actually reach: the gates existed as separate modules
(``surrogate_gates``, ``uncertainty_gate``, ``mesh_views``) and a reader had to find them by
guessing at file names, while three of the eleven had no gate at all and nobody had written that down.

So this is an inventory, and it is deliberately a *declared* one: each stage either names a callable
that exists in this checkout — resolved by a test, so the table cannot drift — or states in a
sentence why it has none. A stage with no gate is not a defect in this table; it is a fact the table
exists to make visible, and the phases that would close each one are named.

The verdict vocabulary is the other half. The program asks for PASS, REJECT, INCOMPLETE, NOT RUN and
ERROR; what the library actually uses is:

``"validated"``
    every mandatory check ran and passed, an independent reference is recorded, and a person signed
    the decision for the declared use.
``"review required"``
    the evidence is complete and something needs a human judgement call.
``"failed"``
    a technical criterion was not met — and a reviewer cannot overwrite it.
``"unvalidated"``
    the evidence required by the declared use is absent: no check ran, no independent reference, or a
    **critical check that did not run**.

``"unvalidated"`` is where NOT RUN and INCOMPLETE both land, and the reason string says which. There
is no separate ERROR state: a check that raised is recorded as ``passed=None`` (it did not run) with
the exception in its message, because a crashed check is not evidence either way. Mapping it to a
distinct ERROR would let a caller treat it as a fourth kind of evidence, and it is not one.

    from pinneapple_veriphysics.stage_gates import coverage, resolve

    for row in coverage():
        print(row["stage"], row["gate"] or f"no gate: {row['reason']}")
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

#: The statuses ``ValidationCase.assess`` can return, and what each one licenses.
VERDICTS: dict[str, str] = {
    "validated": "every mandatory check ran and passed, an independent reference is recorded, and a "
                 "person approved the declared use",
    "review required": "the evidence is complete and a human judgement is outstanding",
    "failed": "a technical criterion was not met; a reviewer cannot override it",
    "unvalidated": "the evidence the declared use requires is absent -- including a critical check "
                   "that did not run",
}

#: How the program's five words map onto the four the library uses. ``None`` means the word has no
#: separate state, and the sentence says where it lands.
PROGRAM_VOCABULARY: dict[str, str | None] = {
    "PASS": "validated",
    "REJECT": "failed",
    "INCOMPLETE": "unvalidated (a required check or reference has no record)",
    "NOT RUN": "unvalidated (a critical check has passed=None)",
    "ERROR": None,  # a check that raised is passed=None too: not a fourth kind of evidence
}


@dataclass(frozen=True)
class StageGate:
    """One stage of the pipeline, and how it is gated today."""

    stage: str
    entry: str = ""          # "module:attribute", empty when there is no gate
    covers: str = ""
    reason: str = ""         # why there is no gate, when there is none
    closes_in: str = ""      # the phase that would build one

    @property
    def has_gate(self) -> bool:
        return bool(self.entry)


#: The eleven stages the program names. ``entry`` is ``module:attribute`` and is resolved by
#: :func:`resolve`; nothing here is a promise that the gate is complete, only that it exists and what
#: it covers.
STAGES: tuple[StageGate, ...] = (
    StageGate(
        stage="geometry",
        entry="pinneapple_design.drawing_checks:check_step",
        covers="the shape that comes out is the shape that went in: volume, area, face count and bounding box "
               "against a reference, and the dimensions of the drawing measured independently of whoever wrote "
               "the file (closing phase 03)",
    ),
    StageGate(
        stage="mesh",
        entry="pinneapple_veriphysics.mesh_views:mesh_views",
        covers="the view a mesh and its fields take in a verdict: what is shown, at which resolution",
    ),
    StageGate(
        stage="problem",
        entry="pinneapple_physics.pde_environment.consistency:check",
        covers="the specification contradicting itself before anything runs (phase 05)",
    ),
    StageGate(
        stage="solver",
        entry="pinneapple_analysis.trust.field_card:trust_card",
        covers="a solved field against its PDE, its boundary conditions, conservation and a reference, "
               "with an APPROVED / REVIEW / REJECT decision",
    ),
    StageGate(
        stage="dataset",
        entry="pinneapple_data.schema:run_gates",
        covers="units, node/cell location, licence and the SHA-256 of every input of a data bundle",
    ),
    StageGate(
        stage="surrogate",
        entry="pinneapple_veriphysics.surrogate_gates:run_surrogate_gates",
        covers="accuracy against a reference, the declared boundary condition and the governing-equation "
               "residual of a surrogate prediction",
    ),
    StageGate(
        stage="inverse",
        entry="pinneapple_analysis.inverse_problems.contracts:identifiability_study",
        covers="the Fisher rank against the parameter count, one PASS/FAIL per parameter, and the profile "
               "likelihood, as the check records an approval is decided on (closing phase 23)",
    ),
    StageGate(
        stage="uncertainty",
        entry="pinneapple_veriphysics.uncertainty_gate:gate_from_assessment",
        covers="turning an assessment into the uncertainty gate a caller checks against",
    ),
    StageGate(
        stage="multiphysics",
        entry="pinneapple_simulation.multiphysics.components:System",
        covers="whether the composed system is wired, ordered and conserving before it runs: a cycle, a port "
               "that does not match and a component without evidence are refused by check(), order() and "
               "validated() (closing phase 33)",
    ),
    StageGate(
        stage="twin",
        entry="pinneapple_systems.digital_twin.api:Twin",
        covers="whether the composition is still verified: validate() puts the operating point against the "
               "envelope the package was calibrated for, and capabilities() says which half is missing when a "
               "twin claims a simulation it does not have (closing phase 25)",
    ),
    StageGate(
        stage="deployment",
        entry="pinneapple_analysis.validation.validate:pp_validate",
        covers="a model validated at a credibility level, with a pass / warn / fail decision to deploy on",
    ),
)


def resolve(entry: str) -> Any:
    """The callable a ``module:attribute`` entry names. Raises rather than returning ``None``."""
    if ":" not in entry:
        raise ValueError(f"an entry is 'module:attribute', got {entry!r}")
    module_name, attribute = entry.split(":", 1)
    module = importlib.import_module(module_name)
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise AttributeError(f"{module_name} has no attribute {attribute!r}") from exc


def coverage() -> list[dict[str, str]]:
    """One row per stage: the gate and what it covers, or the reason there is none."""
    return [
        {
            "stage": gate.stage,
            "gate": gate.entry,
            "covers": gate.covers,
            "reason": gate.reason,
            "closes_in": gate.closes_in,
        }
        for gate in STAGES
    ]


def ungated() -> list[str]:
    """The stages nothing gates today. Not an error — the number this table exists to show."""
    return [gate.stage for gate in STAGES if not gate.has_gate]
