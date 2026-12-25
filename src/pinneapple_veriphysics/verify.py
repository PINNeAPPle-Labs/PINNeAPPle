"""``verify(stage, artifact)``: one door the VeriPhysics is consulted through, at every stage of the pipeline.

Why this exists
---------------
The package had 51 modules and real checks -- conservation, boundary, residual, an accuracy gate, a sealed ledger, an
attestation -- and the campaign used exactly one of them: ``lpm_stages/gates.py`` at the end of training. Everything
else (the ledger, the dossier, ``validation_case``, the attestation) never appeared in the pipeline, and the two gate
tables that did exist disagreed: ``lpm_stages/trust.py`` reported conservation, boundary and residual as "not
applicable" unless a family declared ``identity_checks`` -- which none of the seventy does -- while ``gates.py`` ran
them for the twelve families that declare the hooks. Two answers to one question is worse than one answer.

This module is the single entry point the campaign asked for. Five stages, one signature, one report type:

======================  ==============================================================================
``data``                the bundle is intact and its units parse -- before anything reads it
``geometry``            the discretisation is coherent -- before a case is written from it
``training``            the split applies to this data and the model carries its normalizer
``evaluation``          the card's gates, as the card recorded them (not recomputed, not reinterpreted)
``publication``         the licence permits the declared use, and the evidence is sealed
======================  ==============================================================================

What it is not
--------------
Not a second implementation of the checks: every stage delegates to the code that already decides (the bundle's own
``verify``, the split artifact's ``check``, the card's gate table, ``spdx_problem``). What the facade adds is that a
stage cannot be skipped by accident and that "not run" is a status, never a pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["Report", "Check", "STAGES", "verify", "verify_all", "UnknownStage"]

STAGES = ("data", "geometry", "training", "evaluation", "publication")


class UnknownStage(KeyError):
    """A stage name that is not one of :data:`STAGES` -- named, so a typo fails loudly instead of verifying nothing."""


@dataclass
class Check:
    """One check: what it looked at, what it decided, and -- when it did not run -- why."""

    check_id: str
    status: str                 # "passed" | "failed" | "not run" | "not applicable"
    value: Any = None
    tolerance: Any = None
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass
class Report:
    """The outcome of one stage: ``ok`` is false when any check failed or could not run."""

    stage: str
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Every check passed, or declared that there is nothing of its kind to check.

        ``not applicable`` is a family saying "this physics does not exist here" -- it is neutral, and it is still
        printed. ``not run`` is the pipeline's own failure: a check that should have run and did not, which the campaign
        refuses to call a pass. The two are kept apart because collapsing them is how "not applicable" became a quiet
        pass in the first place."""
        return bool(self.checks) and all(check.status in ("passed", "not applicable") for check in self.checks)

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if check.status == "failed"]

    @property
    def not_run(self) -> list[Check]:
        return [check for check in self.checks if check.status in ("not run", "not applicable")]

    def require(self) -> Report:
        """The report, if the stage passed -- a pipeline calls this to fail closed."""
        if not self.ok:
            reasons = "; ".join(f"{c.check_id}: {c.status} ({c.detail})" for c in self.failed or self.not_run)
            raise ValueError(f"verification of the {self.stage} stage did not pass -- {reasons}")
        return self

    def remediation(self, *, context=None, budget=None):
        """Explain this stage without changing require() or ok."""
        from .remediation import advise
        return advise(self, context=context, budget=budget)

    def to_dict(self, *, include_remediation: bool = False) -> dict[str, Any]:
        result = {"stage": self.stage, "ok": self.ok,
                "checks": [{"check": c.check_id, "status": c.status, "value": c.value, "tolerance": c.tolerance,
                            "detail": c.detail} for c in self.checks]}
        if include_remediation:
            result["remediation"] = self.remediation().to_dict()
        return result


def verify(stage: str, artifact: Any, **kwargs: Any) -> Report:
    """Verify ``artifact`` at ``stage``; an unknown stage raises :class:`UnknownStage`."""
    if stage not in STAGES:
        raise UnknownStage(f"no stage '{stage}'; the stages are {', '.join(STAGES)}")
    return _STAGES[stage](artifact, **kwargs)


def verify_all(artifacts: dict[str, Any], **kwargs: Any) -> dict[str, Report]:
    """Verify one artifact per stage, so a pipeline can ask for all five in one call."""
    return {stage: verify(stage, artifact, **kwargs) for stage, artifact in artifacts.items()}


# ── the five stages ─────────────────────────────────────────────────────────────────────────────────────────
def _data(artifact: Any, **_: Any) -> Report:
    """A :class:`PhysicsDataBundle`: its digest, its shapes and the units on every axis and field."""
    report = Report("data")
    integrity = artifact.verify()
    report.checks.append(Check("integrity", "passed" if integrity["ok"] else "failed",
                               detail="; ".join(integrity["problems"]) or "digest and every array reference agree"))
    bad_units = []
    for axis in artifact.manifest.mesh.axes:
        bad_units.extend(f"axis {axis.name}: {axis.unit}" for _ in [0] if not _unit(axis.unit))
    for variable in artifact.manifest.fields.variables:
        if not _unit(variable.unit):
            bad_units.append(f"field {variable.name}: {variable.unit}")
    report.checks.append(Check("units", "passed" if not bad_units else "failed",
                               detail="; ".join(bad_units) or "every axis and field declares a unit that parses"))
    return report


def _unit(text: str) -> bool:
    from pinneapple_data.physical_units import try_parse_unit
    try:
        return try_parse_unit(text) is not None
    except Exception:                                            # an unparseable unit is the failure, not a crash
        return False


def _geometry(artifact: Any, **_: Any) -> Report:
    """A bundle's mesh, or a mesh: the discretisation has to be coherent before a case is written from it."""
    report = Report("geometry")
    manifest = getattr(artifact, "manifest", artifact)
    mesh = manifest.mesh
    report.checks.append(Check("kind", "passed" if mesh.kind in {"grid", "unstructured", "point-cloud", "none"}
                               else "failed", value=mesh.kind, detail="one of the four kinds the schema defines"))
    needs_nodes = mesh.kind in {"unstructured", "point-cloud"}
    report.checks.append(Check("nodes", "passed" if (mesh.nodes is not None or not needs_nodes) else "failed",
                               detail="a cloud or an unstructured mesh carries its points"))
    if mesh.kind == "grid":
        empty = [a.name for a in mesh.axes if a.data is None]
        report.checks.append(Check("axes", "passed" if not empty else "failed",
                                   detail="; ".join(f"axis {name} has no coordinates" for name in empty)
                                   or "every axis of the grid has its coordinates"))
    else:
        report.checks.append(Check("axes", "not applicable", detail=f"a {mesh.kind} bundle has no structured axes"))
    return report


def _training(artifact: Any, *, checkpoint: Any = None, **_: Any) -> Report:
    """A :class:`SplitArtifact` (and optionally a checkpoint): the split applies, and the model carries its normalizer."""
    report = Report("training")
    split = artifact
    report.checks.append(Check("split", "passed", value=split.method,
                               detail=f"{split.n} rows, seed {split.seed}, digest {split.digest[:12] or 'unrecorded'}"))
    try:
        split.check()
    except Exception as exc:
        report.checks[-1] = Check("split", "failed", value=split.method, detail=str(exc))
    report.checks.append(Check("normalization",
                               "passed" if split.normalization.stats else "not run",
                               detail=(f"fitted on the {split.normalization.fitted_on} rows"
                                       if split.normalization.stats else "the split carries no normalizer")))
    if checkpoint is not None:
        normalizers = getattr(checkpoint, "normalizers", None)
        report.checks.append(Check("checkpoint_normalization", "passed" if normalizers else "not run",
                                   detail=("the checkpoint carries the preprocessing state" if normalizers else
                                           "the checkpoint has no normalizer: a reloaded model normalizes differently")))
    return report


def _evaluation(artifact: Any, **_: Any) -> Report:
    """A card: its gate table, as recorded -- not recomputed here, and "not run" is not a pass."""
    report = Report("evaluation")
    gates = artifact.get("gates") if isinstance(artifact, dict) else None
    if gates is None:
        evidence = (artifact.get("evidence") or {}) if isinstance(artifact, dict) else {}
        gates = evidence.get("gates") if isinstance(evidence, dict) else None
    if not gates:
        report.checks.append(Check("gates", "not run", detail="the card records no gate table"))
        return report
    rows = gates.values() if isinstance(gates, dict) else gates
    for row in rows:
        report.checks.append(Check(str(row.get("check", row.get("check_id", "gate"))),
                                   str(row.get("status", "not run")), value=row.get("value"),
                                   tolerance=row.get("tolerance"), detail=str(row.get("detail", ""))))
    return report


def _publication(artifact: Any, *, usage: str = "internal-benchmark", **_: Any) -> Report:
    """A card (or a licence block): the licence permits the declared use, and the evidence is sealed."""
    from pinneapple_data.dataindex import spdx_problem

    report = Report("publication")
    block = artifact.get("licence") if isinstance(artifact, dict) else None
    licence = (block or {}).get("data", "") if isinstance(block, dict) else str(block or "")
    declared = (block or {}).get("usage", usage) if isinstance(block, dict) else usage
    problem = spdx_problem(licence)
    report.checks.append(Check("licence", "passed" if problem is None else "failed", value=licence,
                               detail=problem or "an identifier this library recognises"))
    non_commercial = licence.lower().startswith(("cc-by-nc", "cc-by-nc-sa", "cc-by-nd-nc"))
    report.checks.append(Check("usage", "passed" if not (non_commercial and declared == "client-delivery") else "failed",
                               value=declared,
                               detail=("non-commercial data cannot underwrite a commercial model" if non_commercial
                                       else "no restriction the card contradicts")))
    ledger = (artifact.get("evidence") or {}).get("ledger") if isinstance(artifact, dict) else None
    report.checks.append(Check("ledger", "passed" if ledger else "not run", value=ledger,
                               detail="the evidence is sealed by its digest" if ledger else
                               "no ledger digest on the card: the evidence can be edited after the fact"))
    return report


_STAGES = {"data": _data, "geometry": _geometry, "training": _training, "evaluation": _evaluation,
           "publication": _publication}
