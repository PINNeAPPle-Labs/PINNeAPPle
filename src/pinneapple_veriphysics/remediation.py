"""Deterministic VeriPhysics remediation, never a replacement verdict.

Consumes the existing check and finding records; the measured status remains
authoritative. Recommendations are reviewable experiments, not predictions
of acceptance. Nothing trains, executes a solver, changes a tolerance, or
spends resources. No LLM or external service required.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .findings import RULES

__all__ = [
    "RemediationBudget",
    "RemediationContext",
    "RemediationReport",
    "advise",
    "context_from_lpm_card",
]
SCHEMA = "pinneapple.veriphysics.remediation/1"
DISCLAIMER = (
    "Advisory only. Original gate status, threshold, evidence and acceptance criteria remain unchanged. "
    "Pilot counts are bounded experiment proposals, not estimates of the samples or epochs required to pass. "
    "Never tune on locked test cases; predeclare a new independent test for a revised model."
)

# Explicitly fail closed for application scopes for which technical improvement
# advice is inappropriate. Unknown domains receive generic evidence tasks only.
_RESTRICTED = re.compile(
    r"\b(?:weapon\w*|missile\w*|warhead\w*|munition\w*|attack[ _-]+drone\w*|"
    r"fire[ _-]+control|targeting[ _-]+system|guided[ _-]+projectile|artillery|"
    r"bomb\w*|military[ _-]+strike|explosive[ _-]+payload)\b",
    re.I,
)


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _integer(value, label, *, optional=False):
    if value is None and optional:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class RemediationBudget:
    """Maximum *new* independent groups and extra optimizer epochs per pilot.

    Zero disables that experiment. Limits are not acceptance requirements and
    no experiment is launched by the advisor.
    """

    max_new_geometry_groups: int = 32
    max_conditions_per_group: int = 4
    max_additional_epochs: int = 80

    def __post_init__(self):
        for key, value in asdict(self).items():
            _integer(value, key)


@dataclass(frozen=True)
class RemediationContext:
    """Optional measured campaign evidence, never guessed from a field name.

    Learning points are mappings with epoch, train_error, validation_error,
    metric, protocol_id, split="development", comparable=True. Both errors
    must use the same metric/scale. Sample points use geometry_groups,
    validation_error, metric, protocol_id, split="development", comparable=True.
    All curves must come from a fixed validation protocol, never locked test.
    Equation and boundary names are declarations from the actual problem.
    """

    domain: str = ""
    train_geometry_groups: int | None = None
    validation_geometry_groups: int | None = None
    locked_geometry_groups: int | None = None
    conditions_per_geometry: int | None = None
    epochs: int | None = None
    learning_curve: tuple[Mapping[str, Any], ...] = ()
    sample_curve: tuple[Mapping[str, Any], ...] = ()
    declared_equations: tuple[str, ...] = ()
    declared_boundary_conditions: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self):
        for key in (
            "train_geometry_groups",
            "validation_geometry_groups",
            "locked_geometry_groups",
            "conditions_per_geometry",
            "epochs",
        ):
            _integer(getattr(self, key), key, optional=True)
        for key in ("declared_equations", "declared_boundary_conditions", "evidence_ids"):
            seq = getattr(self, key)
            if isinstance(seq, str) or not all(isinstance(x, str) for x in seq):
                raise ValueError(f"{key} must be a sequence of strings")
        for key in ("learning_curve", "sample_curve"):
            seq = getattr(self, key)
            if isinstance(seq, (str, Mapping)) or not all(isinstance(x, Mapping) for x in seq):
                raise ValueError(f"{key} must be a sequence of records")


@dataclass(frozen=True)
class RemediationReport:
    """The original verdict is merely carried through, never re-derived."""

    original_verdict: Any
    diagnostics: tuple[dict[str, Any], ...]
    plan: tuple[dict[str, Any], ...]
    training_diagnostic: dict[str, Any]
    sample_diagnostic: dict[str, Any]
    budget: RemediationBudget
    restricted: bool = False
    context_evidence: dict[str, Any] | None = None
    field_metrics: dict[str, Any] | None = None
    schema: str = SCHEMA

    @property
    def next_experiment(self):
        return next((p for p in self.plan if not p["blocked_by"]), None)

    def render(self):
        lines = [f"VeriPhysics remediation (unchanged verdict: {self.original_verdict})"]
        if self.restricted:
            return "\n".join(
                lines
                + [
                    "Technical remediation is unavailable for the declared restricted scope.",
                    DISCLAIMER,
                ]
            )
        if not self.diagnostics:
            lines.append(
                "No failing, warning or missing check records were supplied; this is not approval."
            )
        for d in self.diagnostics:
            loc = f" [{d['group']}]" if d["group"] else ""
            lines.append(f"  {d['status'].upper()} {d['check_id']}{loc}: {d['what_happened']}")
        if self.field_metrics:
            lines.append("Measured aggregate field comparisons (not individual gate verdicts):")
            for field, m in self.field_metrics.items():
                error, base = m["relative_l2"], m["constant_baseline_relative_l2"]
                lines.append(
                    f"  {field}: relative L2 {error}, train-only baseline {base}; RMSE {m['rmse']} {m['unit']}"
                )
        lines.append("Prioritized next experiments (proposed only):")
        for p in self.plan:
            text = f"  {p['priority']}. {p['title']}: {p['action']}"
            if p["blocked_by"]:
                text += " (after " + ", ".join(p["blocked_by"]) + ")"
            if p.get("budget"):
                text += " | " + ", ".join(
                    f"{k}={v}" for k, v in p["budget"].items() if isinstance(v, int)
                )
            lines.append(text)
        lines.append("Training evidence: " + self.training_diagnostic["reason"])
        lines.append("Sample evidence: " + self.sample_diagnostic["reason"])
        lines.append(DISCLAIMER)
        return "\n".join(lines)

    def to_dict(self):
        return {
            "schema": self.schema,
            "original_verdict": self.original_verdict,
            "restricted": self.restricted,
            "diagnostics": list(self.diagnostics),
            "plan": list(self.plan),
            "recommended_next_experiment": self.next_experiment,
            "training_diagnostic": self.training_diagnostic,
            "sample_diagnostic": self.sample_diagnostic,
            "budget_limits": asdict(self.budget),
            "context_evidence": self.context_evidence or {},
            "field_metrics": self.field_metrics or {},
            "advisory_only": True,
            "production_approved": False,
            "disclaimer": DISCLAIMER,
            "summary": self.render(),
        }


def _records(report):
    """Normalize known native schemas without interpreting their verdict.

    The third value in each row is the *origin*, not an inferred physics
    stage. Do not read nested remediation fields from an already enriched report.
    """
    if not isinstance(report, Mapping):
        # Known report objects: do not call their enriched to_dict recursively.
        from .check_record import CheckReport
        from .surrogate_gates import SurrogateGateReport

        if isinstance(report, CheckReport):
            return (
                report.status,
                [(r.to_dict(), report.subject, "check_report") for r in report.results],
                {"subject": report.subject, "title": report.title},
            )
        if isinstance(report, SurrogateGateReport):
            return (
                report.ok,
                [(dict(r.to_dict(), field=report.field), "", "surrogate") for r in report.results],
                {"model": report.model, "case": report.bundle_id},
            )
        from pinneapple_analysis.trust.trust_report import TrustReport

        from .verify import Report

        if isinstance(report, (Report, TrustReport)):
            report = report.to_dict(include_remediation=False)
        elif hasattr(report, "to_dict"):
            report = report.to_dict()
        else:
            raise TypeError("expected a VeriPhysics report object or mapping")
    verdict = report.get(
        "verdict",
        report.get("status", report.get("ok", report.get("decision", report.get("decisao")))),
    )
    rows = []
    policy = report.get("policy")
    policy_critical = policy.get("critical") if isinstance(policy, Mapping) else None
    if "locked_case_reports" in report:
        for case in report.get("locked_case_reports") or ():
            if isinstance(case, Mapping):
                for check in case.get("checks") or ():
                    if isinstance(check, Mapping):
                        evidence = check.get("evidence") or ()
                        evidence = [evidence] if isinstance(evidence, str) else list(evidence)
                        if case.get("prediction_sha256"):
                            evidence.append(str(case["prediction_sha256"]))
                        rows.append(
                            (
                                {**check, "evidence": evidence},
                                str(case.get("label", "")),
                                "locked_surrogate",
                            )
                        )
        for name, check in (report.get("native_card_validation_gates") or {}).items():
            if isinstance(check, Mapping):
                rows.append(({"check_id": name, **check}, "", "development_surrogate"))
        for check in report.get("required_independent_checks") or ():
            if isinstance(check, Mapping):
                rows.append((check, "", "required_evidence"))
    else:
        for key in ("gates", "results", "checks", "findings", "checagens"):
            checks = report.get(key)
            if isinstance(checks, Mapping):
                rows.extend(
                    ({"check_id": name, **check}, "", key)
                    for name, check in checks.items()
                    if isinstance(check, Mapping)
                )
            elif isinstance(checks, Sequence) and not isinstance(checks, str):
                rows.extend(
                    (
                        {"field": report.get("field", ""), **check},
                        str(check.get("group", "")),
                        str(report.get("stage", key)),
                    )
                    for check in checks
                    if isinstance(check, Mapping)
                )
    if "checagens" in report:
        # TrustReport also measures coverage/score separately from each check.
        for metric, limit in (("cobertura", "min_coverage"), ("score", "min_score")):
            value, threshold = _number(report.get(metric)), _number(report.get(limit))
            if value is not None and threshold is not None and value < threshold:
                rows.append(
                    (
                        {
                            "check_id": "trust." + metric,
                            "status": "review",
                            "value": value,
                            "threshold": threshold,
                            "comparison": "lower",
                            "detail": "Recorded trust report aggregate below its configured minimum",
                        },
                        "",
                        "trust",
                    )
                )
    if isinstance(policy_critical, (list, tuple)):
        rows = [
            ({**row, "critical": row.get("critical", row.get("code") in policy_critical)}, group, origin)
            if str(row.get("code", "")).startswith("grade.") else (row, group, origin)
            for row, group, origin in rows
        ]
    return verdict, rows, report


def _status(r):
    raw = r.get("status")
    if raw is not None:
        key = str(raw).strip().lower().replace("_", " ").replace("-", " ")
        if key == "inconclusive" and str(r.get("code", "")).startswith("grade."):
            return "not run"
        return {
            "pass": "passed",
            "passed": "passed",
            "ok": "passed",
            "supports": "passed",
            "fail": "failed",
            "failed": "failed",
            "reject": "failed",
            "contradicts": "failed",
            "warning": "review",
            "review": "review",
            "not run": "not run",
            "not applicable": "not applicable",
            "skipped": "not run",
        }.get(key, "unknown")
    if "passed" in r:
        return "passed" if r["passed"] is True else "failed" if r["passed"] is False else "not run"
    return "unknown"


# category ordering is a dependency/risk priority rather than a new verdict.
_PRIORITY = {
    "data": 0,
    "native": 1,
    "reference": 2,
    "physical": 3,
    "applicability": 4,
    "accuracy": 5,
    "uncertainty": 6,
    "process": 7,
    "unknown": 1,
}
_TITLES = {
    "data": "Repair evidence and independent data partition",
    "native": "Verify native reference before model changes",
    "reference": "Obtain independent reference evidence",
    "physical": "Resolve the physical check or missing operator",
    "applicability": "Measure out-of-domain coverage",
    "accuracy": "Resolve held-out field error",
    "uncertainty": "Calibrate uncertainty",
    "process": "Close review/process gap",
    "unknown": "Identify the unresolved check and its criterion",
}
_ACTIONS = {
    "data": "Audit geometry/time groups, lineage, units, schema, duplicate records and split independence; regenerate affected labels before training.",
    "native": "Reproduce the failed native reference check with the original version and tolerance; compare independent mesh/time resolution and boundary/source ledgers where applicable. Repair native evidence before producing new labels.",
    "reference": "Obtain an independent converged numerical, analytic, or experimental reference for the declared quantity and region; record agreement and uncertainty.",
    "physical": "Reproduce the operator on the reference and prediction separately, verify units, signs, discretisation, and declared domain; then correct the data/model constraint and rerun the same gate.",
    "applicability": "Measure coverage using new development conditions and independent geometry groups from predeclared bounds; keep the locked set untouched and require a new independent test.",
    "accuracy": "Compare affected fields and regions against independent references and simple training-only baselines; choose a controlled development experiment, not a locked-test hyperparameter search.",
    "uncertainty": "Check empirical coverage and calibration on independent held-out development data; report uncertainty limitations and validate again on a new test.",
    "process": "Complete the declared criterion or required review, preserving the original evidence and decision.",
    "unknown": "Inspect the originating check definition, comparison direction, input record and dependency evidence; do not guess a cause or training prescription.",
}


def _classify(cid, origin, rule):
    key = cid.lower().replace("-", "_")
    if key == "grade.reference":
        return "accuracy", "validation"
    if key in ("grade.conditions", "grade.pde_residual"):
        return "physical", "verification"
    if key == "grade.robustness":
        return "process", "verification"
    if (
        key.startswith("native_reference.")
        or key.startswith("native_solver.")
        or key.startswith("solver_verification.")
    ):
        return "native", "native_reference"
    if origin in ("data", "geometry", "training") and key not in (
        "accuracy",
        "conservation",
        "boundary",
        "residual",
    ):
        return "data", origin
    if key.startswith("trust.") or origin == "publication" and key in ("licence", "usage"):
        return "process", "review"
    if origin == "publication" and key == "ledger":
        return "data", "publication"
    if rule == "VP-PROVENANCE" or any(
        x in key
        for x in (
            "leakage",
            "split_overlap",
            "duplicate",
            "provenance",
            "dataset",
            "lineage",
            "hash_mismatch",
            "schema",
        )
    ):
        return "data", "data"
    if rule in ("VP-REF-MISSING", "VP-CRITICAL-NOT-ASSESSED") or key in (
        "experimental_or_independent_physical_validation",
        "independent_reference",
        "reference_missing",
    ):
        return "reference", "reference"
    if rule == "VP-EXTRAPOLATION" or any(
        x in key
        for x in (
            "ood",
            "extrapolation",
            "applicability",
            "domain_coverage",
            "validity range",
            "out_of_range",
        )
    ):
        return "applicability", "surrogate" if origin.endswith("surrogate") else "applicability"
    if (
        rule in ("VP-UQ-MISSING", "VP-UQ-UNCALIBRATED")
        or "uq_calibration" in key
        or "uncertainty" in key
        or "incerteza" in key
    ):
        return "uncertainty", "uncertainty"
    if (
        rule == "VP-ERR-OVER"
        or key == "accuracy"
        or key.endswith(".accuracy")
        or key.endswith("_relative_l2")
        or "relative_error" in key
        or "held-out" in key
        and "acceptance limit" in key
        or "relative difference" in key
    ):
        return "accuracy", "surrogate" if origin.endswith("surrogate") else "validation"
    if any(
        x in key
        for x in (
            "conservation",
            "residual",
            "boundary",
            "equilibrium",
            "constitutive",
            "physical_domain",
            "domain",
            "envelope",
            "bounds",
            "consistency",
            "balance",
            "positivity",
            "monotonic",
            "closure",
            "displacement_m",
            "traction",
            "symmetry",
            "residuo_pde",
        )
    ):
        return "physical", "surrogate" if origin.endswith("surrogate") else "verification"
    if rule.startswith("VP-REVIEW") or rule == "VP-PROFILE":
        return "process", "review"
    return "unknown", "unclassified"


def _direction(cid, category, r):
    explicit = str(r.get("comparison", r.get("direction", ""))).lower()
    if explicit in ("<=", "<", "max", "upper", "at_most"):
        return "upper"
    if explicit in (">=", ">", "min", "lower", "at_least"):
        return "lower"
    # Known relative-L2/norm/deviation checks use upper thresholds; never
    # infer a direction merely from the sign of an arbitrary observed value.
    key = cid.lower()
    if category == "accuracy" or key in (
        "conservation",
        "boundary",
        "residual",
        "grade.reference",
        "grade.conditions",
        "grade.pde_residual",
        "constitutive_relative",
        "free_dof_equilibrium_relative",
        "prescribed_displacement_m",
    ):
        return "upper"
    if key.endswith((".accuracy", ".relative_l2", ".engineering_envelope", ".vm_consistency")) or (
        key.startswith("native_reference.")
        and key.endswith(("closure", "balance", "conservation", "equilibrium"))
    ):
        return "upper"
    return "unknown"


def _diagnose(r, group, origin):
    status = _status(r)
    cid = str(
        r.get("check_id")
        or r.get("check")
        or r.get("name")
        or r.get("code")
        or r.get("rule")
        or "unidentified_check"
    )
    rule = str(r.get("rule") or "")
    category, stage = _classify(cid, origin, rule)
    if cid == "grade.reference" and status == "not run":
        category, stage = "reference", "reference"
    if (_number(r.get("reference_violating_points")) or 0) > 0 or (
        _number(r.get("native_rows_outside")) or 0
    ) > 0:
        category, stage = "native", "native_reference"
    field = r.get("field") or r.get("field_name")
    if (
        not field
        and "." in cid
        and category in ("accuracy", "physical")
        and not cid.startswith(("native_reference.", "grade."))
    ):
        field = cid.rsplit(".", 1)[0]
    raw_value = r.get("value", r.get("observed"))
    value = _number(raw_value)
    recorded_value = r.get("value") if isinstance(r.get("value"), (str, bool)) else value
    if cid in ("grade.conditions", "grade.pde_residual") and isinstance(raw_value, list):
        # The upstream grade uses the maximum of its recorded condition/equation
        # relative RMS values. Keep those individual entries as structured evidence.
        label = "condition" if cid == "grade.conditions" else "equation"
        records = [
            {label: str(item.get(label, "")), "rel_rms": _number(item.get("rel_rms"))}
            for item in raw_value if isinstance(item, Mapping)
        ]
        recorded_value = records
        if len(records) == len(raw_value) and records and all(item["rel_rms"] is not None for item in records):
            value = max(item["rel_rms"] for item in records)
    threshold = _number(r.get("tolerance", r.get("threshold", r.get("limit"))))
    direction = _direction(cid, category, r)
    margin = (
        None
        if value is None or threshold is None or direction == "unknown"
        else (threshold - value if direction == "upper" else value - threshold)
    )
    ratio = (
        None
        if value is None or threshold is None or threshold <= 0 or direction == "unknown"
        else value / threshold
    )
    rule = (
        rule
        if rule in RULES
        else (
            "VP-CHECK-NOT-RUN"
            if status == "not run"
            else "VP-ERR-OVER"
            if category == "accuracy"
            else "VP-EXTRAPOLATION"
            if category == "applicability"
            else "VP-UQ-UNCALIBRATED"
            if category == "uncertainty"
            else "VP-CHECK-FAIL"
        )
    )
    margin = _number(margin)
    ratio = _number(ratio)
    reading = RULES[rule]
    detail = str(
        r.get("detail") or r.get("message") or r.get("reason") or r.get("what_happened") or ""
    )
    if status == "not run":
        happened = "No verdict was recorded; evidence is missing."
    elif status == "unknown":
        happened = "Unrecognized check status; the report cannot establish what was decided."
    else:
        happened = f"Recorded {status}"
        if value is not None:
            happened += f"; value {value:.6g}"
        if threshold is not None:
            happened += f"; threshold {threshold:.6g}"
        if margin is not None and margin < 0:
            happened += f"; criterion gap {-margin:.6g}"
        elif margin is not None and status == "failed":
            happened += "; numeric comparison alone does not explain the recorded failure"
        happened += "."
    if detail:
        happened += " " + detail
    if category == "unknown":
        why = "The check identifier is not recognized by the advisor; the existing verdict remains authoritative."
        unknown = "The metric, comparison direction, and cause must be confirmed in the originating check."
        actions = [_ACTIONS["unknown"]]
    else:
        why = str(r.get("why_it_matters") or reading.why)
        unknown = str(r.get("what_is_unknown") or reading.unknown)
        actions = [_ACTIONS[category], *reading.actions]
    if cid == "grade.robustness":
        actions.insert(0, "Repeat the same input perturbation test at declared scales on independent development inputs; investigate discontinuities or numerical precision before modifying the model.")
    if category == "physical":
        key = cid.lower()
        if key == "grade.conditions":
            actions.insert(1, "Evaluate each declared initial or boundary condition separately at the same physical locations and units; inspect the recorded per-condition relative RMS residuals.")

        if "conservation" in key or "balance" in key:
            actions.insert(
                1,
                "Audit the conserved quantity with actual signed boundary fluxes, sources and storage on the same coordinates; compare reference drift separately.",
            )
        elif "boundary" in key:
            actions.insert(
                1,
                "Verify boundary tags, prescribed values, units and field support; evaluate each declared boundary separately.",
            )
        elif "residual" in key or "residuo" in key:
            actions.insert(
                1,
                "Validate the declared residual operator against an independent reference or manufactured solution before using it as a model loss.",
            )
    evidence = r.get("evidence") or r.get("source") or ()
    if isinstance(evidence, str):
        evidence = (evidence,)
    evidence_ids = [str(x) for x in evidence] if isinstance(evidence, Sequence) else []
    # Explicit source IDs, not invented artifacts. A locked case label is
    # descriptive only; never use these cases for selection.
    return {
        "check_id": cid,
        "recorded_status": r.get("status", r.get("passed")),
        "recorded_value": recorded_value,
        "recorded_limit": (
            r.get("limit") if isinstance(r.get("limit"), (str, bool))
            or (cid == "grade.robustness" and isinstance(r.get("limit"), list)) else threshold
        ),
        "status": status,
        "stage": stage,
        "category": category,
        "priority": _PRIORITY[category],
        "severity": "blocker"
        if status == "failed" and r.get("critical", not cid.startswith("grade."))
        else "missing_evidence"
        if status == "not run"
        else "review",
        "field": str(field or ""),
        "group": str(group or r.get("group") or ""),
        "metric": str(r.get("metric") or cid),
        "value": value,
        "threshold": threshold,
        "unit": str(r.get("unit") or ""),
        "comparison_direction": direction,
        "margin_to_threshold": margin,
        "value_to_threshold_ratio": ratio,
        "what_happened": happened,
        "why_it_matters": why,
        "what_is_unknown": unknown,
        "rule": rule,
        "origin": origin,
        "evidence_ids": evidence_ids,
        "actions": actions,
        "depends_on": [],
    }


def _valid_curve(points, axis, value_keys):
    """Only comparable, independent development curves are usable."""
    if len(points) < 3:
        return None
    metric, protocol = points[0].get("metric"), points[0].get("protocol_id")
    if not metric or not protocol:
        return None
    out = []
    for p in points:
        if (
            p.get("split") != "development"
            or p.get("comparable") is not True
            or p.get("metric") != metric
            or p.get("protocol_id") != protocol
        ):
            return None
        count = p.get(axis)
        vals = [_number(p.get(k)) for k in value_keys]
        if type(count) is not int or count <= 0 or any(v is None or v < 0 for v in vals):
            return None
        out.append((count, *vals))
    if any(b[0] <= a[0] for a, b in zip(out[:-1], out[1:], strict=True)):
        return None
    return metric, protocol, out


def _learning(context, budget):
    data = _valid_curve(context.learning_curve, "epoch", ("train_error", "validation_error"))
    if data is None:
        return {
            "status": "insufficient_evidence",
            "reason": "No comparable development train/validation learning curve (at least three checkpoints); exact extra epochs cannot be justified.",
            "additional_epochs": None,
            "provenance": "no accepted comparable curve",
        }
    metric, protocol, points = data
    a, b = points[-3], points[-1]
    tr = (a[1] - b[1]) / max(a[1], b[1], 1e-30)
    va = (a[2] - b[2]) / max(a[2], b[2], 1e-30)
    extra = None
    if tr > 0.05 and va < -0.05:
        state, reason = (
            "overfit_signal",
            "Training error fell while development validation error rose; do not add epochs automatically. Test early stopping and regularization with an independent development split.",
        )
    elif tr > 0.05 and va > 0.05:
        state, reason = (
            "still_improving",
            "Both measured errors fell at the last comparable checkpoints; a bounded continuation is a reasonable experiment, not a guarantee.",
        )
        extra = min(budget.max_additional_epochs, max(1, b[0] // 2))
    elif abs(tr) <= 0.02 and abs(va) <= 0.02:
        state, reason = (
            "plateau_signal",
            "Both errors changed little across the last comparable checkpoints. Inspect optimizer schedule, feature scaling and capacity in controlled development ablations before increasing the epoch budget.",
        )
    else:
        state, reason = (
            "ambiguous_signal",
            "Development curves do not separate underfit, overfit, noise or optimization effects; collect controlled repeated measurements.",
        )
    return {
        "status": state,
        "reason": reason,
        "additional_epochs": extra,
        "observed_train_fractional_improvement": tr,
        "observed_validation_fractional_improvement": va,
        "from_epoch": a[0],
        "to_epoch": b[0],
        "metric": metric,
        "protocol_id": protocol,
        "provenance": "caller-supplied comparable development checkpoints; not a locked test",
    }


def _sampling(context):
    data = _valid_curve(context.sample_curve, "geometry_groups", ("validation_error",))
    if data is None:
        return {
            "status": "insufficient_evidence",
            "reason": "No comparable development error-versus-independent-geometry-group curve; sample count to achieve acceptance is unknown.",
            "provenance": "no accepted comparable sample curve",
        }
    metric, protocol, pts = data
    changes = [
        (a[1] - b[1]) / max(a[1], b[1], 1e-30) for a, b in zip(pts[:-1], pts[1:], strict=True)
    ]
    improving = all(x > 0.02 for x in changes[-2:])
    return {
        "status": "improving_signal" if improving else "no_consistent_gain",
        "reason": "Development validation error improved over the last two group-budget increases; repeat a bounded increment to measure further gain."
        if improving
        else "Measured group-budget increments do not show consistent error reduction; inspect coverage, native reference and model/data mismatch before adding more groups.",
        "observed_fractional_improvement_range": [min(changes), max(changes)],
        "last_geometry_groups": pts[-1][0],
        "last_validation_error": pts[-1][1],
        "metric": metric,
        "protocol_id": protocol,
        "provenance": "caller-supplied comparable development group-budget curve; observed range, not a confidence interval",
    }


def _pilot_budget(context, policy, sampling):
    if policy.max_new_geometry_groups < 3 or policy.max_conditions_per_group == 0:
        return None
    # Reserve independent development and fresh locked groups within the same
    # cap. Small pilots measure a trend, not acceptance or operational validity.
    reserve = 2 if policy.max_new_geometry_groups >= 6 else 1
    current = context.train_geometry_groups
    goal = current if current and current > 0 else 4
    if sampling["status"] == "improving_signal":
        goal = sampling["last_geometry_groups"]
    n = min(goal, policy.max_new_geometry_groups - 2 * reserve)
    k = min(context.conditions_per_geometry or 1, policy.max_conditions_per_group)
    return {
        "kind": "bounded_development_pilot",
        "new_training_geometry_groups": n,
        "new_validation_geometry_groups": reserve,
        "new_locked_geometry_groups": reserve,
        "conditions_per_new_group": k,
        "new_native_designs": (n + 2 * reserve) * k,
        "current_training_geometry_groups": current,
        "provenance": "repeat last measured group budget within cap"
        if sampling["status"] == "improving_signal"
        else "heuristic roughly double or small starting pilot within cap; not an acceptance estimate",
        "uncertainty": "Unknown extra sample requirement; compare development curves and repeated seeds before another increment.",
    }


def advise(report, *, context=None, budget=None):
    """Explain existing results and propose bounded, dependency-ordered work.

    Accepts SurrogateGateReport, CheckReport, validation findings mappings and
    the industrial runner's locked report JSON and external model_grade reports.
    A legacy model_grade report may omit its effective numeric thresholds;
    they remain unknown rather than being reconstructed from prose or default
    policy settings. Existing decisions are not
    modified; unknown checks remain explicit. Context is optional and only
    measured, comparable development curves justify trend-based suggestions.
    """
    ctx = (
        RemediationContext()
        if context is None
        else (RemediationContext(**context) if isinstance(context, Mapping) else context)
    )
    cap = (
        RemediationBudget()
        if budget is None
        else (RemediationBudget(**budget) if isinstance(budget, Mapping) else budget)
    )
    if not isinstance(ctx, RemediationContext) or not isinstance(cap, RemediationBudget):
        raise TypeError(
            "context and budget require RemediationContext/RemediationBudget or mappings"
        )
    verdict, rows, raw = _records(report)
    scope = " ".join(
        (
            str(ctx.domain),
            str(raw.get("scope", "")),
            str(raw.get("case", "")),
            str(raw.get("subject", "")),
            str(raw.get("title", "")),
            str(raw.get("model", raw.get("modelo", ""))),
            " ".join(ctx.declared_equations),
            " ".join(ctx.declared_boundary_conditions),
            " ".join(
                " ".join(
                    (
                        str(r.get("check_id") or r.get("check") or r.get("name") or r.get("code") or ""),
                        str(r.get("field") or r.get("field_name") or ""),
                        str(r.get("detail") or r.get("message") or r.get("what_happened") or ""),
                        str(group),
                    )
                )
                for r, group, _ in rows
            ),
        )
    )
    if _RESTRICTED.search(scope) or ctx.domain.strip().lower() == "restricted":
        reason = {
            "status": "not_applicable",
            "reason": "Technical remediation unavailable for declared restricted scope.",
        }
        return RemediationReport(verdict, (), (), reason, reason, cap, restricted=True)
    diagnostics = [
        _diagnose(r, group, origin)
        for r, group, origin in rows
        if _status(r) not in ("passed", "not applicable")
    ]
    if not rows and str(verdict).lower() in (
        "false",
        "reject",
        "failed",
        "review",
        "unvalidated",
        "review required",
    ):
        diagnostics.append(
            _diagnose(
                {
                    "check_id": "report_coverage",
                    "status": "not run",
                    "detail": "A non-accepting verdict was supplied without individual check records.",
                },
                "",
                "report",
            )
        )
    diagnostics.sort(key=lambda d: (d["priority"], d["check_id"], d["group"], d["status"]))
    learning, sampling = _learning(ctx, cap), _sampling(ctx)
    categories = sorted({d["category"] for d in diagnostics}, key=lambda c: (_PRIORITY[c], c))
    plan = []
    active = set(categories)
    for category in categories:
        ds = [d for d in diagnostics if d["category"] == category]
        deps = [
            k
            for k in ("data", "native", "reference", "physical", "unknown")
            if k in active and _PRIORITY[k] < _PRIORITY[category]
        ]
        for d in ds:
            d["depends_on"] = list(deps)
        action = {
            "id": category,
            "priority": _PRIORITY[category] + 1,
            "title": _TITLES[category],
            "action": _ACTIONS[category],
            "fields": sorted({d["field"] for d in ds if d["field"]}),
            "gate_refs": [
                f"{d['group']}/{d['check_id']}" if d["group"] else d["check_id"] for d in ds
            ],
            "blocked_by": deps,
            "proposed_only": True,
        }
        if category == "physical":
            # The caller declares the actual equation/BC contract. It is
            # evidence to check, not an inferred new PDE or a loss prescription.
            action["declared_equations_to_check"] = list(ctx.declared_equations)
            action["declared_boundary_conditions_to_check"] = list(ctx.declared_boundary_conditions)
            if ctx.declared_equations or ctx.declared_boundary_conditions:
                action["controlled_model_experiment"] = (
                    "Once the operator agrees on independent reference data, test the declared residual/BC constraint in a development-only ablation with documented loss scaling and fixed acceptance thresholds."
                )
            if not ctx.declared_equations and not ctx.declared_boundary_conditions:
                action["missing_contract"] = (
                    "Declare applicable equation, BC, coordinate and source terms; do not invent them from field names."
                )
        if category == "accuracy":
            fm = raw.get("field_metrics") or {}
            action["field_comparisons"] = {
                field: {
                    k: _number(v.get(k))
                    for k in ("relative_l2", "constant_baseline_relative_l2", "rmse")
                }
                for field, v in fm.items()
                if field in action["fields"] and isinstance(v, Mapping)
            }
            for comparison in action["field_comparisons"].values():
                error, baseline = (
                    comparison["relative_l2"],
                    comparison["constant_baseline_relative_l2"],
                )
                comparison["beats_baseline"] = (
                    None if error is None or baseline is None else error < baseline
                )
        plan.append(action)
    if active & {"accuracy", "applicability"}:
        blockers = [
            k for k in ("data", "native", "reference", "physical", "unknown") if k in active
        ]
        if sampling["status"] != "no_consistent_gain":
            pb = _pilot_budget(ctx, cap, sampling)
            if pb is not None:
                plan.append(
                    {
                        "id": "group_budget_pilot",
                        "priority": 8,
                        "title": "Independent sample-budget pilot",
                        "action": "Predeclare geometry-group and operating-condition sampling from development bounds, repeat baseline and model with fixed protocol/seed budgets, preserve old locked set, and reserve a new locked test.",
                        "fields": sorted(
                            {
                                d["field"]
                                for d in diagnostics
                                if d["category"] in ("accuracy", "applicability") and d["field"]
                            }
                        ),
                        "gate_refs": [],
                        "blocked_by": blockers,
                        "budget": pb,
                        "proposed_only": True,
                    }
                )
        # Do not prescribe epochs from a failure alone. All actual optimizer
        # experiments depend on resolving data/physical blockers first.
        if learning["status"] == "still_improving" and learning["additional_epochs"]:
            plan.append(
                {
                    "id": "training_budget_pilot",
                    "priority": 9,
                    "title": "Controlled epoch-continuation pilot",
                    "action": "Continue on development data only, retain checkpoints and early stopping under the same metric/seed protocol, then verify on a new locked test.",
                    "fields": [],
                    "gate_refs": [],
                    "blocked_by": blockers,
                    "budget": {
                        "additional_epochs": learning["additional_epochs"],
                        "provenance": learning["provenance"],
                        "uncertainty": "Acceptance epoch unknown.",
                    },
                    "proposed_only": True,
                }
            )
        else:
            plan.append(
                {
                    "id": "learning_curve_check",
                    "priority": 9,
                    "title": "Measure optimizer behaviour",
                    "action": learning["reason"]
                    + " Record three or more comparable development checkpoints; do not select using locked scores.",
                    "fields": [],
                    "gate_refs": [],
                    "blocked_by": blockers,
                    "proposed_only": True,
                }
            )
    plan.sort(key=lambda p: (p["priority"], p["id"]))
    field_metrics = {}
    for field, m in (raw.get("field_metrics") or {}).items():
        if isinstance(m, Mapping):
            field_metrics[str(field)] = {
                k: _number(m.get(k))
                for k in ("relative_l2", "constant_baseline_relative_l2", "rmse")
            }
            field_metrics[str(field)]["unit"] = str(m.get("unit") or "")
            per_field = [d for d in diagnostics if d["field"] == field]
            field_metrics[str(field)]["nonpassing_checks"] = [d["check_id"] for d in per_field]

    return RemediationReport(
        verdict,
        tuple(diagnostics),
        tuple(plan),
        learning,
        sampling,
        cap,
        context_evidence={
            "train_geometry_groups": ctx.train_geometry_groups,
            "validation_geometry_groups": ctx.validation_geometry_groups,
            "locked_geometry_groups": ctx.locked_geometry_groups,
            "conditions_per_geometry": ctx.conditions_per_geometry,
            "epochs": ctx.epochs,
            "evidence_ids": list(ctx.evidence_ids),
        },
        field_metrics=field_metrics,
    )


def context_from_lpm_card(card, *, split=None, learning_curve=(), sample_curve=()):
    """Extract only measured counts and declared contract from an LPM card.

    Old cards may omit geometry counts. Do not replace group counts with row
    counts; do not compare optimizer loss with final validation relative L2.
    """
    native_split = card.get("split") or {}
    groups = (split or {}).get("geometry_count") or {}
    dataset = card.get("dataset") or {}
    training = card.get("training") or {}
    family = card.get("family") or {}

    def count(v):
        return v if type(v) is int and v >= 0 else None

    train = count(groups.get("train", native_split.get("n_train_geometries")))
    validation = count(groups.get("validation", native_split.get("n_holdout_geometries")))
    locked = count(groups.get("locked"))
    if locked is None and all(
        type(x) is int for x in (dataset.get("n_geometries"), train, validation)
    ):
        remaining = dataset["n_geometries"] - train - validation
        locked = remaining if remaining >= 0 else None
    return RemediationContext(
        domain=" ".join(str(x) for x in (family.get("domain"), family.get("name")) if x),
        train_geometry_groups=train,
        validation_geometry_groups=validation,
        locked_geometry_groups=locked,
        conditions_per_geometry=count(dataset.get("conditions_per_geometry")),
        epochs=count(training.get("epochs")),
        learning_curve=tuple(learning_curve),
        sample_curve=tuple(sample_curve),
        declared_equations=tuple(x for x in (family.get("equations") or ()) if isinstance(x, str)),
        declared_boundary_conditions=tuple(
            x for x in (family.get("boundary_conditions") or ()) if isinstance(x, str)
        ),
        evidence_ids=tuple(str(x) for x in (dataset.get("id"), card.get("commit")) if x),
    )
