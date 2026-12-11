"""The uncertainty a model measured, as the evidence VeriPhysics decides a case with.

A calibrated interval is worth what its measurement says, and a validation case accepts evidence in one shape: a
:class:`~pinneapple_veriphysics.validation_case.CheckVerdict` per question (with its measured value against the
criterion it was compared with), a :class:`~pinneapple_veriphysics.validation_case.UncertaintyEvidence` that says
whether the width may be quoted, a :class:`~pinneapple_veriphysics.validation_case.ApplicabilityFacts` that says
where, and a :class:`~pinneapple_veriphysics.scope.ScopeOfUse` that says for what. This module is that translation,
and only that: it does not re-decide anything.

The input is the record :meth:`pinneapple_analysis.uncertainty.framework.UQFramework.assess` produced (a
:class:`~pinneapple_analysis.uncertainty.framework.UQAssessment` or its ``to_dict()``, from a JSON file alike), so
the numbers a case carries are the numbers the measurement made -- coverage and its exact binomial lower bound, the
calibration error, the interval width, the share of cases outside the reference domain and, when the outside cases
were labelled, the gate's recall and AUROC. The verdict recorded there is carried into the case as a check:

* the coverage check passes iff the **lower confidence bound** of the measured coverage reaches the required level
  (never the point estimate: 0.9 of 200 cases is not evidence of 0.9 coverage);
* the width and calibration checks appear only when the caller stated a limit for them, so a case never reports a
  pass against a criterion nobody declared;
* the domain check reports the measured share outside and fails when a limit was declared and exceeded -- and when
  no limit was declared it is a ``warning``, because a number without a criterion is not a pass.

:meth:`UncertaintyGate.case` attaches all of it to a :class:`~pinneapple_veriphysics.validation_case.ValidationCase`,
whose own decision then rules -- a failed mandatory uncertainty check makes the case ``failed``, an uncalibrated
width makes it ``review required``, and an approval with a scope remains an expert decision.

    from pinneapple_analysis.uncertainty.framework import UQFramework, UQAcceptance
    from pinneapple_veriphysics.uncertainty_gate import gate_from_assessment

    report = UQFramework.fit(...).assess(X_test, y_test, acceptance=UQAcceptance(min_coverage=0.9))
    gate = gate_from_assessment(report, subject="drag coefficient at cruise")
    gate.approved, gate.reasons
    case = gate.case(case, actor="analyst")
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["UncertaintyGate", "gate_from_assessment", "checks_from_assessment", "applicability_from_assessment"]

#: How many cases a coverage measurement must rest on before the exact bound can reach a 0.9 requirement at the
#: 95 % confidence -- reported in the text of a check that was refused for a thin sample, not applied as a rule.
_MIN_CASES_TEXT = "the exact bound needs a larger held-out sample to reach the requirement"


def _record(assessment: Any) -> dict[str, Any]:
    """The plain record of a :class:`~pinneapple_analysis.uncertainty.framework.UQAssessment` or a mapping alike."""
    if hasattr(assessment, "to_dict"):
        return dict(assessment.to_dict())
    d = dict(assessment)
    for key in ("method", "coverage", "calibration", "verdict"):
        if key not in d:
            raise ValueError(f"the assessment record has no {key!r}: pass a UQAssessment (or its to_dict())")
    return d


def _r(d: dict[str, Any], key: str, default: float | None = None) -> float | None:
    v = d.get(key, default)
    return None if v is None else float(v)


def checks_from_assessment(assessment: Any, *, subject: str = "") -> tuple[Any, ...]:
    """The :class:`~pinneapple_veriphysics.check_record.CheckResult` per question the assessment measured.

    One check per criterion that was *measured against a declared limit*, plus the coverage one (whose limit is the
    nominal level itself) and the domain one (a warning when the caller declared no limit). Nothing is recomputed:
    every value is read from the record.
    """
    from .check_record import CheckResult
    from .findings import FAIL, NOT_RUN, PASS, WARNING

    rec = _record(assessment)
    cov, crit, verdict = rec["coverage"], rec["verdict"]["criterion"], rec["verdict"]
    n = int(cov["n_cases"])
    out = []

    bound, required = float(cov["lower_bound"]), float(cov["criterion_min_coverage"])
    ok = bound >= required
    tail = "" if ok else (f"; {_MIN_CASES_TEXT}" if n < int(crit.get("min_samples", 0) or 0) else "")
    out.append(CheckResult(
        "uq.coverage", PASS if ok else FAIL, value=bound, threshold=required, unit="fraction",
        message=(f"{cov['empirical_case']:.3f} of {n} held-out cases covered at the {float(cov['nominal']):.2f} "
                 f"level; the exact lower bound is what is compared with the requirement{tail}"),
        evidence=("uq.coverage",)))

    width_limit = _r(crit, "max_mean_width")
    if width_limit is not None:
        width = float(cov["mean_width"])
        out.append(CheckResult("uq.width", PASS if width <= width_limit else FAIL, value=width,
                               threshold=width_limit, unit="",
                               message=f"mean interval width over {int(cov['n_elements'])} elements, in the "
                                       f"quantity's own units",
                               evidence=("uq.width",)))

    ece_limit = _r(crit, "max_ece")
    if ece_limit is not None:
        ece = float(rec["calibration"]["ece"])
        out.append(CheckResult("uq.calibration", PASS if ece <= ece_limit else FAIL, value=ece, threshold=ece_limit,
                               unit="ECE",
                               message="expected calibration error of the standardised residuals",
                               evidence=("uq.calibration",)))

    ood = rec.get("ood")
    outside_limit = _r(crit, "max_outside_fraction")
    if ood is not None:
        share = float(ood["share_outside"])
        if outside_limit is None:
            out.append(CheckResult("uq.domain", WARNING, value=share, threshold=None, unit="fraction",
                                   message=f"{share:.1%} of the evaluated cases are outside the reference domain and "
                                           f"no limit was declared; the gate's detection was not assessed",
                                   evidence=("uq.domain",)))
        else:
            out.append(CheckResult("uq.domain", PASS if share <= outside_limit else FAIL, value=share,
                                   threshold=outside_limit, unit="fraction",
                                   message=(f"{share:.1%} of the evaluated cases outside the reference domain; "
                                            f"recall {ood['recall']:.2f} of the labelled outside cases"
                                            if ood.get("recall") is not None else
                                            f"{share:.1%} of the evaluated cases outside the reference domain"),
                                   evidence=("uq.domain",)))
    else:
        out.append(CheckResult("uq.domain", NOT_RUN, message="the framework carried no applicability domain, so "
                                                            "no case was checked against the reference range"))
    if not verdict["approved"] and not any(c.status == FAIL for c in out):
        # a rejection the case's checks would not otherwise see (e.g. a criterion the record states but this
        # translation does not measure): it is carried, never dropped
        out.append(CheckResult("uq.verdict", FAIL, value=float(bool(verdict["approved"])), threshold=1.0,
                               message="the assessment was rejected: " + "; ".join(verdict["reasons"]),
                               evidence=("uq.verdict",)))
    return tuple(out)


def applicability_from_assessment(assessment: Any, *, requested_condition: str = "") -> Any:
    """The :class:`~pinneapple_veriphysics.validation_case.ApplicabilityFacts` the record supports.

    ``checked`` only when the framework carried a domain and actually evaluated cases against it; the verified
    ranges come from the fitted domain, and the share outside is recorded as a note (a note, not a verdict: the
    verdict for the domain is the ``uq.domain`` check).
    """
    from .validation_case import ApplicabilityFacts

    rec = _record(assessment)
    ood = rec.get("ood")
    if ood is None:
        return ApplicabilityFacts(checked=False, requested_condition=requested_condition,
                                  notes=("the framework carried no applicability domain",))
    ranges = tuple((str(r["name"]), float(r["lower"]), float(r["upper"]))
                   for r in (ood.get("verified_ranges") or ()))
    notes = [f"{float(ood['share_outside']):.1%} of the evaluated cases outside the reference domain",
             f"{float(ood['share_sparse']):.1%} inside the range but farther from the reference inputs than the "
             f"reference points are from each other"]
    if ood.get("recall") is not None:
        notes.append(f"on {int(ood['labelled'])} labelled outside cases the gate recalled "
                     f"{float(ood['recall']):.2f} with a false-positive rate of "
                     f"{float(ood['false_positive_rate']):.2f}")
    return ApplicabilityFacts(checked=True, requested_condition=requested_condition, outside_variables=(),
                              supported_margin=None, verified_ranges=ranges, notes=tuple(notes))


@dataclass(frozen=True)
class UncertaintyGate:
    """The uncertainty evidence of one assessment, ready for a validation case and for a scope of use.

    ``approved`` is the verdict the assessment recorded (this object does not re-decide); ``evidence`` is the
    ``UncertaintyEvidence`` whose ``calibrated`` says whether the width may be quoted; ``checks`` are the per-question
    records; ``scope`` says which uses the measurement supports; ``assessment`` is the record itself, carried so
    that a case can quote the numbers it was decided on.
    """

    subject: str
    approved: bool
    evidence: Any
    checks: tuple[Any, ...]
    scope: Any
    reasons: tuple[str, ...]
    assessment: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def status(self) -> str:
        """``pass`` when every check that ran passed, ``fail`` when one failed, else ``warning``."""
        from .findings import FAIL, PASS, WARNING
        statuses = [c.status for c in self.checks if c.ran]
        if not statuses:
            return WARNING
        if FAIL in statuses:
            return FAIL
        return PASS if all(s == PASS for s in statuses) else WARNING

    def check_verdicts(self) -> tuple[Any, ...]:
        """The same checks as :class:`~pinneapple_veriphysics.validation_case.CheckVerdict`, for a case.

        A ``pass`` becomes ``passed=True``, a ``fail`` ``passed=False``, and a ``warning`` -- a measured number with
        no criterion to compare it with -- ``passed=None``: the case records the measurement and the number without
        reading it as either verdict, which is what a check with nothing to compare against is.
        """
        from .findings import FAIL, PASS
        from .validation_case import CheckVerdict
        return tuple(CheckVerdict(c.name, "uncertainty",
                                  None if c.status not in (PASS, FAIL) else c.status == PASS,
                                  value=c.value, threshold=c.threshold, message=c.message,
                                  evidence=c.evidence[0] if c.evidence else "")
                     for c in self.checks)

    def case(self, case: Any, *, actor: str = "") -> Any:
        """The case with these checks, this uncertainty and this applicability attached (a new revision each)."""
        case = case.with_checks(case.checks + self.check_verdicts(), action="uncertainty measured", actor=actor)
        case = case.with_uncertainty(self.evidence, actor=actor)
        return case.with_applicability(applicability_from_assessment(self.assessment,
                                                                     requested_condition=self.subject),
                                       actor=actor)

    def render(self) -> str:
        lines = [f"Uncertainty gate -- {self.subject or 'this model'}",
                 f"  verdict: {'ACCEPT' if self.approved else 'REJECT'}"
                 + ("" if not self.reasons else " -- " + "; ".join(self.reasons)),
                 f"  interval quotable: {'yes' if self.evidence.calibrated else 'no'} "
                 f"({self.evidence.method}, coverage {self.evidence.coverage} against "
                 f"{self.evidence.target_coverage})",
                 "  checks:"] + [f"    {c.render()}" for c in self.checks]
        return "\n".join(lines + ["  scope:", *[f"    {u.line()}" for u in self.scope.uses]])

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "approved": self.approved, "status": self.status,
                "evidence": self.evidence.to_dict(), "checks": [c.to_dict() for c in self.checks],
                "scope": self.scope.to_dict(), "reasons": list(self.reasons), "assessment": self.assessment}


def gate_from_assessment(assessment: Any, *, subject: str = "", independent: bool = True) -> UncertaintyGate:
    """Build the :class:`UncertaintyGate` from an assessment record.

    ``subject`` names what the measurement is about (a quantity, a case). ``independent`` says whether the
    evaluation split was independent of the model's training *and* of the head's calibration -- the caller's
    statement, recorded in the scope of use as ``reference`` (independent) or ``estimated`` (not), because a
    coverage measured on the calibration data is not the same evidence.
    """
    from .scope import ScopeOfUse, UseScope
    from .validation_case import UncertaintyEvidence

    rec = _record(assessment)
    cov, crit, verdict = rec["coverage"], rec["verdict"]["criterion"], rec["verdict"]
    method = str(rec["method"])
    checks = checks_from_assessment(rec, subject=subject)
    approved = bool(verdict["approved"])
    reasons = tuple(str(r) for r in verdict.get("reasons") or ())
    bound, required = float(cov["lower_bound"]), float(cov["criterion_min_coverage"])
    coverage_ok = bound >= required
    kind = "reference" if independent else "estimated"
    outside_limit = _r(crit, "max_outside_fraction")
    ood = rec.get("ood")
    domain_ok = True if ood is None else (outside_limit is None or float(ood["share_outside"]) <= outside_limit)

    evidence = UncertaintyEvidence(
        method=method, calibrated=approved,
        spread_pct=100.0 * float(cov["width_relative"]),
        coverage=float(cov["empirical_case"]), target_coverage=float(cov["nominal"]),
        limitation=("" if approved else "measured and refused: " + "; ".join(reasons)),
        evidence=f"{subject or 'the model'}: {int(cov['n_cases'])} held-out cases")

    values = {"coverage_lower_bound": bound, "coverage": float(cov["empirical_case"]),
              "nominal_level": float(cov["nominal"]), "mean_width": float(cov["mean_width"]),
              "ece": float(rec["calibration"]["ece"])}
    limits = {"min_coverage": required}
    if _r(crit, "max_mean_width") is not None:
        limits["max_mean_width"] = float(crit["max_mean_width"])
    if _r(crit, "max_ece") is not None:
        limits["max_ece"] = float(crit["max_ece"])
    uses = [UseScope(
        use=f"quote an interval that covers {float(cov['nominal']):.0%} of the cases",
        ok=coverage_ok, reason=(f"exact lower bound {bound:.3f} over {int(cov['n_cases'])} held-out cases, "
                                f"against {required:.3f} required"),
        why="a coverage that was measured on cases the model and its calibration never saw",
        evidence=kind, values=values, limits=limits)]
    if ood is not None:
        uses.append(UseScope(
            use="run the model unattended on the evaluated range", ok=coverage_ok and domain_ok,
            reason=(f"{float(ood['share_outside']):.1%} of the cases outside the reference domain"
                    + ("" if outside_limit is None else f", against a limit of {outside_limit:.1%}")),
            why="every case inside the domain the evidence covers", evidence=kind,
            values={"share_outside": float(ood["share_outside"])},
            limits={} if outside_limit is None else {"max_outside_fraction": outside_limit}))
        uses.append(UseScope(
            use="detect the cases outside the verified domain", ok=None,
            reason=(f"recall {float(ood['recall']):.2f} at a false-positive rate of "
                    f"{float(ood['false_positive_rate']):.2f} on {int(ood['labelled'])} labelled cases"
                    if ood.get("recall") is not None else
                    "no labelled outside cases were supplied, so the detection was not measured"),
            why="a labelled set of outside cases to measure the gate against", evidence=kind, values={},
            limits={}))
        uses.append(UseScope(
            use="inputs inside the reference domain",
            ok=(outside_limit is None or float(ood["share_outside"]) <= outside_limit),
            reason=f"{float(ood['share_outside']):.1%} of the evaluated cases outside", why="",
            evidence="input check", precondition=True))
    scope = ScopeOfUse(subject or "this model", uses,
                       notes=[f"uncertainty method: {method}", f"calibration split: {rec.get('fitted') or 'n/a'}",
                              f"cost: {rec['cost']['n_calls']} model calls for {rec['cost']['n_cases']} cases"])
    return UncertaintyGate(subject=subject, approved=approved, evidence=evidence, checks=checks, scope=scope,
                           reasons=reasons, assessment=rec)
