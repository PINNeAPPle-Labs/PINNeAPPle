"""Verification, validation and acceptance as three answers, not one.

Why this exists
---------------
``ValidationCase`` computes the right verdict from the evidence it is given, and it computes it from *all* the
evidence at once. That is correct for an approval and wrong as an argument: "the model is validated" then means
whatever the last check happened to be, and the two questions a reader actually asks are lost.

* **Is the numerics right?** ``numerical_verification``: the discretisation converges at the order it claims. A
  model can pass this and be useless -- a wrong equation solved very accurately converges beautifully.
* **Does it match reality?** ``model_validation``: agreement with measurements that have an instrument behind
  them. Agreement with another discretisation or a closed form is *verification* and is refused here, not
  downgraded to a weaker word.
* **May it be used for this?** ``application_acceptance``: the first two both passed, the declared use is inside
  the applicability envelope, and the uncertainty is inside the margin the use requires.

The three are separate entry points, each returning a :class:`StageVerdict` in the library's own vocabulary, and
:func:`application_acceptance` takes the two earlier verdicts rather than raw numbers. That is the separation made
operational: a caller cannot hand it "the model is accurate" as a float, and a stage cannot borrow another's
evidence to answer its own question.

    >>> from pinneapple_veriphysics.stages import numerical_verification
    >>> result = numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4.1e-3, 1.02e-3, 2.6e-4], expected_order=2)
    >>> result.verdict
    'validated'
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["StageVerdict", "STAGE_NAMES", "numerical_verification", "model_validation",
           "application_acceptance", "chain"]

#: The three stages, in the order the argument has to be made.
STAGE_NAMES = ("numerical verification", "model validation", "application acceptance")

#: The library's verdict vocabulary (see ``pinneapple_veriphysics.stage_gates.VERDICTS``). ``review required`` is
#: not produced here: these three stages have a technical criterion each and a human judgement is a separate act.
VERDICTS = ("validated", "failed", "unvalidated")


@dataclass(frozen=True)
class StageVerdict:
    """One stage's answer: the verdict, the sentence a reader can act on, and the numbers behind it."""

    stage: str
    verdict: str
    reason: str = ""
    evidence: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.stage not in STAGE_NAMES:
            raise ValueError(f"stage must be one of {STAGE_NAMES}; got {self.stage!r}")
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}; got {self.verdict!r}")

    @property
    def ok(self) -> bool:
        """Whether this stage licensed the next one."""
        return self.verdict == "validated"

    @property
    def unexecuted(self) -> bool:
        """The stage did not produce evidence either way -- which an approval must not read as a pass."""
        return self.verdict == "unvalidated"

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "verdict": self.verdict, "reason": self.reason,
                "evidence": [dict(item) for item in self.evidence]}

    def describe(self) -> str:
        return f"{self.stage}: {self.verdict}" + (f" -- {self.reason}" if self.reason else "")


def _finite(values: Any) -> Any:
    import numpy as np

    return np.asarray(values, dtype=float).reshape(-1)


# ── 1. the numerics ───────────────────────────────────────────────────────────────────────────────────────
def numerical_verification(*, steps: Any, errors: Any, expected_order: float, rtol: float = 0.1,
                           name: str = "error") -> StageVerdict:
    """Did the discretisation converge at the order it claims? Three refinements are the minimum that can say.

    ``expected_order`` is a property of the scheme, not of the run: second order for a centred difference, first for
    an upwind flux. The verdict is ``failed`` when the measured order is outside ``rtol`` of it, and ``unvalidated``
    -- not ``failed`` -- when there are too few points to fit one, because a claim that was never measured is not a
    claim that was refuted.
    """
    import numpy as np

    from pinneapple_analysis.numerics.convergence import fit_order

    step_values, error_values = _finite(steps), _finite(errors)
    if step_values.size < 3 or step_values.size != error_values.size:
        return StageVerdict("numerical verification", "unvalidated",
                            f"a convergence order needs at least three refinements with one error each; got "
                            f"{step_values.size} step(s) and {error_values.size} error(s)",
                            ({"steps": step_values.size, "error": "not enough points"},))
    if np.any(~np.isfinite(error_values)) or np.any(error_values <= 0):
        return StageVerdict("numerical verification", "unvalidated",
                            "the errors are not all positive and finite, so there is no order to fit",
                            ({"errors": error_values.tolist()},))
    estimate = fit_order(step_values, error_values, name=name)
    measured = float(estimate.order)
    detail = {"steps": step_values.tolist(), "errors": error_values.tolist(), "measured_order": measured,
              "expected_order": float(expected_order), "r_squared": float(getattr(estimate, "r_squared", float("nan"))),
              "ci95": list(getattr(estimate, "ci95", ()))}
    if abs(measured - float(expected_order)) <= rtol * abs(float(expected_order)):
        return StageVerdict("numerical verification", "validated",
                            f"measured order {measured:.3f} against the {float(expected_order):g} the scheme claims "
                            f"(within {rtol:.0%})", (detail,))
    return StageVerdict("numerical verification", "failed",
                        f"measured order {measured:.3f} against the {float(expected_order):g} the scheme claims: "
                        f"the refinement is not delivering what the discretisation promises", (detail,))


# ── 2. the reality ───────────────────────────────────────────────────────────────────────────────────────
def model_validation(*, evidence: Any = None, predicted: Any = None, measurements: Any = None,
                     acceptance: float = 2.0, unit: str | None = None) -> StageVerdict:
    """Do the numbers agree with **measurements**? A numerical reference is not a measurement, and is refused.

    ``acceptance`` is in standard uncertainties: the mean normalised residual has to be inside it. Pass either an
    :class:`~pinneapple_veriphysics.metrology.Evidence` or the predictions and the measurements they answer.
    """
    from pinneapple_veriphysics.metrology import (
        EXPERIMENTAL,
        Evidence,
        compare,
        require_experimental,
    )

    if evidence is None:
        if predicted is None or measurements is None:
            return StageVerdict("model validation", "unvalidated",
                                "no evidence: pass measurements, or the predictions and the measurements they answer")
        evidence = compare(predicted, measurements, unit=unit)
    elif predicted is not None or measurements is not None:
        raise ValueError("pass either evidence= or predicted= and measurements=, not both")

    items = evidence if isinstance(evidence, (list, tuple)) else [evidence]
    if any(not isinstance(item, Evidence) for item in items):
        raise TypeError("model validation takes Evidence (from metrology.compare), not a number: the source of "
                        "the agreement is the whole question")
    non_experimental = [item for item in items if item.source != EXPERIMENTAL]
    if non_experimental:
        sources = sorted({item.source for item in non_experimental})
        return StageVerdict(
            "model validation", "unvalidated",
            f"{len(non_experimental)} comparison(s) are against {', '.join(sources)} evidence, which is verification: "
            "agreement with another discretisation or a closed form says the code solves its equations, not that "
            "the equations are the right ones. Use numerical_verification for that",
            tuple({"source": item.source, "reference": item.reference, "residual": item.residual}
                  for item in non_experimental))
    try:
        require_experimental(items)
    except Exception as exc:
        return StageVerdict("model validation", "unvalidated", f"the measurement does not support the claim: {exc}",
                            tuple({"reference": item.reference} for item in items))
    residual = max(abs(float(item.residual)) for item in items)
    detail = {"residual_sigma": residual, "acceptance_sigma": float(acceptance),
              "n": sum(len(item.measurements) for item in items),
              "references": [item.reference for item in items]}
    if residual <= acceptance:
        return StageVerdict("model validation", "validated",
                            f"the mean normalised residual is {residual:.2f} sigma against an acceptance of "
                            f"{acceptance:g} sigma, on {detail['n']} measurement(s)", (detail,))
    return StageVerdict("model validation", "failed",
                        f"the mean normalised residual is {residual:.2f} sigma and the acceptance is {acceptance:g}",
                        (detail,))


# ── 3. the use ───────────────────────────────────────────────────────────────────────────────────────────
def application_acceptance(*, verification: Any, validation: Any, use: str,
                           applicability: Any = None, margin: float | None = None) -> StageVerdict:
    """May this be used for ``use``? It takes the two earlier **verdicts**, and refuses anything else.

    ``applicability`` is the answer of an ``ApplicabilityDomain`` for the conditions of the declared use --
    ``(in_domain, distance)`` or a mapping with ``status`` -- and ``margin`` the uncertainty budget the use allows
    in the same units the validation residual was measured in. An acceptance without the two earlier stages is not
    an acceptance: it is a hope with a signature.
    """
    for label, verdict in (("verification", verification), ("validation", validation)):
        if not isinstance(verdict, StageVerdict):
            raise TypeError(
                f"application acceptance takes the {label} StageVerdict, not {type(verdict).__name__}: the three "
                "stages are separate answers and this one is an argument made from the other two")

    if verification.stage != "numerical verification":
        raise ValueError(f"verification= is a {verification.stage!r} verdict, and this stage needs numerical "
                         "verification")
    if validation.stage != "model validation":
        raise ValueError(f"validation= is a {validation.stage!r} verdict, and this stage needs model validation")

    reasons: list[str] = []
    if not verification.ok:
        reasons.append(f"verification is {verification.verdict}")
    if not validation.ok:
        reasons.append(f"validation is {validation.verdict}")
    if reasons:
        return StageVerdict("application acceptance", "failed" if any(
            v.verdict == "failed" for v in (verification, validation)) else "unvalidated",
            f"no acceptance for {use!r}: " + "; ".join(reasons),
            (verification.to_dict(), validation.to_dict()))

    detail: dict[str, Any] = {"use": use, "verification": verification.verdict, "validation": validation.verdict}
    if applicability is not None:
        inside = _in_domain(applicability)
        detail["in_domain"] = inside
        distance = applicability.get("knn_distance") if isinstance(applicability, dict) else None
        if distance is not None:
            detail["distance"] = float(distance)
        if not inside:
            return StageVerdict("application acceptance", "failed",
                                f"the conditions of {use!r} are outside the applicability envelope the model was "
                                "fitted for", (detail,))
    if margin is not None:
        residual = max(float(item.get("residual_sigma", 0.0)) for item in validation.evidence) if validation.evidence else 0.0
        detail["residual_sigma"] = residual
        detail["margin"] = float(margin)
        if residual > float(margin):
            return StageVerdict("application acceptance", "failed",
                                f"the validation residual ({residual:.2f} sigma) is wider than the {float(margin):g} "
                                f"sigma margin {use!r} allows", (detail,))
    return StageVerdict("application acceptance", "validated", f"accepted for {use!r}", (detail,))


def _in_domain(applicability: Any) -> bool:
    """Read ``in_domain`` out of whatever the applicability check returned."""
    if isinstance(applicability, dict):
        if "in_domain" in applicability:
            return bool(applicability["in_domain"])
        return str(applicability.get("status", "")).lower() == "inside"
    if isinstance(applicability, (tuple, list)) and applicability:
        first = applicability[0]
        return bool(first[0]) if isinstance(first, (tuple, list)) else bool(first)
    return bool(applicability)


def chain(**kwargs: Any) -> list[StageVerdict]:
    """The three stages for one case, in order. A shortcut for a report, not a fourth verdict."""
    verification = numerical_verification(**kwargs.pop("verification_arguments", {}))
    validation = model_validation(**kwargs.pop("validation_arguments", {}))
    acceptance = application_acceptance(verification=verification, validation=validation, **kwargs)
    return [verification, validation, acceptance]
