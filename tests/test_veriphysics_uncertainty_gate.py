"""The bridge from a measured uncertainty to the evidence a validation case decides with."""
import json

import numpy as np
import pytest

from pinneapple_analysis.uncertainty.framework import UQAcceptance, UQFramework
from pinneapple_veriphysics.uncertainty_gate import (
    applicability_from_assessment,
    checks_from_assessment,
    gate_from_assessment,
)
from pinneapple_veriphysics.usecase import ValidationProfile
from pinneapple_veriphysics.validation_case import ModelVersion, ProblemRef, ValidationCase


def f(x):
    return np.sin(2.0 * np.asarray(x, dtype=float)) + 0.2 * np.asarray(x, dtype=float)


class Model:
    def __call__(self, X):
        return f(np.asarray(X, dtype=float))


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(2)
    X_cal = rng.uniform(-1, 1, (600, 1))
    X_test = rng.uniform(-0.95, 0.95, (500, 1))
    X_ref = rng.uniform(-1, 1, (600, 1))
    return UQFramework.fit(method="conformal", model=Model(), X_cal=X_cal,
                           y_cal=f(X_cal) + rng.normal(0, 0.1, X_cal.shape), X_ref=X_ref, level=0.9), \
        X_test, f(X_test) + rng.normal(0, 0.1, X_test.shape)


def _case():
    profile = ValidationProfile(name="screening", objective="industrial", primary_metric="u",
                                target_error_pct=10, reference_evidence=("numerical reference",),
                                decision="use it for screening")
    return ValidationCase.open(profile=profile, model=ModelVersion("surrogate", "v1", checkpoint_sha256="abc"),
                               problem=ProblemRef("sine"), requested_use="screening", actor="analyst")


def test_checks_name_the_criteria_that_were_measured(fitted):
    fw, X, y = fitted
    a = fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5, max_mean_width=1.0, max_ece=0.5))
    checks = {c.name: c for c in checks_from_assessment(a)}
    assert {"uq.coverage", "uq.width", "uq.calibration", "uq.domain"} <= set(checks)
    assert checks["uq.coverage"].value == pytest.approx(a.coverage["lower_bound"])
    assert checks["uq.coverage"].status == "pass"
    assert checks["uq.width"].threshold == 1.0 and checks["uq.calibration"].threshold == 0.5


def test_a_limit_the_caller_did_not_state_is_not_measured(fitted):
    fw, X, y = fitted
    a = fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5))
    names = {c.name for c in checks_from_assessment(a)}
    assert "uq.coverage" in names and "uq.width" not in names and "uq.calibration" not in names


def test_the_domain_check_without_a_criterion_is_a_warning_and_has_no_verdict(fitted):
    fw, X, y = fitted
    gate = gate_from_assessment(fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5)))
    domain = next(c for c in gate.checks if c.name == "uq.domain")
    assert domain.status == "warning" and domain.value is not None and domain.threshold is None
    verdicts = {v.check_id: v for v in gate.check_verdicts()}
    assert verdicts["uq.domain"].passed is None
    assert verdicts["uq.coverage"].passed is True


def test_a_refused_measurement_carries_into_the_case_as_a_failed_check(fitted):
    fw, X, y = fitted
    gate = gate_from_assessment(fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.99)),
                                subject="u at the inlet")
    assert not gate.approved and gate.status == "fail"
    case = gate.case(_case(), actor="analyst")
    assessment = case.assess()
    assert assessment.status == "failed"
    assert any(f.rule == "VP-CHECK-FAIL" and "uq.coverage" in f.what_happened for f in assessment.findings)
    assert any(f.rule == "VP-UQ-UNCALIBRATED" for f in assessment.findings)


def test_an_accepted_measurement_enters_the_case_calibrated(fitted):
    fw, X, y = fitted
    gate = gate_from_assessment(fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5)), subject="u")
    assert gate.approved and gate.status in ("pass", "warning")
    assert gate.evidence.calibrated is True
    case = gate.case(_case(), actor="analyst")
    assert case.uncertainty is not None and case.uncertainty.calibrated
    assert case.uncertainty.coverage == pytest.approx(gate.evidence.coverage)
    assert not any(f.rule == "VP-UQ-UNCALIBRATED" for f in case.assess().findings)
    assert not any(f.rule == "VP-UQ-MISSING" for f in case.assess().findings)


def test_the_scope_of_use_says_what_the_width_may_be_quoted_for(fitted):
    fw, X, y = fitted
    accepted = gate_from_assessment(fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5)))
    uses = {u.use: u for u in accepted.scope.uses}
    assert any("quote an interval" in name and u.ok for name, u in uses.items())
    assert any(u.precondition and u.ok for u in accepted.scope.uses)
    refused = gate_from_assessment(fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.99)))
    assert not any("quote an interval" in u.use and u.ok for u in refused.scope.uses)


def test_applicability_facts_carry_the_verified_ranges_and_the_share_outside(fitted):
    fw, X, y = fitted
    outside = np.full((20, 1), 3.0)
    a = fw.assess(np.concatenate([X, outside]), np.concatenate([y, f(outside)]),
                  ood_labels=np.concatenate([np.zeros(len(X), bool), np.ones(20, bool)]))
    facts = applicability_from_assessment(a, requested_condition="u at the inlet")
    assert facts.checked and facts.requested_condition == "u at the inlet"
    assert facts.verified_ranges and facts.verified_ranges[0][0] == "x0"
    assert any("outside the reference domain" in note for note in facts.notes)
    domain_check = next(c for c in checks_from_assessment(a) if c.name == "uq.domain")
    assert domain_check.value > 0.0


def test_no_domain_is_recorded_as_not_checked(fitted):
    fw, X, y = fitted
    bare = UQFramework(head=fw.head, method="conformal", level=0.9)
    a = bare.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5))
    assert a.ood is None
    assert any(c.name == "uq.domain" and c.status == "not run" for c in checks_from_assessment(a))
    assert applicability_from_assessment(a).checked is False


def test_the_gate_record_is_json_safe_and_renderable(fitted):
    fw, X, y = fitted
    gate = gate_from_assessment(fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5)), subject="u")
    d = json.loads(json.dumps(gate.to_dict()))
    assert d["subject"] == "u" and d["status"] == gate.status and d["assessment"]["method"] == "conformal"
    assert "Uncertainty gate" in gate.render() and "uq.coverage" in gate.render()


def test_a_plain_mapping_is_accepted_as_the_record(fitted):
    fw, X, y = fitted
    record = json.loads(json.dumps(fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5)).to_dict()))
    gate = gate_from_assessment(record)
    assert gate.approved and gate.evidence.method == "conformal"


def test_a_rejection_no_check_captured_is_still_carried(fitted):
    fw, X, y = fitted
    a = fw.assess(X, y, acceptance=UQAcceptance(min_coverage=0.5))
    tampered = a.to_dict()
    tampered["verdict"] = {**tampered["verdict"], "approved": False, "reasons": ["something else"]}
    names = {c.name for c in checks_from_assessment(tampered)}
    assert "uq.verdict" in names
