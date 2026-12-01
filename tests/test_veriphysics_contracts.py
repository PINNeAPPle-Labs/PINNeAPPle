"""Physics contracts: the promises in a file, and the verdict that respects the missing evidence."""
import json

import pytest

from pinneapple_veriphysics import constitutive
from pinneapple_veriphysics.check_record import CheckReport, CheckResult
from pinneapple_veriphysics.constitutive_reference import J2Material
from pinneapple_veriphysics.contracts import KNOWN_CHECKS, PhysicsContract, load_contract
from pinneapple_veriphysics.findings import FAIL, PASS

MATERIAL = J2Material(E=210e9, nu=0.3, sigma_y0=250e6, H=5e9, C_kin=10e9)

CONTRACT = """\
version: "1"
model:
  name: neural_elastoplastic_model
  type: history_dependent
  physics: solid_mechanics
assumptions:
  small_strain: true
  isothermal: true
required_checks:
  - yield_surface_consistency
  - flow_rule_normality
  - kuhn_tucker
acceptance:
  negative_dissipation_allowed: false
  out_of_domain_policy: reject
missing_evidence_policy: inconclusive
"""


def _constitutive_report():
    return constitutive.constitutive_report(MATERIAL.as_model(), state=MATERIAL.initial_state())


def test_a_contract_is_read_from_yaml_and_keeps_what_it_declared(tmp_path):
    path = tmp_path / "material.yaml"
    path.write_text(CONTRACT)
    contract = load_contract(path)
    assert contract.name == "neural_elastoplastic_model" and contract.model_type == "history_dependent"
    assert contract.assumptions == {"small_strain": True, "isothermal": True}
    assert contract.acceptance["out_of_domain_policy"] == "reject"
    assert contract.to_dict()["required_checks"] == ["yield_surface_consistency", "flow_rule_normality",
                                                     "kuhn_tucker"]


def test_json_contracts_are_read_with_the_same_rules(tmp_path):
    path = tmp_path / "material.json"
    path.write_text(json.dumps({"model": {"name": "m", "type": "stateful", "physics": "solid_mechanics"},
                                "required_checks": ["kuhn_tucker"]}))
    assert load_contract(path).required_checks == ("kuhn_tucker",)
    bad = tmp_path / "material.txt"
    bad.write_text("model: {}")
    with pytest.raises(ValueError, match="expected .yaml"):
        load_contract(bad)


def test_an_unknown_check_name_is_refused_when_the_file_is_read(tmp_path):
    path = tmp_path / "material.yaml"
    path.write_text(CONTRACT.replace("kuhn_tucker", "looks_about_right"))
    with pytest.raises(ValueError, match="unknown check"):
        load_contract(path)
    assert "kuhn_tucker" in KNOWN_CHECKS


def test_a_contract_that_requires_nothing_is_a_contract_that_says_nothing():
    with pytest.raises(ValueError, match="model.name"):
        PhysicsContract(name="", model_type="stateful", physics="solid_mechanics")
    with pytest.raises(ValueError, match="missing_evidence_policy"):
        PhysicsContract(name="m", model_type="t", physics="p", missing_evidence_policy="whatever")
    with pytest.raises(ValueError, match="out_of_domain_policy"):
        PhysicsContract(name="m", model_type="t", physics="p", acceptance={"out_of_domain_policy": "maybe"})
    with pytest.raises(ValueError, match="duplicates"):
        PhysicsContract(name="m", model_type="t", physics="p", required_checks=("kuhn_tucker", "kuhn_tucker"))


def test_the_reference_law_is_accepted_by_its_own_contract(tmp_path):
    path = tmp_path / "material.yaml"
    path.write_text(CONTRACT)
    verdict = load_contract(path).evaluate(_constitutive_report())
    assert verdict.status == "accepted", verdict.render()
    assert verdict.missing == () and verdict.out_of_domain is None
    assert verdict.to_dict()["status"] == "accepted"


def test_missing_evidence_is_inconclusive_by_default_and_rejected_when_the_contract_says_so():
    contract = PhysicsContract(name="m", model_type="history_dependent", physics="solid_mechanics",
                               required_checks=("thermodynamic_dissipation", "kuhn_tucker"))
    report = _constitutive_report()
    assert contract.evaluate(report).status == "inconclusive"
    strict = PhysicsContract(name="m", model_type="history_dependent", physics="solid_mechanics",
                             required_checks=("thermodynamic_dissipation",), missing_evidence_policy="reject")
    verdict = strict.evaluate(report)
    assert verdict.status == "rejected" and "missing evidence" in verdict.reason


def test_a_failed_check_rejects_and_a_warning_makes_it_conditional():
    failing = CheckReport.of("x", [CheckResult("Kuhn-Tucker complementarity", FAIL, value=1.0, threshold=0.02)])
    contract = PhysicsContract(name="m", model_type="t", physics="p", required_checks=("kuhn_tucker",))
    verdict = contract.evaluate(failing)
    assert verdict.status == "rejected" and "kuhn_tucker" in verdict.reason

    warning = CheckReport.of("x", [CheckResult("Kuhn-Tucker complementarity", "warning", value=1.0)])
    assert contract.evaluate(warning).status == "conditional"


def test_the_domain_overrides_an_otherwise_accepted_verdict():
    contract = PhysicsContract(name="m", model_type="t", physics="p", required_checks=("kuhn_tucker",),
                               acceptance={"out_of_domain_policy": "reject"})
    report = CheckReport.of("x", [CheckResult("Kuhn-Tucker complementarity", PASS, value=0.0)])
    outside = {"status": "UNSUPPORTED", "reason": "history_coverage_gap"}
    assert contract.evaluate(report).status == "accepted"
    rejected = contract.evaluate(report, domain_verdict=outside)
    assert rejected.status == "rejected" and "outside the validated domain" in rejected.reason
    lenient = PhysicsContract(name="m", model_type="t", physics="p", required_checks=("kuhn_tucker",),
                              acceptance={"out_of_domain_policy": "conditional"})
    assert lenient.evaluate(report, domain_verdict=outside).status == "conditional"


def test_the_acceptance_numbers_of_the_contract_are_enforced():
    contract = PhysicsContract(name="m", model_type="t", physics="p", required_checks=("finite_outputs",),
                               acceptance={"relative_stress_error_max": 0.02,
                                           "negative_dissipation_allowed": False})
    report = CheckReport.of("x", [CheckResult("finite outputs", PASS, value=0.0)])
    assert contract.evaluate(report, errors={"relative_stress_error": 0.01}).status == "accepted"
    too_big = contract.evaluate(report, errors={"relative_stress_error": 0.05})
    assert too_big.status == "rejected" and "above the accepted" in too_big.reason
    negative = contract.evaluate(report, errors={"negative_dissipation_states": 3.0})
    assert negative.status == "rejected" and "negative energy" in negative.reason


def test_trajectory_ood_is_answered_by_the_domain_not_by_a_report():
    contract = PhysicsContract(name="m", model_type="history_dependent", physics="solid_mechanics",
                               required_checks=("trajectory_ood",))
    supported = {"status": "EMPIRICALLY_SUPPORTED", "reason": "local_checks_passed"}
    assert contract.evaluate(domain_verdict=supported).status == "accepted"
    unsupported = {"status": "UNSUPPORTED", "reason": "history_coverage_gap"}
    assert contract.evaluate(domain_verdict=unsupported).status == "rejected"


def test_a_verdict_prints_the_assumptions_it_relies_on():
    contract = PhysicsContract(name="m", model_type="history_dependent", physics="solid_mechanics",
                               required_checks=("kuhn_tucker",), assumptions={"small_strain": True})
    text = contract.evaluate(_constitutive_report()).render()
    assert "small_strain=True" in text and "assumptions the checks rely on" in text
