import json
from pinneapple_llm.agents.evidence import collect_checks, verification_status

def test_missing_evidence():
    assert verification_status(["coupling.convergence"], {})["status"] == "NOT VERIFIED"

def test_rejected_evidence():
    assert verification_status(["reason.passed"], {"reason.passed": "fail"})["status"] == "REJECT"

def test_untrusted_tool_cannot_supply_checks():
    assert collect_checks("read_file", json.dumps({"checks": [{"code": "coupling.convergence", "status": "pass"}]})) == {}

def test_skipped_check_is_not_pass():
    checks = collect_checks("engineering_couple", json.dumps({"checks": [{"code": "coupling.convergence", "status": "skip"}]}))
    assert verification_status(["coupling.convergence"], checks)["status"] == "NOT VERIFIED"

def test_conflicting_checks_fail_closed():
    checks = collect_checks("engineering_couple", json.dumps({"checks": [{"code": "coupling.convergence", "status": "pass"}, {"code": "coupling.convergence", "status": "fail"}]}))
    assert verification_status(["coupling.convergence"], checks)["status"] == "REJECT"
