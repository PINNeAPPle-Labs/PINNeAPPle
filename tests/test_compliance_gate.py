"""The compliance program (F0-F6): the classifier, the scan triage, the profile, the SBOM and the exceptions.

The scripts are imported by path, the same way the licensing tests import theirs, so a test breaks when the
module is moved rather than when the package changes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPLIANCE = ROOT / "scripts" / "compliance"
sys.path.insert(0, str(COMPLIANCE))

import commercial_profile  # noqa: E402
import policy  # noqa: E402
import provenance  # noqa: E402
import release_exceptions  # noqa: E402
import sbom  # noqa: E402
import scan_report  # noqa: E402
import third_party  # noqa: E402


# ---------------------------------------------------------------- the classifier
@pytest.mark.parametrize("text,category", [
    ("MIT", "permissive"),
    ("BSD-3-Clause", "permissive"),
    ("Apache Software License", "permissive"),
    ("Apache Public License 2.0", "permissive"),
    ("MIT AND Apache-2.0 AND OFL-1.1", "permissive"),
    ("Python Software Foundation License", "permissive"),
    ("GPL-3.0-only", "strong-copyleft"),
    ("GNU General Public License v2 or later (GPLv2+)", "strong-copyleft"),
    ("GNU General Public License v3 (GPLv3)", "strong-copyleft"),
    ("AGPL-3.0-or-later", "network-copyleft"),
    ("LGPL-3.0-or-later", "weak-copyleft"),
    ("MPL-2.0 AND MIT", "weak-copyleft"),
    ("Apache-2.0 OR GPL-3.0-only", "permissive"),
    ("MIT,CC-BY-4.0,Apache-2.0", "permissive"),
    ("LicenseRef-ENPL", "non-commercial"),
    ("CC-BY-NC-4.0", "non-commercial"),
    ("BUSL-1.1", "commercial-restriction"),
    ("LicenseRef-TOST-1.0", "permissive"),
    ("LicenseRef-Commercial", "proprietary"),
    ("", "unknown"),
    ("a licence nobody classified", "unknown"),
])
def test_the_classes_the_policy_uses(text, category):
    assert policy.classify(text) == category


def test_a_with_exception_does_not_change_the_base_licence():
    assert policy.classify("Apache-2.0 WITH LLVM-exception") == "permissive"
    assert policy.classify("GPL-2.0-only WITH Classpath-exception-2.0") == "strong-copyleft"


# ---------------------------------------------------------------- commercial decisions
def test_permissive_is_allowed_and_unknown_is_blocked():
    assert policy.decide("MIT", "bundled").decision == "allowed"
    assert policy.decide("something custom", "bundled").decision == "blocked"
    assert policy.decide("", "bundled").decision == "blocked"


def test_strong_copyleft_is_blocked_bundled_and_conditional_only_at_arms_length():
    assert policy.decide("GPL-3.0-only", "bundled").decision == "blocked"
    assert policy.decide("GPL-3.0-only", "separate-process").decision == "conditional"
    assert policy.decide("GPL-3.0-only", "optional-dependency").decision == "conditional"
    assert policy.decide("AGPL-3.0-only", "optional-dependency").decision == "conditional"


def test_weak_copyleft_is_conditional_unless_it_is_modified():
    assert policy.decide("LGPL-3.0-or-later", "bundled").decision == "conditional"
    assert policy.decide("LGPL-3.0-or-later", "modified").decision == "blocked"


def test_non_commercial_and_source_available_are_blocked_in_every_usage():
    for licence in ("LicenseRef-ENPL", "CC-BY-NC-4.0", "BUSL-1.1"):
        for usage in policy.USAGES:
            if usage == "own":
                continue
            assert policy.decide(licence, usage).decision == "blocked", (licence, usage)


def test_own_code_is_not_blocked_by_its_own_licence():
    assert policy.decide("LicenseRef-Proprietary", "own", own=True).decision == "allowed"


def test_tost_is_allowed_after_the_recorded_legal_decision():
    # docs/compliance/LEGAL_DECISIONS.md section 2: approved with conditions, own interoperability code only
    assert policy.decide("LicenseRef-TOST-1.0", "own", own=True).decision == "allowed"


def test_operations_separate_execution_from_distribution():
    # docs/compliance/INTERIM_LICENSING_POLICY.md: GPL permits commercial execution, not combined distribution
    assert policy.operation_decision("GPL-3.0-only", "internal-commercial", component="jaxfluids").decision == "allowed"
    assert policy.operation_decision("GPL-3.0-only", "in-process", component="jaxfluids").decision == "blocked"
    assert policy.operation_decision("GPL-3.0-only", "binary-redistribution", component="jaxfluids").decision == "blocked"
    assert policy.operation_decision("GPL-3.0-only", "hosted-saas", component="openfoam").decision == "allowed"
    assert policy.operation_decision("GPL-3.0-only", "separate-process", component="openfoam").decision == "allowed"
    assert policy.operation_decision("GPL-2.0-or-later", "combined-work", component="calculix").decision == "blocked"
    assert policy.operation_decision("LicenseRef-ENPL", "internal-commercial", component="emmiai-noether").decision == "blocked"
    assert policy.operation_decision("LicenseRef-ENPL", "research", component="emmiai-noether").decision == "allowed"
    assert policy.operation_decision("Apache-2.0", "hosted-saas").decision == "allowed"


# ---------------------------------------------------------------- the scan report and its triage
def _scan(path: str, matches: list[dict]) -> dict:
    return {"path": path, "license_detections": [{"license_expression": matches[0]["license_expression"],
                                                  "matches": matches}]}


def _match(expression: str, *, relevance: float, length: int, rule: str, line: int = 1) -> dict:
    return {"license_expression": expression, "license_expression_spdx": expression,
            "rule_relevance": relevance, "matched_length": length, "score": relevance,
            "rule_identifier": rule, "start_line": line, "end_line": line}


def test_a_bare_word_match_is_not_a_licence_finding():
    files = [_scan("scripts/policy.py", [_match("gpl-2.0", relevance=50, length=1, rule="gpl_bare_word_only.RULE")])]
    report = scan_report.build_report(files, {})
    assert report["findings"] == []
    assert report["summary"]["keyword_only_detections"] == 1


def test_a_real_gpl_header_is_blocked_and_a_mit_header_is_allowed():
    files = [_scan("src/gpl.py", [_match("gpl-3.0", relevance=100, length=120, rule="gpl-3.0_1.RULE")]),
             _scan("src/mit.py", [_match("mit", relevance=100, length=140, rule="mit_1.RULE")])]
    report = scan_report.build_report(files, {})
    by_path = {f["path"]: f for f in report["findings"]}
    assert by_path["src/gpl.py"]["effective_verdict"] == "blocked"
    assert by_path["src/mit.py"]["effective_verdict"] == "allowed"
    assert scan_report.check(report, []) != []


def test_a_triaged_finding_is_waived_and_a_stale_triage_entry_is_a_problem():
    files = [_scan("src/gpl.py", [_match("gpl-3.0", relevance=100, length=120, rule="gpl-3.0_1.RULE")])]
    triage = [{"path": "src/gpl.py", "licence": "GPL-3.0-only", "reason": "test fixture", "approved_by": "x",
               "date": "2026-12-15"}]
    report = scan_report.build_report(files, {}, triage)
    assert report["findings"][0]["effective_verdict"] == "waived"
    assert scan_report.check(report, triage) == []
    stale = [{"path": "src/not-there.py", "reason": "gone", "approved_by": "x", "date": "2026-12-15"}]
    assert any("stale triage" in p for p in scan_report.check(report, stale))


# ---------------------------------------------------------------- provenance
def test_notice_blocks_are_parsed_with_their_file_and_copyright():
    text = ("intro\n\npinneapple_x.py\n  Adapted from Thing, Copyright (c) A Person, MIT License.\n")
    blocks = provenance.parse_notice(text)
    assert blocks[0]["file"] == "pinneapple_x.py"
    assert blocks[0]["has_copyright"] and "MIT" in blocks[0]["licences"]


def test_a_ledger_commit_is_a_hash_only_when_it_looks_like_one():
    src = provenance._source_record({"project": "x", "url": "u", "commit": "a1b2c3d4", "licenses": ["MIT"],
                                    "policy": "adapt", "findings": []})
    assert src["commit_is_hash"]
    src = provenance._source_record({"project": "x", "url": "u", "commit": "see docs", "licenses": ["MIT"],
                                    "policy": "adapt", "findings": []})
    assert not src["commit_is_hash"]


def test_the_committed_provenance_registry_has_no_problem():
    reg = provenance.build_registry()
    assert reg["problems"] == []
    by_name = {r["name"]: r for r in reg["scientific_implementations"]}
    assert by_name["Gmsh mesher bindings"]["provenance_status"] == "verified"
    assert by_name["Gmsh mesher bindings"]["artifact_sha256"].startswith("f6649b3e")
    assert by_name["CalculiX external solver backend"]["provenance_status"] == "verified"
    assert by_name["Noether model bridge"]["provenance_status"] == "verified"
    assert by_name["AB-UPT pretrained weights"]["provenance_status"] == "verified"
    assert by_name["UsdPhysics schema export"]["legal_review"]["decision"] == "approved-with-conditions"
    assert reg["summary"]["ledger_sources"] >= 50
    assert reg["summary"]["verified"] >= 1


# ---------------------------------------------------------------- the commercial profile
def test_no_package_imports_a_gpl_dependency_at_module_level():
    profile = commercial_profile.load_profile()
    forbidden = profile["controls"]["forbidden_top_level_imports"]
    assert commercial_profile.top_level_imports(ROOT, forbidden) == []


def test_the_noether_guard_and_pin_are_in_the_tree():
    profile = commercial_profile.load_profile()
    assert commercial_profile.check_guards(profile, ROOT) == []
    assert commercial_profile.check_pins(profile, ROOT) == []


def test_the_committed_profile_passes_its_own_check():
    profile = commercial_profile.load_profile()
    report = commercial_profile.build(profile, ROOT, sys.executable)
    assert report["problems"] == []
    assert report["runtime_probe"]["ok"] is True


def test_the_noether_and_jaxfluids_extras_are_not_commercial_ready():
    profile = commercial_profile.load_profile()
    extras = commercial_profile.extras_verdicts(profile, ROOT)["extras"]
    assert extras["noether"]["verdict"] == "blocked"
    assert extras["jaxfluids"]["verdict"] != "allowed"


# ---------------------------------------------------------------- SBOM
def _synthetic_inventory() -> dict:
    return {
        "repository": {"name": "pinneapple", "version": "1.0.2", "licence": "Apache-2.0"},
        "environment": {"python": "3.11", "observed": True},
        "direct_dependencies": {"core": [{"name": "numpy"}], "viz": [{"name": "plotly"}]},
        "transitive_dependencies": {
            "packages": [
                {"name": "numpy", "normalised_name": "numpy", "version": "2.0", "licence": "BSD-3-Clause",
                 "direct": True, "transitive": False, "scopes": ["core"], "requires": ["typing-extensions"]},
                {"name": "plotly", "normalised_name": "plotly", "version": "6.0", "licence": "MIT",
                 "direct": True, "transitive": False, "scopes": ["viz"], "requires": []},
                {"name": "typing-extensions", "normalised_name": "typing-extensions", "version": "4.8",
                 "licence": "PSF-2.0", "direct": False, "transitive": True, "scopes": [],
                 "requires": []},
            ],
            "summary": {"declared_not_installed": []},
        },
    }


def test_the_sbom_documents_are_valid_in_both_formats():
    inv = _synthetic_inventory()
    spdx = sbom._build_spdx(inv, "2026-12-15T00:00:00Z")
    cdx = sbom._build_cdx(inv, "2026-12-15T00:00:00Z")
    assert sbom.validate_spdx(spdx) == []
    assert sbom.validate_cdx(cdx) == []
    assert len(spdx["packages"]) == 4                      # root + three components
    assert {p["name"] for p in spdx["packages"]} >= {"numpy", "plotly", "typing-extensions"}
    assert sbom.check_documents(spdx, cdx, inv) == []


def test_an_sbom_with_the_wrong_version_is_caught():
    inv = _synthetic_inventory()
    spdx = sbom._build_spdx(inv, "2026-12-15T00:00:00Z")
    cdx = sbom._build_cdx(inv, "2026-12-15T00:00:00Z")
    inv["repository"]["version"] = "9.9.9"
    assert any("does not match" in p for p in sbom.check_documents(spdx, cdx, inv))


# ---------------------------------------------------------------- exceptions and release blocking
def test_an_exception_must_be_complete_and_not_expired(tmp_path):
    path = tmp_path / "exceptions.json"
    path.write_text(json.dumps({"schema": release_exceptions.SCHEMA, "entries": [
        {"id": "EXC-1", "component": "x", "scope": "commercial", "reason": "r", "approved_by": "a",
         "approved_on": "2026-01-01", "expires_on": "2999-01-01"}]}), encoding="utf-8")
    assert release_exceptions.problems(path) == []
    assert release_exceptions.covers("x", "commercial", path)
    path.write_text(json.dumps({"schema": release_exceptions.SCHEMA, "entries": [
        {"id": "EXC-1", "component": "x", "scope": "commercial", "reason": "r", "approved_by": "a",
         "approved_on": "2020-01-01", "expires_on": "2020-02-01"}]}), encoding="utf-8")
    assert any("expired" in p for p in release_exceptions.problems(path))
    assert not release_exceptions.covers("x", "commercial", path)


def test_the_third_party_registry_agrees_with_the_tree():
    reg = third_party.build_registry()
    assert reg["problems"] == []
    assert reg["summary"]["entries"] > 100
