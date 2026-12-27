"""Malformed report metadata should produce diagnostics without executing models."""

import builtins
import json

import pytest

from pinneapple_analysis.validation import schema
from pinneapple_analysis.validation.report_artifact import REPORT_SCHEMA, check_report


@pytest.fixture(params=["schema", "fallback"])
def validator_mode(request, monkeypatch):
    if request.param == "schema":
        pytest.importorskip("jsonschema")
    else:
        original = builtins.__import__

        def without_jsonschema(name, *args, **kwargs):
            if name == "jsonschema":
                raise ImportError("optional dependency absent")
            return original(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", without_jsonschema)
    return request.param


@pytest.fixture
def valid_report():
    return {
        "schema": "validation-report/v1",
        "model": "opaque",
        "problem": "opaque",
        "level": "quick",
        "decision": "warn",
        "trust_decision": "REVIEW",
        "verdict": "opaque",
        "credibility": {
            key: {"level": 0, "meaning": "opaque", "checks": []} for key in schema.FACTORS
        },
        "checks": [{
            "id": "method.status", "factor": "code_verification", "status": "not-applicable",
            "summary": "opaque metadata", "critical": False,
        }],
        "provenance": {
            "library_version": "opaque", "level": "quick", "source": "opaque",
            "model_hash": None, "data_hash": None, "physics": {},
        },
    }


@pytest.mark.parametrize("root", [None, [], [True], "opaque", 17, True])
def test_decoded_nonobject_root_returns_diagnostics(tmp_path, root, validator_mode):
    file = tmp_path / "report.json"
    file.write_text(json.dumps(root), encoding="utf-8")
    assert any("<root>" in error for error in check_report(file))


@pytest.mark.parametrize("root", [None, [], 42, True])
def test_direct_nonobject_root_returns_diagnostics(root, validator_mode):
    assert any("<root>" in error for error in check_report(root))


@pytest.mark.parametrize("bad", [None, 7, {}, {"x": "y"}, "", "x", True])
def test_nonarray_checks_returns_diagnostics(valid_report, bad, validator_mode):
    valid_report["checks"] = bad
    assert any("checks" in error for error in check_report(valid_report))


@pytest.mark.parametrize("bad", [None, 7, [], "x", True])
def test_nonobject_check_returns_diagnostics(valid_report, bad, validator_mode):
    valid_report["checks"] = [bad]
    assert any("checks/0" in error for error in check_report(valid_report))


@pytest.mark.parametrize("bad", [None, 7, [], {}, True])
def test_nonstring_check_id_returns_diagnostics(valid_report, bad, validator_mode):
    valid_report["checks"][0]["id"] = bad
    assert any("checks/0/id" in error for error in check_report(valid_report))


@pytest.mark.parametrize("field", ["decision", "trust_decision"])
@pytest.mark.parametrize("bad", [None, 1, True, [], ["warn"], {}, {"x": "y"}])
def test_nonstring_decision_metadata_returns_diagnostics(
    valid_report, field, bad, validator_mode
):
    valid_report[field] = bad
    assert any(field in error for error in check_report(valid_report))


def test_valid_report_and_decision_pairs_unchanged(valid_report, validator_mode):
    for decision, trust in schema.DECISIONS.items():
        valid_report.update(decision=decision, trust_decision=trust)
        assert check_report(valid_report) == []


def test_unknown_id_and_decision_mismatch_remain_diagnostic(valid_report, validator_mode):
    valid_report["checks"][0]["id"] = "invented.check"
    valid_report["trust_decision"] = "REJECT"
    errors = check_report(valid_report)
    assert any("unknown check id 'invented.check'" in error for error in errors)
    assert "trust_decision does not match decision" in errors


def test_bad_row_does_not_hide_other_diagnostics(valid_report, validator_mode):
    wrong_factor = dict(valid_report["checks"][0], factor="robustness")
    valid_report["checks"] = [None, wrong_factor]
    valid_report["trust_decision"] = "REJECT"
    errors = check_report(valid_report)
    assert any("checks/0" in error for error in errors)
    assert any("the vocabulary says 'code_verification'" in error for error in errors)
    assert "trust_decision does not match decision" in errors


def test_invalid_collection_does_not_hide_decision_diagnostic(valid_report, validator_mode):
    valid_report["checks"] = None
    valid_report["trust_decision"] = "REJECT"
    errors = check_report(valid_report)
    assert any("checks" in error for error in errors)
    assert "trust_decision does not match decision" in errors


def test_missing_check_id_and_required_root_field_remain_diagnostic(valid_report, validator_mode):
    del valid_report["checks"][0]["id"]
    del valid_report["provenance"]
    errors = check_report(valid_report)
    assert any("id" in error for error in errors)
    assert any("provenance" in error for error in errors)


def test_jsonschema_diagnostics_preserved_for_valid_shaped_rows(valid_report):
    jsonschema = pytest.importorskip("jsonschema")
    valid_report["checks"][0]["status"] = "invalid"
    expected = [
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in jsonschema.Draft202012Validator(REPORT_SCHEMA).iter_errors(valid_report)
    ]
    assert expected
    assert check_report(valid_report) == expected


def test_jsonschema_diagnostics_preserved_for_malformed_rows(valid_report):
    jsonschema = pytest.importorskip("jsonschema")
    valid_report["checks"] = [None, {"id": 8}]
    expected = [
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in jsonschema.Draft202012Validator(REPORT_SCHEMA).iter_errors(valid_report)
    ]
    assert expected
    assert check_report(valid_report) == expected


def test_invalid_json_syntax_remains_a_decode_error(tmp_path, validator_mode):
    file = tmp_path / "report.json"
    file.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        check_report(file)


def test_valid_json_path_and_report_object_are_unchanged(tmp_path, valid_report, validator_mode):
    file = tmp_path / "valid.json"
    file.write_text(json.dumps(valid_report), encoding="utf-8")

    class ReportObject:
        def to_dict(self):
            return valid_report

    assert check_report(file) == []
    assert check_report(ReportObject()) == []


def test_report_object_with_nonobject_dict_returns_diagnostics(validator_mode):
    class MalformedReport:
        def to_dict(self):
            return None

    assert any("<root>" in error for error in check_report(MalformedReport()))


@pytest.mark.parametrize("decision", ["", "invented"])
def test_unknown_decision_is_not_accepted(valid_report, decision, validator_mode):
    valid_report["decision"] = decision
    assert any("decision" in error for error in check_report(valid_report))
