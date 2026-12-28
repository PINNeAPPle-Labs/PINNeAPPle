"""Passive envelope fixtures; none of the records represent actual measurements."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from pinneapple_core.report_envelope import (
    ReportEnvelopeV1,
    same_declared_comparison_identity,
    validate_report_envelope,
)


def metric(metric_id="example-metric", status="PASS", value=0, unit="1"):
    return {"metric_id": metric_id, "status": status, "value": value, "unit": unit}


def report():
    return {
        "envelope_version": 1,
        "report_id": "example-report",
        "suite_id": "example-suite",
        "artifact_id": "example-artifact",
        "comparison_id": "example-context",
        "status": "PASS",
        "cases": [{"case_id": "example-case", "status": "PASS", "metrics": [metric()]}],
        "metrics": [metric()],
    }


def at(document, path):
    for key in path:
        document = document[key]
    return document


def test_documented_inert_example_and_zero_are_distinct():
    doc = (
        Path(__file__).resolve().parents[1] / "docs/dev/PHYSICS_AI_EFFICIENCY_REPORT_ENVELOPE.md"
    ).read_text(encoding="utf-8")
    example = json.loads(doc.split("```json\n", 1)[1].split("\n```", 1)[0])
    missing = validate_report_envelope(example)
    zero = validate_report_envelope(report())
    assert missing.status == "NOT_RUN"
    assert missing.comparison_id is None
    assert missing.cases[0].metrics[0].value is None
    assert all(row.value is None for row in missing.metrics)
    assert zero.cases[0].metrics[0].value == 0
    assert type(zero.metrics[0].value) is int
    assert json.loads(missing.model_dump_json()) == example
    assert json.loads(zero.model_dump_json()) == report()


@pytest.mark.parametrize("value", [-1, 1.5, -0.0, 10**400, 2**53 + 1])
def test_finite_values_are_not_coerced_or_rounded(value):
    item = report()
    item["metrics"][0]["value"] = value
    parsed = validate_report_envelope(item)
    out = json.loads(parsed.model_dump_json())["metrics"][0]["value"]
    assert out == value
    assert type(out) is type(value)


@pytest.mark.parametrize(
    "path,key,value",
    [
        ((), "envelope_version", True),
        ((), "envelope_version", 1.0),
        ((), "envelope_version", "1"),
        ((), "envelope_version", 2),
        ((), "report_id", ""),
        ((), "suite_id", " \t"),
        ((), "suite_id", "\u2003"),
        ((), "artifact_id", 1),
        ((), "comparison_id", False),
        ((), "comparison_id", ""),
        ((), "comparison_id", " \n"),
        ((), "status", "NOT_APPLICABLE"),
        ((), "status", True),
        ((), "cases", {}),
        ((), "metrics", None),
        (("cases", 0), "case_id", " "),
        (("cases", 0), "metrics", (metric(),)),
        (("cases", 0), "status", "FAIL"),
        (("metrics", 0), "metric_id", ""),
        (("metrics", 0), "unit", None),
        (("metrics", 0), "unit", " \t"),
        (("metrics", 0), "unit", "\u00a0"),
        (("metrics", 0), "unit", 1),
        (("metrics", 0), "value", float("nan")),
        (("metrics", 0), "value", float("inf")),
        (("metrics", 0), "value", -float("inf")),
        (("metrics", 0), "value", True),
        (("metrics", 0), "value", False),
        (("metrics", 0), "value", "0"),
        (("metrics", 0), "value", None),
        (("cases", 0, "metrics", 0), "value", True),
        (("cases", 0, "metrics", 0), "value", float("inf")),
    ],
)
def test_invalid_field(path, key, value):
    item = report()
    at(item, path)[key] = value
    with pytest.raises(ValidationError):
        validate_report_envelope(item)


@pytest.mark.parametrize(
    "path,key",
    [
        ((), "envelope_version"),
        ((), "report_id"),
        ((), "suite_id"),
        ((), "artifact_id"),
        ((), "comparison_id"),
        ((), "status"),
        ((), "metrics"),
        ((), "cases"),
        (("cases", 0), "metrics"),
        (("cases", 0), "case_id"),
        (("cases", 0), "status"),
        (("metrics", 0), "unit"),
        (("metrics", 0), "value"),
        (("metrics", 0), "metric_id"),
        (("metrics", 0), "status"),
    ],
)
def test_no_implicit_defaults(path, key):
    item = report()
    del at(item, path)[key]
    with pytest.raises(ValidationError):
        validate_report_envelope(item)


@pytest.mark.parametrize("path", [(), ("cases", 0), ("metrics", 0), ("cases", 0, "metrics", 0)])
def test_unknown_keys_rejected(path):
    item = report()
    at(item, path)["unknown"] = "unrecognized field"
    with pytest.raises(ValidationError):
        validate_report_envelope(item)


@pytest.mark.parametrize("path", [("cases",), ("metrics",), ("cases", 0, "metrics")])
def test_duplicate_ids_rejected_even_if_other_fields_differ(path):
    item = report()
    rows = at(item, path)
    duplicate = deepcopy(rows[0])
    if path == ("cases",):
        duplicate["metrics"] = [metric("different")]
    else:
        duplicate["unit"] = "other"
    rows.append(duplicate)
    with pytest.raises(ValidationError, match="duplicate"):
        validate_report_envelope(item)


def test_ids_scoped_by_case_and_report():
    item = report()
    item["cases"].append({"case_id": "other-case", "status": "PASS", "metrics": [metric()]})
    validated = validate_report_envelope(item)
    assert len(validated.cases) == 2
    assert validated.cases[0].metrics[0].metric_id == validated.cases[1].metrics[0].metric_id
    assert validated.metrics[0].metric_id == validated.cases[0].metrics[0].metric_id


@pytest.mark.parametrize("status,value", [("NOT_RUN", 0), ("PASS", None), ("FAIL", None)])
def test_no_missing_or_recorded_value_state_mismatch(status, value):
    item = report()
    item["status"] = status
    item["metrics"][0].update(status=status, value=value)
    with pytest.raises(ValidationError, match="value"):
        validate_report_envelope(item)


def test_partial_evidence_and_failure_precedence():
    item = report()
    item["cases"][0]["metrics"].append(metric("absent", "NOT_RUN", None))
    item["cases"][0]["status"] = "NOT_RUN"
    item["status"] = "NOT_RUN"
    item["comparison_id"] = None
    assert validate_report_envelope(item).status == "NOT_RUN"
    item["status"] = "PASS"
    with pytest.raises(ValidationError, match="status"):
        validate_report_envelope(item)
    item["cases"][0]["metrics"][0]["status"] = "FAIL"
    with pytest.raises(ValidationError, match="status"):
        validate_report_envelope(item)
    item["cases"][0]["status"] = "FAIL"
    item["status"] = "FAIL"
    assert validate_report_envelope(item).status == "FAIL"
    item["status"] = "NOT_RUN"
    with pytest.raises(ValidationError, match="status"):
        validate_report_envelope(item)


def test_empty_evidence_cannot_be_a_pass():
    item = report()
    item["cases"][0]["metrics"] = []
    with pytest.raises(ValidationError, match="status"):
        validate_report_envelope(item)
    item["cases"] = []
    with pytest.raises(ValidationError, match="status"):
        validate_report_envelope(item)
    item["status"] = "NOT_RUN"
    assert validate_report_envelope(item).status == "NOT_RUN"


def test_matching_declared_comparison_identity_only():
    first, second = report(), report()
    second["report_id"] = "other-report"
    second["artifact_id"] = "other-artifact"
    assert same_declared_comparison_identity(first, second)
    second["suite_id"] = "other-suite"
    assert not same_declared_comparison_identity(first, second)
    second["suite_id"] = first["suite_id"]
    second["comparison_id"] = "other-context"
    assert not same_declared_comparison_identity(first, second)
    second["comparison_id"] = None
    assert not same_declared_comparison_identity(first, second)
    first["comparison_id"] = None
    assert not same_declared_comparison_identity(first, second)
    del second["comparison_id"]
    with pytest.raises(ValidationError):
        same_declared_comparison_identity(first, second)


@pytest.mark.parametrize("document", [None, True, [], "{}", 1])
def test_root_requires_a_json_object(document):
    with pytest.raises(ValidationError):
        validate_report_envelope(document)


def test_matching_labels_do_not_require_or_imply_a_recorded_value():
    first, second = report(), report()
    for document in (first, second):
        document["status"] = "NOT_RUN"
        document["cases"][0]["status"] = "NOT_RUN"
        document["cases"][0]["metrics"][0].update(status="NOT_RUN", value=None)
        document["metrics"][0].update(status="NOT_RUN", value=None)
    assert same_declared_comparison_identity(first, second)
    assert validate_report_envelope(first).status == "NOT_RUN"
    second["comparison_id"] += " "
    assert not same_declared_comparison_identity(first, second)


def test_schema_is_machine_readable_and_marks_required_fields():
    schema = ReportEnvelopeV1.model_json_schema()
    assert json.loads(json.dumps(schema, allow_nan=False)) == schema
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(report())
    assert schema["properties"]["envelope_version"]["const"] == 1
    assert "null" in {x["type"] for x in schema["properties"]["comparison_id"]["anyOf"]}
    metric_schema = schema["$defs"]["_Metric"]
    assert metric_schema["additionalProperties"] is False
    assert set(metric_schema["required"]) == set(metric())
    assert {x["type"] for x in metric_schema["properties"]["value"]["anyOf"]} == {
        "integer",
        "number",
        "null",
    }
