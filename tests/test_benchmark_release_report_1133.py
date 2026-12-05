import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("release_report", Path(__file__).resolve().parents[1] / "scripts/benchmark_release_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def record(tmp_path, **changes):
    data = dict(case="fixture", framework="fixture", metric="error", value=0.2,
                unit="relative", seed=1, hardware="fixture", command="fixture",
                commit="fixture", environment="fixture", protocol="fixture", status="success")
    data.update(changes)
    path = tmp_path / "record.json"
    path.write_text(json.dumps(data))
    return path


def test_reference_failure_is_visible(tmp_path):
    result = report.generate("test", [record(tmp_path, reference=0.0, tolerance=0.1)])
    assert "pass: False" in result
    assert "SHA256" in result


def test_failed_run_retained(tmp_path):
    assert "Failure: timeout" in report.generate("test", [record(tmp_path, status="failure", value=None, error="timeout")])


def test_invalid_value(tmp_path):
    with pytest.raises(ValueError):
        report.generate("test", [record(tmp_path, value=float("nan"))])


def test_empty():
    with pytest.raises(ValueError):
        report.generate("test", [])

@pytest.mark.parametrize("changes", [
    {"status": "failure", "value": 0.2, "error": "timeout"},
    {"reference": 0.0},
    {"tolerance": 0.1},
    {"reference": True, "tolerance": 0.1},
    {"reference": 0.0, "tolerance": False},
])
def test_invalid_evidence_contract(tmp_path, changes):
    with pytest.raises(ValueError):
        report.generate("test", [record(tmp_path, **changes)])


def test_non_object_evidence(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        report.generate("test", [path])
