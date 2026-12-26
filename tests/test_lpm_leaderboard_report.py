from __future__ import annotations

import json
import math

import pytest

from benchmarks.lpm_leaderboard import Row, _report_json, leaderboard


@pytest.mark.parametrize("missing", [math.nan, math.inf, -math.inf])
def test_nonfinite_report_metrics_are_null_without_altering_row(missing):
    row = Row(
        name="dummy",
        relative_l2=0.25,
        generalization_gap=-0.125,
        peak_memory_mb=2.0,
        train_seconds=0.5,
        latency_ms=1.5,
        speedup=missing,
        physics_residual=missing,
        params=3,
        note="opaque",
    )
    records, table = leaderboard([row])

    def reject_constant(token):
        pytest.fail(f"non-standard JSON token: {token}")

    decoded = json.loads(_report_json("dummy-case", 0.05, records), parse_constant=reject_constant)
    assert decoded["case"] == "dummy-case"
    assert decoded["tolerance"] == 0.05
    assert decoded["rows"][0] == {
        "name": "dummy",
        "relative_l2": 0.25,
        "generalization_gap": -0.125,
        "peak_memory_mb": 2.0,
        "train_seconds": 0.5,
        "latency_ms": 1.5,
        "speedup": None,
        "physics_residual": None,
        "params": 3,
        "note": "opaque",
    }
    assert not math.isfinite(row.speedup)
    assert not math.isfinite(row.physics_residual)
    assert "| dummy | 0.2500 | -0.1250 |" in table
    if math.isnan(missing):
        assert "| — | — |" in table
    else:
        assert f"| {missing:.1f}× | {missing:.2e} |" in table


def test_finite_report_metrics_are_preserved_and_sorted():
    rows = [
        Row("higher", 0.25, 0.0, 1.0, 0.5, 1.0, 2.0, 0.125),
        Row("lower", 0.125, 0.0, 1.0, 0.5, 1.0, 3.0, 0.0),
    ]
    records, table = leaderboard(rows)
    assert records == [rows[1].as_row(), rows[0].as_row()]
    assert records[0]["speedup"] == 3.0
    assert records[0]["physics_residual"] == 0.0
    assert table.index("| lower |") < table.index("| higher |")


@pytest.mark.parametrize(
    "field",
    [
        "relative_l2",
        "generalization_gap",
        "peak_memory_mb",
        "train_seconds",
        "latency_ms",
        "speedup",
        "physics_residual",
    ],
)
def test_every_numeric_metric_is_json_safe(field):
    row = Row("dummy", 0.25, 0.0, 1.0, 0.5, 1.0, 2.0, 0.0)
    setattr(row, field, math.inf)
    records, _ = leaderboard([row])
    assert json.loads(_report_json("dummy", 0.05, records))["rows"][0][field] is None
    assert math.isinf(getattr(row, field))


def test_report_encoder_rejects_unsanitized_payload():
    with pytest.raises(ValueError, match="JSON compliant"):
        _report_json("dummy", 0.05, [{"speedup": math.nan}])
