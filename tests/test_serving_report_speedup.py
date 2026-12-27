"""Passive report metadata tests; no model or timing is required."""

import numpy as np
import pytest

from pinneapple_arena.serving_bench import Latency, ServingReport


def _report(torch_p50, onnx_p50):
    return ServingReport(
        latencies=[
            Latency(backend="torch (cpu)", p50_ms=torch_p50),
            Latency(backend="onnxruntime (cpu)", p50_ms=onnx_p50),
        ],
    )


def _assert_unavailable(report):
    assert report.speedup is None
    assert report.to_dict()["speedup"] is None
    assert "faster on ONNX runtime" not in report.to_markdown()


@pytest.mark.parametrize(
    "invalid",
    [
        0.0, -0.0, -1.0, float("nan"), float("inf"), -float("inf"),
        True, False, np.bool_(True), None, "1.0", 1 + 0j,
        np.array(1.0), np.array([1.0]), [1.0],
    ],
)
@pytest.mark.parametrize("invalid_torch", [True, False])
def test_invalid_selected_p50_is_unavailable(invalid, invalid_torch):
    report = _report(invalid, 1.0) if invalid_torch else _report(1.0, invalid)
    _assert_unavailable(report)


@pytest.mark.parametrize(
    ("torch_p50", "onnx_p50"),
    [(-1.0, -1.0), (1e308, 1e-308), (1e-308, 1e308)],
)
def test_invalid_ratio_is_unavailable(torch_p50, onnx_p50):
    _assert_unavailable(_report(torch_p50, onnx_p50))


@pytest.mark.parametrize(
    ("torch_p50", "onnx_p50", "expected"),
    [(2.0, 0.5, 4.0), (1.0, 2.0, 0.5), (np.float32(1.0), np.int64(2), 0.5), (1, 1, 1.0)],
)
def test_valid_ratio_is_serialized_and_displayed(torch_p50, onnx_p50, expected):
    report = _report(torch_p50, onnx_p50)
    assert report.speedup == pytest.approx(expected)
    assert report.to_dict()["speedup"] == pytest.approx(expected)
    assert f"{expected:.2f}x faster on ONNX runtime" in report.to_markdown()


@pytest.mark.parametrize("backend", ["torch (cpu)", "onnxruntime (cpu)"])
def test_missing_selected_row_is_unavailable(backend):
    _assert_unavailable(ServingReport(latencies=[Latency(backend=backend, p50_ms=1.0)]))


def test_cpu_rows_are_preferred_even_if_they_are_invalid():
    report = ServingReport(
        latencies=[
            Latency(backend="torch (cuda)", p50_ms=8.0),
            Latency(backend="onnxruntime (cuda)", p50_ms=2.0),
            Latency(backend="torch (cpu)", p50_ms=1.0),
            Latency(backend="onnxruntime (cpu)", p50_ms=2.0),
        ],
    )
    assert report.speedup == pytest.approx(0.5)
    assert report.to_dict()["speedup"] == pytest.approx(0.5)
    assert "0.50x faster on ONNX runtime" in report.to_markdown()
    report.latencies[2].p50_ms = -1.0
    _assert_unavailable(report)
    report.latencies[2].p50_ms = 1.0
    report.latencies[3].p50_ms = 0.0
    _assert_unavailable(report)


def test_first_available_rows_remain_the_fallback():
    report = ServingReport(
        latencies=[
            Latency(backend="torch (cuda)", p50_ms=4.0),
            Latency(backend="torch (other)", p50_ms=8.0),
            Latency(backend="onnxruntime", p50_ms=2.0),
        ],
    )
    assert report.speedup == pytest.approx(2.0)
    assert report.to_dict()["speedup"] == pytest.approx(2.0)
    assert "2.00x faster on ONNX runtime" in report.to_markdown()


def test_invalid_p50_markdown_is_unavailable_without_rewriting_raw_metadata():
    report = _report(-1.25, 2.0)
    serialized = report.to_dict()
    assert serialized["latencies"][0]["p50_ms"] == -1.25
    assert serialized["latencies"][1]["p50_ms"] == 2.0
    assert serialized["speedup"] is None
    assert "| torch (cpu) | unavailable |" in report.to_markdown()
    assert "| onnxruntime (cpu) | 2.000 |" in report.to_markdown()
