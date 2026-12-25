"""Regression tests for the declaration-time wording check."""

import pytest

from pinneapple_core.analysis import Analysis, InputSpec, OutputSpec, check_analysis, tr


def _analysis(describe):
    return Analysis(
        id="coupon.wording",
        function=lambda x: {"dP": x, "extra": 2 * x},
        inputs={"x": InputSpec()},
        outputs={"dP": OutputSpec()},
        describe=describe,
        example={"x": 1.0},
    )


@pytest.mark.parametrize(
    "describe",
    [
        "pressure = {dp:.2}",
        tr("pressão = {dp:.2}", "pressure = {dP:.2}"),
        tr("pressão = {dP:.2}", "pressure = {dp:.2}"),
    ],
)
def test_check_analysis_reports_unknown_describe_metric(describe):
    spec = _analysis(describe)
    assert any("dp" in problem and "describe" in problem for problem in check_analysis(spec, cases=[]))


@pytest.mark.parametrize(
    "describe",
    [
        "pressure = {dP:.2}",
        "extra = {extra:.2} (literal {{dp}})",
        tr("pressão = {dP:.2}", "pressure = {extra:.2}"),
        lambda metrics, lang: str(metrics["dP"]),
        None,
    ],
)
def test_check_analysis_accepts_valid_describe_metrics(describe):
    assert check_analysis(_analysis(describe), cases=[]) == []


def test_runtime_still_uses_dash():
    assert _analysis("pressure = {dp:.2}").run(x=1.0).sentence == "pressure = —"
