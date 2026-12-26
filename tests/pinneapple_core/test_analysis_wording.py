"""Regression tests for the declaration-time wording check."""

import warnings
from dataclasses import replace

import pytest

from pinneapple_core.analysis import (
    Analysis,
    InputSpec,
    OutputSpec,
    check_all,
    check_analysis,
    register_analysis,
    tr,
    unregister_analysis,
    use_language,
)


def _analysis(describe):
    return Analysis(
        id="coupon.wording",
        function=lambda x: {"dP": x, "extra": 2 * x},
        inputs={"x": InputSpec()},
        outputs={"dP": OutputSpec()},
        describe=describe,
        example={"x": 1.2345},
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


@pytest.mark.parametrize("field, value", [
    ("dP[3]", 1.2),
    ("dP[3]", [1.2]),
    ("dP[missing]", {"present": 1.2}),
    ("dP.nonexistent", 1.2),
    ("dP!q", 1.2),
    ("dP[0].nonexistent", [1.2]),
])
@pytest.mark.parametrize("invalid_lang", ["pt", "en"])
def test_check_analysis_reports_invalid_static_field_in_either_language(field, value, invalid_lang):
    describe = tr("pressão = {dP}", "pressure = {dP}")
    describe[invalid_lang] = f"{{{field}}}"
    calls = []

    def calculate(x):
        calls.append(x)
        return {"dP": value}

    spec = replace(_analysis(describe), function=calculate)
    # The runtime example uses the valid translation; the declaration check
    # must still inspect the complete field in the other translation.
    with use_language("en" if invalid_lang == "pt" else "pt"):
        problems = check_analysis(spec, cases=[])
    assert any(f"describe ({invalid_lang})" in p and field in p for p in problems)
    assert calls == [1.2345]


def test_check_analysis_reports_invalid_nested_format_field():
    spec = _analysis(tr("{dP:{extra[missing]}}", "{dP:.2}"))
    with use_language("en"):
        problems = check_analysis(spec, cases=[])
    assert any("describe (pt)" in p and "extra[missing]" in p for p in problems)


@pytest.mark.parametrize("template, value", [
    ("{dP[0]:.2}", [1.2345]),
    ("{dP.real:.2}", 1.2345),
    ("{dP[pressure][0]:.2}", {"pressure": [1.2345]}),
    ("{dP[0]!s}", [1.2345]),
    ("{dP[0]!r}", [1.2345]),
    ("{dP[0]!a}", [1.2345]),
])
def test_check_analysis_accepts_valid_indexed_fields_and_conversions(template, value):
    calls = []

    def calculate(x):
        calls.append(x)
        return {"dP": value}

    spec = replace(_analysis(tr(template, "{dP}")), function=calculate)
    with use_language("en"):
        assert check_analysis(spec, cases=[]) == []
    assert calls == [1.2345]


def test_runtime_still_uses_dash():
    assert _analysis("pressure = {dp:.2}").run(x=1.0).sentence == "pressure = —"


@pytest.mark.parametrize("field", ["label", "description", "inputs.x.label", "outputs.dP.label",
                                  "limitations[0]", "describe"])
@pytest.mark.parametrize("missing_lang", ["pt", "en"])
def test_check_analysis_reports_missing_translation(field, missing_lang):
    bilingual = tr("pressão", "pressure")
    bilingual[missing_lang] = "  "
    changes = {
        "inputs.x.label": {"inputs": {"x": InputSpec(label=bilingual)}},
        "outputs.dP.label": {"outputs": {"dP": OutputSpec(label=bilingual)}},
        "limitations[0]": {"limitations": [bilingual]},
    }
    spec = replace(_analysis(None), **changes.get(field, {field: bilingual}))
    problems = check_analysis(spec, cases=[])
    assert any(field in p and missing_lang in p for p in problems)


@pytest.mark.parametrize("bad_text", [{}, {"pt": "pressão"}, {"en": "pressure"}, tr("", ""), tr(None, "pressure")])
def test_check_analysis_reports_incomplete_bilingual_mappings(bad_text):
    spec = replace(_analysis(None), label=bad_text)
    assert any("label" in p and "translation" in p for p in check_analysis(spec, cases=[]))


def test_translation_check_does_not_require_running_example():
    def should_not_run(x):
        pytest.fail("declaration-only check must not run the analysis")

    spec = replace(_analysis(None), function=should_not_run, description=tr("", "description"))
    assert any("description" in p and "pt" in p
               for p in check_analysis(spec, cases=[], check_example=False))


def test_plain_and_complete_bilingual_texts_are_valid():
    spec = replace(
        _analysis(tr("pressão = {dP:.2}", "pressure = {dP:.2}")),
        label=tr("pressão", "pressure"),
        description="plain description",
        inputs={"x": InputSpec(label=tr("entrada", "input"))},
        outputs={"dP": OutputSpec(label=tr("pressão", "pressure"))},
        limitations=["plain limitation", tr("limite", "limit")],
    )
    assert check_analysis(spec, cases=[]) == []


def test_missing_translation_still_falls_back_at_runtime():
    spec = replace(_analysis(tr("", "pressure = {dP:.2}")), label=tr("", "pressure"))
    assert spec.label_of("pt") == "pressure"
    assert spec.sentence({"dP": 1.25}, "pt") == "pressure = 1,25"


def test_missing_translation_does_not_duplicate_unknown_metric_diagnostic():
    problems = check_analysis(_analysis(tr("", "pressure = {dp:.2}")), cases=[])
    assert len(problems) == 2
    assert any("pt translation" in p for p in problems)
    assert any("describe (en)" in p and "unknown metric 'dp'" in p for p in problems)


def test_wording_checks_reuse_one_example_call():
    calls = []

    def count_calls(x):
        calls.append(x)
        return {"dP": x}

    spec = replace(_analysis(tr("pressão = {dP:.2}", "pressure = {dP:.2}")), function=count_calls)
    assert check_analysis(spec, cases=[]) == []
    assert calls == [1.2345]


@pytest.mark.parametrize("value, digits, available", [(45_000, 4, 0), (45_000.0, 4, 0),
                                                     (-1.2, 3, 1), (0.0, 2, 0), (1.2e-5, 7, 6)])
def test_excess_decimal_precision_warns_but_does_not_fail(value, digits, available):
    spec = replace(_analysis(f"dP = {{dP:.{digits}}}"), example={"x": value})
    with pytest.warns(UserWarning, match=rf"dP.*{available} decimal"):
        assert check_analysis(spec, cases=[]) == []


@pytest.mark.parametrize("value, digits", [(0.0525, 4), (1.2345, 2), (45_000, 0), (1.2e-5, 6)])
def test_supported_decimal_precision_has_no_warning(value, digits):
    spec = replace(_analysis(f"dP = {{dP:.{digits}}}"), example={"x": value})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert check_analysis(spec, cases=[]) == []
    assert not caught


def test_formatting_literals_and_non_numeric_values_do_not_warn():
    spec = replace(_analysis("{{dP:.8}} {dP:%} {flag:.8} {word:.8} {values[0]:.8}"),
                   function=lambda x: {"dP": x, "flag": True, "word": "ok", "values": [x]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert check_analysis(spec, cases=[]) == []
    assert not caught


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), float("-inf")])
def test_missing_and_nonfinite_metrics_have_no_precision_warning(value):
    spec = replace(_analysis("dP = {dP:.4}"), function=lambda x: {"dP": value})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert check_analysis(spec, cases=[]) == []
    assert not caught


def test_bilingual_precision_warning_is_not_duplicated():
    spec = replace(_analysis(tr("pressão = {dP:.4}", "pressure = {dP:.4}")), example={"x": 45_000})
    with pytest.warns(UserWarning, match="dP") as caught:
        assert check_analysis(spec, cases=[]) == []
    assert len(caught) == 1


def test_check_all_reports_misworded_analysis_and_shipped_analyses_pass():
    spec = _analysis("pressure = {dp:.2}")
    register_analysis(spec)
    try:
        problems = check_all()
        assert set(problems) == {spec.id}
        assert any("unknown metric 'dp'" in p for p in problems[spec.id])
    finally:
        unregister_analysis(spec.id)
    assert check_all() == {}
