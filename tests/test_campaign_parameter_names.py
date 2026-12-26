"""Validate actual parameter names before sampling dummy configurations (#3726)."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pinneapple_neural._campaign_sampling import AdaptiveCandidates


def _candidates(model_space, training_space=None, *, sampler="random"):
    return AdaptiveCandidates(
        ["dummy"], {"dummy": model_space}, {} if training_space is None else training_space,
        seed=13, defaults=lambda _: {}, sampler=sampler,
    )


@pytest.mark.parametrize("invalid", [{1: ["first"], "1": ["second"]}, [{"valid": 1}, {1: "bad"}]])
def test_model_parameter_names_must_be_strings_before_proposal(invalid):
    with pytest.raises(ValueError, match="parameter names must be strings"):
        _candidates(invalid)


@pytest.mark.parametrize("invalid", [{1: ("int", (1, 4))}, [{"valid": 1}, {1: "bad"}]])
def test_training_parameter_names_must_be_strings_before_proposal(invalid):
    with pytest.raises(ValueError, match="parameter names must be strings"):
        _candidates({"width": [8]}, invalid)


def test_valid_explicit_rows_and_nested_values_remain_unchanged():
    # Only immediate keyword names must be strings. Values can be arbitrary
    # supported categorical choices, including nested numeric mapping keys.
    model = {"settings": {1: "nested"}, "hidden": [8, 8]}
    training = {"schedule": ("linear", 3)}
    source = _candidates([model], [training])
    assert next(source) == ("dummy", model, training)
    source.observe(SimpleNamespace(architecture="dummy", status="completed", score=0.0))


def test_valid_mapping_ranges_and_seeded_missing_optuna_fallback():
    model = {"width": ("int", (8, 64, "log")), "hidden": [[8, 8], [16, 16]]}
    training = {"lr": ("float", (0.001, 0.01, "log"))}
    baseline = _candidates(model, training)
    with patch.dict(sys.modules, {"optuna": None}):
        fallback = _candidates(model, training, sampler="tpe")
    assert next(fallback) == next(baseline)
    assert fallback.report()["sampler_requested"] == "tpe"
    assert fallback.report()["sampler_used"] == "random"
    assert fallback.report()["sampler_fallback"]
