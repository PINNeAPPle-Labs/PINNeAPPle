"""Every uncertainty method, what it measures, and a number that carries its label."""
from __future__ import annotations

import pytest

from pinneapple_analysis.uncertainty.inventory import (
    INVENTORY,
    KINDS,
    MEANING,
    Estimate,
    Method,
    available,
    by_kind,
    combine,
    inventory,
    resolve,
    unavailable,
)


# -- the inventory -----------------------------------------------------------
def test_every_method_in_the_inventory_resolves():
    """The ratchet: a method named here must exist, or the inventory is a list of promises."""
    broken = {name: info["reason"] for name, info in inventory().items() if not info["available"]}
    assert broken == {}, f"methods that do not resolve: {broken}"


def test_every_method_carries_one_of_the_three_labels():
    assert {method.kind for method in INVENTORY.values()} <= set(KINDS)


def test_every_label_has_a_meaning_a_report_can_print():
    assert set(MEANING) == set(KINDS)
    assert all(MEANING[kind] for kind in KINDS)


def test_the_methods_the_program_names_are_all_in_the_inventory():
    named = {"monte_carlo", "sobol", "bootstrap", "ensemble", "mc_dropout", "conformal", "gp", "quantile", "pce"}
    assert named <= set(INVENTORY), f"missing from the inventory: {sorted(named - set(INVENTORY))}"


def test_an_unknown_label_is_refused_by_by_kind():
    with pytest.raises(ValueError, match="kind must be one of"):
        by_kind("vibes")


def test_the_three_labels_partition_the_inventory():
    grouped = {kind: by_kind(kind) for kind in KINDS}
    assert sorted(name for names in grouped.values() for name in names) == sorted(INVENTORY)


def test_the_epistemic_methods_are_the_ones_that_shrink_with_data():
    assert by_kind("epistemic") == ["ensemble", "gp", "mc_dropout"]


def test_the_aleatoric_methods_are_the_ones_that_do_not():
    assert by_kind("aleatoric") == ["aleatoric_head", "conformal", "quantile"]


def test_available_and_unavailable_account_for_every_method():
    assert set(available() + unavailable()) == set(INVENTORY)
    assert not set(available()) & set(unavailable())


def test_resolving_a_method_gives_the_implementation():
    from pinneapple_analysis.uncertainty.conformal import ConformalPredictor

    assert resolve("conformal") is ConformalPredictor


def test_resolving_an_unknown_name_names_the_inventory():
    with pytest.raises(KeyError, match="unknown method"):
        resolve("crystal_ball")


def test_a_method_with_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind must be one of"):
        Method("x", "vibes", "pinneapple_analysis.uncertainty.conformal", "ConformalPredictor")


def test_a_method_describes_itself_with_what_it_needs():
    text = INVENTORY["conformal"].describe()
    assert "aleatoric" in text
    assert "calibration set" in text


def test_a_method_that_does_not_resolve_reports_why():
    broken = Method("broken", "total", "pinneapple_analysis.uncertainty", "no_such_name")
    ok, reason = broken.available()
    assert ok is False
    assert "AttributeError" in reason


# -- the labelled number -----------------------------------------------------
def test_an_estimate_carries_its_label_and_its_meaning():
    estimate = Estimate(1.25, 0.05, "aleatoric", "conformal", unit="K")
    assert estimate.label() == f"1.25 K ± 0.05 K (aleatoric: {MEANING['aleatoric']})"


def test_an_unlabelled_estimate_is_refused():
    with pytest.raises(ValueError, match="kind must be one of"):
        Estimate(1.0, 0.1, "probably_fine")


def test_a_negative_standard_uncertainty_is_refused():
    with pytest.raises(ValueError, match="cannot be negative"):
        Estimate(1.0, -0.1, "total")


def test_an_estimate_serialises_with_its_meaning():
    payload = Estimate(2.0, 0.3, "epistemic", "ensemble").as_dict()
    assert payload["kind"] == "epistemic"
    assert payload["meaning"] == MEANING["epistemic"]


# -- combining ---------------------------------------------------------------
def test_two_estimates_of_the_same_kind_add_in_quadrature():
    combined = combine(Estimate(0.0, 3.0, "epistemic"), Estimate(0.0, 4.0, "epistemic"))
    assert combined.std == pytest.approx(5.0)
    assert combined.kind == "epistemic"


def test_mixing_kinds_without_stating_the_assumption_is_refused():
    with pytest.raises(ValueError, match="assumes they are independent"):
        combine(Estimate(0.0, 3.0, "aleatoric"), Estimate(0.0, 4.0, "epistemic"))


def test_mixing_kinds_with_the_assumption_stated_produces_a_total():
    combined = combine(
        Estimate(0.0, 3.0, "aleatoric"), Estimate(0.0, 4.0, "epistemic"), assume_independent=True
    )
    assert combined.std == pytest.approx(5.0)
    assert combined.kind == "total", "a sum of two kinds is neither of them"


def test_combining_nothing_is_refused():
    with pytest.raises(ValueError, match="at least one estimate"):
        combine()


# -- the namespace -----------------------------------------------------------
def test_the_uncertainty_namespace_reaches_the_inventory():
    import pinneapple as pp

    assert pp.uncertainty.inventory()["conformal"]["available"] is True
    assert pp.uncertainty.by_kind("epistemic") == ["ensemble", "gp", "mc_dropout"]
    assert pp.uncertainty.Estimate is Estimate
    assert pp.uncertainty.combine is combine
