"""The library's design-space models: one entry point, one card, one fine-tune hook, over the LPM families.

What is checked here is the contract, not the accuracy: a design-space model answers ``predict``/``evaluate``/
``validate``/``finetune`` like every other zoo model, its card reproduces its own metrics, and the tier it ships in
says what the gate found. The numbers themselves live in the cards and in ``docs/campaign/modelos-verificados.md``.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_hub import zoo  # noqa: E402

NAME = "lpm_nozzle"
DESIGN = dict(area_ratio_exit=8.0, chamber_ratio=5.0, throat_radius_m=0.05, half_angle_deg=20.0,
              gamma=1.2, r_gas_j_kg_k=330.0)


@pytest.fixture(scope="module")
def model():
    return zoo.load(NAME)


def test_card_says_what_the_family_measured():
    card = zoo.info(NAME)
    assert card.validate() == []
    assert card.data_lineage["family"] == "pp_nozzle"
    assert card.data_lineage["dataset"] == "lpm_nozzle_heldout"
    assert {"heldout/relative_l2", "heldout/constant_field_baseline_relative_l2"} <= set(card.validation_metrics)
    # the sample's number and the campaign's full-set number are both on the card, and they are different measurements
    assert card.data_lineage["sample"]["n_designs"] <= card.validation_metrics["campaign/n_designs"]
    assert card.trust_decision in {"APPROVED", "REVIEW", "REJECT"}
    assert any("sample" in lim for lim in card.known_limitations)


def test_predict_returns_the_family_field_on_the_body(model):
    out = model.predict(DESIGN)
    assert set(model.field_names) <= set(out)
    assert out["mach"].shape == out["pressure_over_chamber"].shape == (1, 202)
    assert np.isfinite(out["mach"]).all()
    assert model.input_names == ["area_ratio_exit", "chamber_ratio", "throat_radius_m", "half_angle_deg", "gamma",
                                 "r_gas_j_kg_k"]


def test_predict_design_reports_the_ood_score(model):
    rep = model.predict_design(DESIGN)
    assert rep["report"][0]["ood"] is False
    assert rep["std"].shape == (1, 202, len(model.field_names))      # spread per point and per field, together


def test_out_of_range_design_warns_instead_of_lying(model):
    far = dict(DESIGN, gamma=1.67)
    with pytest.warns(zoo.OutOfRangeWarning):
        model.predict(far)


def test_evaluate_reproduces_the_card(model):
    res = zoo.evaluate(NAME)
    assert res["matches_card"], res
    assert res["metrics"]["heldout/relative_l2"] < res["metrics"]["heldout/constant_field_baseline_relative_l2"]


def test_validate_is_a_trust_report_with_the_familys_gate():
    rep = zoo.validate(NAME, inputs=DESIGN)
    assert rep.decisao in {"APPROVED", "REVIEW", "REJECT"}
    assert any("stored held-out designs" in c.name for c in rep.checks)


def test_the_experimental_tier_carries_the_ones_that_did_not_pass():
    assert NAME in zoo.list(tier="experimental")
    assert zoo.list(group="propulsion") == [NAME]
    assert NAME not in zoo.list(tier="verified")


def test_save_and_reload_round_trip(model, tmp_path):
    d = model.save(tmp_path / "lpm")
    again = zoo.load_dir(d)
    a = model.predict(DESIGN)["mach"]
    b = again.predict(DESIGN)["mach"]
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_finetune_guards_the_original_held_out_sample(model):
    sample = model.reference_cases()
    res = zoo.finetune(NAME, sample, epochs=3, lr=1e-5, freeze_geometry=True)
    assert set(res.before) == set(res.after)
    assert isinstance(res.accepted, bool)
    again = zoo.load(NAME)
    before = again.evaluate_splits(("heldout",))["heldout/relative_l2"]
    assert before == pytest.approx(model.evaluate_splits(("heldout",))["heldout/relative_l2"], rel=1e-9)


def test_finetune_takes_the_shipped_dataset_file_as_it_is():
    """The sample ships with its split in every key (``heldout__params``): a caller who points ``finetune`` at
    ``pp.datasets``' own file must not have to rename anything first."""
    from pinneapple_hub.zoo import _artifacts as art
    path = art.ASSETS / "datasets" / f"{NAME}_heldout" / "data.npz"
    res = zoo.finetune(NAME, path, epochs=2, lr=1e-5, freeze_geometry=True)
    assert isinstance(res.accepted, bool) and set(res.before) == set(res.after)
