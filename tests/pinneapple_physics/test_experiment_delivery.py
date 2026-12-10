"""One call delivers the model, the record, the report and the card (#74).

The acceptance of #74 is "``Experiment`` delivers the model, the report and the card". Before this, delivering them
took three calls — ``experiment.save(d)``, then ``run().save(d)``, then the hub's card generator — and forgetting the
first one made the card refuse with a ``FileNotFoundError`` that said nothing about what had been left out. ``run(d)``
now does all three, and the tests below hold both halves: the five files appear, and they agree with each other.

The card is **not** reimplemented here. ``pinneapple_hub.experiment_card.card_from_record`` already refuses a record
with no metric and already carries the licence, the citation and the validity domain; a second implementation would
drift from it. These tests check the delivery, and that the card came from that generator.
"""
from __future__ import annotations

import json
import os

import pytest

from pinneapple_physics.experiment import Experiment

SMALL = {"epochs": 40}


def _experiment(**kwargs) -> Experiment:
    options = dict(SMALL)
    options.update(kwargs.pop("options", {}))
    return Experiment("burgers_1d", method="pinn", options=options, reference="analytic", n_eval=512, **kwargs)


@pytest.fixture(scope="module")
def delivered(tmp_path_factory):
    directory = tmp_path_factory.mktemp("delivery")
    result = _experiment().run(str(directory))
    return directory, result


# ── the delivery ──────────────────────────────────────────────────────────────────────────────────────────
def test_one_call_writes_the_definition_the_record_the_model_the_report_and_the_card(delivered):
    directory, _ = delivered
    assert {"experiment.json", "result.json", "model.pt", "report.md", "card.json"} <= set(os.listdir(directory))


def test_run_without_a_directory_still_writes_nothing(tmp_path, monkeypatch):
    """The no-argument form is the behaviour that was there before: a result, and not a file on disk."""
    monkeypatch.chdir(tmp_path)
    result = _experiment().run()
    assert result.metrics is not None
    assert list(tmp_path.iterdir()) == []


def test_the_card_comes_from_the_hub_generator_rather_than_a_second_implementation(delivered):
    from pinneapple_hub.experiment_card import card_from_record

    directory, result = delivered
    written = json.loads((directory / "card.json").read_text())
    regenerated = card_from_record(directory)
    assert written["name"] == regenerated.name
    assert written["validation_metrics"] == regenerated.validation_metrics


def test_the_card_carries_the_metrics_the_run_measured(delivered):
    directory, result = delivered
    card = json.loads((directory / "card.json").read_text())
    assert set(card["validation_metrics"]) >= {"relative_l2.u", "rmse.u"}
    assert card["validation_metrics"]["relative_l2.u"] == pytest.approx(result.metrics["relative_l2"]["u"])


def test_the_card_records_the_cost_and_the_reference_it_was_scored_against(delivered):
    directory, _ = delivered
    card = json.loads((directory / "card.json").read_text())
    assert card["cost"]["n_eval_points"] == 512 and card["cost"]["wall_time_s"] > 0
    assert "analytic" in card["validity_range"]["compared against"]


def test_a_run_with_no_metric_is_refused_a_card_and_the_refusal_says_why(tmp_path):
    """The generator's own rule, kept: a card without a computed number only moves the refusal downstream."""
    directory = tmp_path / "no_reference"
    experiment = Experiment("burgers_1d", method="pinn", options=dict(SMALL), n_eval=128)
    experiment.save(str(directory))
    result = experiment._run()
    result.save(str(directory))
    with pytest.raises(ValueError, match="no metrics"):
        result.write_card(str(directory))


# ── the report ────────────────────────────────────────────────────────────────────────────────────────────
def test_the_report_says_the_numbers_are_not_a_verification(delivered):
    _, result = delivered
    report = result.report()
    assert "NOT_EVALUATED" in report
    assert "nothing here says the model was verified" in report


def test_the_report_names_each_metric_with_its_unit(delivered):
    _, result = delivered
    report = result.report()
    assert "relative_l2[u]" in report and "rmse[u]" in report
    assert "| 1 |" in report                       # a relative L2 is dimensionless
    assert "unit of u" in report                   # an rmse is not


def test_the_report_says_what_the_reference_was(delivered):
    _, result = delivered
    assert "which is a method, not a measurement" in result.report()


def test_a_run_with_no_metric_says_so_in_the_report(tmp_path):
    result = Experiment("burgers_1d", method="pinn", options=dict(SMALL), n_eval=128)._run()
    assert "No metric was computed" in result.report()


def test_the_report_is_written_next_to_the_record_and_says_the_same_thing(delivered):
    directory, result = delivered
    assert (directory / "report.md").read_text() == result.report()


def test_the_report_carries_the_provenance(delivered):
    _, result = delivered
    report = result.report()
    assert "## Provenance" in report and "numpy" in report


# ── the old two-call form still works ─────────────────────────────────────────────────────────────────────
def test_the_documented_two_call_form_is_unchanged(tmp_path):
    """``experiment.save(d)`` then ``run().save(d)`` is what the existing card tests do: it must keep working."""
    directory = tmp_path / "two_call"
    experiment = _experiment()
    experiment.save(str(directory))
    result = experiment.run()
    result.save(str(directory))
    assert (directory / "experiment.json").is_file()
    result.write_card(str(directory))
    assert (directory / "card.json").is_file()


def test_card_without_a_saved_record_says_what_to_do():
    result = _experiment().run()
    with pytest.raises(ValueError, match="call save"):
        result.card()


def test_a_second_save_overwrites_the_same_five_files(tmp_path):
    experiment = _experiment()
    experiment.run(str(tmp_path / "a"))
    first = set(os.listdir(tmp_path / "a"))
    experiment.run(str(tmp_path / "b"))
    assert set(os.listdir(tmp_path / "b")) == first
