"""E7 -- the card leads back: which dataset, which code, which seed, and a migration that adds without changing.

The campaign's symptom was a column: in ``docs/campaign/evidencia-lpm.md`` the "semente" column is empty for almost
every one of the 89 cards, because the production path wrote ``family_card/1`` without ``dataset.id`` and without
``commit`` -- the rich v2 card existed and only a test called it. These tests hold the two halves of the fix: the
production writer carries the identity, and the cards already on disk can be completed without touching a measured
number.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_neural.lpm_stages.card import trace
from scripts.lpm_card_migrate import migrate_card, migrate_tree

#: A card as production wrote it before this change: measurements and env, no identity.
OLD_CARD = {
    "schema": "pinneapple.lpm.family_card/1",
    "created_at": "2026-11-18T21:04:11+00:00",
    "environment": {"python": "3.11.16", "torch": "2.15.0", "device": "cpu"},
    "family": {"name": "pp_fin", "tolerance": 0.05},
    "dataset": {"schema": "pinneapple.lpm.dataset/1", "seed": 7, "n_designs": 120},
    "split": {"seed": 7, "holdout_fraction": 0.25, "n_train_designs": 90},
    "held_out": {"relative_l2": 0.198, "relative_l2_p90": 0.31, "within_tolerance": False},
}


def test_a_card_without_identity_is_reported_incomplete():
    row = trace(OLD_CARD)
    assert row["complete"] is False
    assert row["missing"] == ["dataset_id", "commit"]
    assert row["seed"] == 7, "the seed was already in the card, under split"


def test_the_migration_adds_the_three_fields_and_changes_no_measurement():
    migrated, added = migrate_card(OLD_CARD, commit="abc1234", dataset="sha256:" + "d" * 64)
    assert set(added) == {"commit", "dataset.id", "seed"}
    assert migrated["held_out"] == OLD_CARD["held_out"], "a migration that moves a number is not a migration"
    assert migrated["split"] == OLD_CARD["split"]
    assert migrated["dataset"]["n_designs"] == 120
    assert trace(migrated)["complete"] is True
    assert OLD_CARD.get("commit") is None, "the input is not modified"


def test_a_field_that_is_already_there_keeps_its_value():
    card = {**OLD_CARD, "commit": "deadbee"}
    migrated, added = migrate_card(card, commit="abc1234", dataset="sha256:" + "e" * 64)
    assert migrated["commit"] == "deadbee", "a card that recorded its own commit measured with that commit"
    assert "commit" not in added


def test_what_cannot_be_derived_is_reported_and_not_invented():
    migrated, _ = migrate_card(OLD_CARD, commit="", dataset="")
    row = trace(migrated)
    assert row["complete"] is False
    assert "dataset_id" in row["missing"]


def test_the_tree_migration_dry_runs_then_writes_with_a_backup(tmp_path):
    run = tmp_path / "pp_fin"
    (run / "dataset").mkdir(parents=True)
    (run / "model").mkdir()
    (run / "dataset" / "manifest.json").write_text('{"schema": "pinneapple.lpm.dataset/1"}', encoding="utf-8")
    card_path = run / "model" / "card.json"
    card_path.write_text(json.dumps(OLD_CARD), encoding="utf-8")

    dry = migrate_tree(tmp_path, apply=False)
    assert dry["total"] == 1 and dry["written"] == 0
    assert json.loads(card_path.read_text()) == OLD_CARD, "a dry run writes nothing"

    applied = migrate_tree(tmp_path, apply=True)
    assert applied["written"] == 1 and applied["complete"] == 1
    written = json.loads(card_path.read_text())
    assert written["dataset"]["id"].startswith("sha256:")
    assert written["held_out"] == OLD_CARD["held_out"]
    assert (run / "model" / "card.json.bak").exists(), "the old card is kept beside the new one"


def test_the_production_path_carries_the_identity():
    """``fit.train`` builds the card dict itself; the two writers it now uses are the ones the v2 card had."""
    from pinneapple_neural.lpm_stages import fit as fit_stage

    assert fit_stage.dataset_id is not None, "the production card records the dataset's SHA-256"
    assert fit_stage.current_commit is not None, "and the commit that measured it"


@pytest.mark.parametrize("field", ["dataset_id", "commit", "seed"])
def test_trace_names_each_missing_field_on_its_own(field):
    card = dict(OLD_CARD)
    filled, _ = migrate_card(card, commit="abc1234", dataset="sha256:" + "f" * 64)
    filled.pop("commit", None) if field == "commit" else None
    if field == "dataset_id":
        filled["dataset"] = {k: v for k, v in filled["dataset"].items() if k != "id"}
    if field == "seed":
        filled.pop("seed", None)
        filled["split"] = {k: v for k, v in filled["split"].items() if k != "seed"}
        filled["dataset"] = {k: v for k, v in filled["dataset"].items() if k != "seed"}
    assert field in trace(filled)["missing"]
