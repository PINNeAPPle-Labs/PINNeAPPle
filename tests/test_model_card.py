"""What a stored model can say about itself, and what loading one is allowed to do.

The weights are safe to unpickle; the *recipe* is not. A file names the class to instantiate and the arguments to
instantiate it with, so "load this model" is "run this code" unless something confines it. Both halves are tested here:
the card that answers the seven questions, and the policy that decides which classes a file may name.
"""
from __future__ import annotations

import io
import json
import pickle
import zipfile

import pytest
import torch

from pinneapple_core.artifact import Artifact, IntegrityError, load, save
from pinneapple_core.model_card import (
    REBUILD_PACKAGES,
    SECTIONS,
    ModelCard,
    UnsafeRebuild,
    card_from_artifact,
    check,
    missing,
    rebuildable,
    require_rebuildable,
)


def stored(tmp_path, name: str = "m.ppx"):
    """A model artifact with a real rebuild recipe: a Linear is small, and its module is inside torch.nn."""
    model = torch.nn.Linear(2, 3)
    return save(Artifact.from_model(model, init_kwargs={"in_features": 2, "out_features": 3}), tmp_path / name), model


# ---------------------------------------------------------------------------------------------- the card
def test_a_card_has_exactly_the_seven_sections_a_reader_asks_for():
    assert SECTIONS == ("architecture", "weights", "preprocessing", "schema", "training", "dataset", "validation")
    assert set(ModelCard().to_dict()) == set(SECTIONS)


def test_a_complete_card_is_the_only_one_that_reads_as_complete():
    full = ModelCard(**{name: {"present": True} for name in SECTIONS})
    assert full.verdict() == "complete" and full.missing() == ()
    empty = ModelCard()
    assert empty.verdict() == "incomplete" and len(empty.missing()) == len(SECTIONS)


def test_a_missing_section_says_what_a_reader_cannot_do_without_it():
    """A bare list of gaps is a checklist; the reason is what makes it actionable."""
    report = check(ModelCard(weights={"tensors": 2}))
    assert report["verdict"] == "incomplete"
    assert "validation" in report["missing"]
    assert "trusting the architecture's reputation" in report["why"]["validation"]
    assert "units" in report["why"]["preprocessing"]


def test_the_card_a_file_supports_is_filled_from_the_file_and_nothing_else(tmp_path):
    path, _ = stored(tmp_path)
    card = load(path).card()
    assert card.architecture and card.weights
    assert not card.validation, "the file carries no validation and the card must not invent one"
    assert not card.dataset
    assert card.verdict() == "incomplete"


def test_the_card_counts_the_weights_it_carries(tmp_path):
    path, model = stored(tmp_path)
    card = load(path).card()
    assert card.weights["tensors"] == len(model.state_dict())
    assert card.weights["parameters"] == sum(p.numel() for p in model.parameters())


def test_a_card_round_trips_through_its_own_record():
    card = ModelCard(architecture={"class": "a:B"}, validation={"decision": "APPROVED"})
    again = ModelCard.from_dict(card.to_dict())
    assert again.to_dict() == card.to_dict()


def test_a_card_with_a_section_it_does_not_have_is_refused():
    with pytest.raises(ValueError, match="unknown card section"):
        ModelCard.from_dict({"architecture": {}, "reputation": {}})


def test_the_card_is_reachable_from_the_artifact_and_from_the_module(tmp_path):
    path, _ = stored(tmp_path)
    artifact = load(path)
    assert missing(artifact.card()) == missing(card_from_artifact(artifact))


# ---------------------------------------------------------------------------------------------- the policy
def test_a_class_from_outside_the_policy_is_refused_by_name():
    with pytest.raises(UnsafeRebuild, match="os:system"):
        require_rebuildable("os", "system")


def test_the_refusal_names_the_packages_that_would_have_been_allowed():
    with pytest.raises(UnsafeRebuild) as excinfo:
        require_rebuildable("subprocess", "run")
    assert "torch.nn" in str(excinfo.value) and "pinneapple_core" in str(excinfo.value)


def test_the_policy_matches_a_package_and_not_a_prefix_of_one():
    """``pinneapplex`` starts with ``pinneapple`` and is not this library."""
    assert rebuildable("torch.nn.modules.linear")
    assert rebuildable("pinneapple_neural.architectures.fno")
    assert not rebuildable("pinneapplex.evil")
    assert not rebuildable("torch")


def test_a_stored_model_rebuilds_within_the_policy(tmp_path):
    path, model = stored(tmp_path)
    built = load(path).build_model()
    assert type(built).__name__ == "Linear"
    assert built.training is False, "a rebuilt model is in eval mode, or dropout is live and predictions move"
    assert torch.allclose(built.weight, model.weight)


def test_an_artifact_naming_a_class_outside_the_policy_is_refused(tmp_path):
    path, _ = stored(tmp_path)
    artifact = load(path)
    artifact.model_build["class"] = "os:system"
    with pytest.raises(UnsafeRebuild, match="os:system"):
        artifact.build_model()


def test_the_policy_can_be_widened_deliberately_and_only_then(tmp_path):
    path, _ = stored(tmp_path)
    artifact = load(path)
    artifact.model_build["class"] = "tests.test_model_card:_Helper"
    with pytest.raises(UnsafeRebuild):
        artifact.build_model()
    built = artifact.build_model(allow=("tests.test_model_card",))
    assert type(built).__name__ == "_Helper"


class _Helper(torch.nn.Module):
    """A class outside the policy, used to show that widening it is a decision and not an accident."""

    def __init__(self, **_: object) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def load_state_dict(self, state, strict=True):  # noqa: D102 - the point is that it accepts nothing
        return self


def test_a_member_replaced_after_the_file_was_written_is_refused_on_integrity(tmp_path):
    """The first defence: nothing is unpickled from a member that no longer matches the manifest."""
    path, _ = stored(tmp_path)
    hostile = io.BytesIO()
    torch.save({"w": _NotATensor()}, hostile)
    member = json.loads(zipfile.ZipFile(path).read("manifest.json"))["model"]["member"]
    with zipfile.ZipFile(path, "a") as package:
        package.writestr(member, hostile.getvalue())
    with pytest.raises(IntegrityError, match="does not match the manifest"):
        load(path)


def test_a_state_dict_that_is_not_tensors_is_refused_even_with_a_matching_manifest(tmp_path):
    """The second defence: the weights are unpickled with ``weights_only=True``, so a crafted-but-consistent file
    still cannot execute code. The manifest is rewritten here so the integrity check passes and this guard is the one
    under test."""
    path, _ = stored(tmp_path)
    hostile = io.BytesIO()
    torch.save({"w": _NotATensor()}, hostile)
    payload = hostile.getvalue()
    import hashlib

    manifest = json.loads(zipfile.ZipFile(path).read("manifest.json"))
    member = manifest["model"]["member"]
    manifest["integrity"][member] = {**manifest["integrity"][member],
                                     "sha256": hashlib.sha256(payload).hexdigest()}
    with zipfile.ZipFile(path, "a") as package:
        package.writestr(member, payload)
        package.writestr("manifest.json", json.dumps(manifest))
    # refused either by torch's weights-only unpickler or by the state-dict check after it: both stop before code runs
    with pytest.raises((IntegrityError, pickle.UnpicklingError)):
        load(path)


class _NotATensor:
    """Something a pickle can carry and a state dict cannot."""


def test_the_default_policy_is_the_one_the_module_publishes():
    assert "torch.nn" in REBUILD_PACKAGES and "pinneapple_core" in REBUILD_PACKAGES
    assert not any(package in ("os", "subprocess", "builtins") for package in REBUILD_PACKAGES)


def test_a_model_artifact_names_its_own_kind(tmp_path):
    """The container says what it opened, the same as every other kind it carries."""
    path, _ = stored(tmp_path)
    assert load(path).meta["kind"] == "model"
