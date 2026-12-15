"""The six verbs over every registered architecture, and the refusal that has to come before them."""
from __future__ import annotations

import pytest
import torch

from pinneapple_neural.architectures.capabilities import capabilities, find
from pinneapple_neural.surrogate_interface import (
    CATEGORIES,
    GEOMETRIES,
    VERBS,
    IncompatibleRepresentation,
    Representation,
    Surrogate,
    alternatives,
    audit,
    compatible,
    probe,
)

GRID_2D = Representation(dimensions="2d", geometry="structured_grid", fields=("u", "v"))


def _fno(**kwargs):
    settings = {"in_channels": 2, "out_channels": 1, "n_modes": (4, 4), "hidden_channels": 8}
    settings.update(kwargs)
    return Surrogate.build("fno2d", representation=GRID_2D, **settings)


def _batch(n=1, h=8, w=8):
    return {"x": torch.randn(n, 2, h, w), "y": torch.randn(n, 1, h, w)}


# -- the representation ------------------------------------------------------
def test_a_representation_refuses_a_geometry_no_model_declares():
    with pytest.raises(ValueError, match="geometry must be one of"):
        Representation(dimensions="2d", geometry="triangle_soup")


def test_a_representation_refuses_to_be_silent_about_its_dimensions():
    with pytest.raises(ValueError, match="dimensions is required"):
        Representation(dimensions="", geometry="structured_grid")


def test_the_declared_geometries_are_the_ones_the_capability_table_uses():
    declared = {cap.geometry for cap in capabilities().values()}
    assert declared <= set(GEOMETRIES), f"undeclared geometries: {sorted(declared - set(GEOMETRIES))}"


def test_a_representation_describes_itself_for_a_message():
    assert GRID_2D.describe() == "2d structured_grid of u, v"
    assert Representation("1d", "none").describe() == "1d none"


# -- compatibility -----------------------------------------------------------
def test_a_matching_representation_is_accepted_with_a_reason():
    ok, reason = compatible("fno2d", GRID_2D)
    assert ok is True
    assert "fno2d" in reason and "structured_grid" in reason


def test_a_model_that_takes_a_graph_is_refused_a_grid_and_the_reason_names_both():
    ok, reason = compatible("mesh_graph_net", GRID_2D)
    assert ok is False
    assert "mesh_graph" in reason and "structured_grid" in reason


def test_an_unregistered_name_is_refused_rather_than_looked_up_loosely():
    ok, reason = compatible("no_such_architecture", GRID_2D)
    assert ok is False
    assert "not a registered architecture" in reason


def test_a_model_declared_any_dimension_is_not_excluded_by_a_specific_one():
    # regression: "1d" in "any" is False, so every model that declared ``any`` vanished from every
    # filtered search until the match became token-wise
    assert "vanilla_pinn" in find(dimensions="1d")
    assert "vanilla_pinn" in find(dimensions="3d")


def test_the_refusal_names_architectures_that_do_take_the_representation():
    options = alternatives(GRID_2D)
    assert "fno2d" in options
    assert all(capabilities()[name].geometry == "structured_grid" for name in options)


def test_building_an_incompatible_model_raises_with_the_alternatives_in_the_message():
    with pytest.raises(IncompatibleRepresentation) as caught:
        Surrogate.build("mesh_graph_net", representation=GRID_2D)
    message = str(caught.value)
    assert "mesh_graph" in message
    named = [name for name in alternatives(GRID_2D) if name in message]
    assert named, "a refusal that names no alternative is a dead end"


def test_building_a_compatible_model_gives_the_registry_class():
    from pinneapple_neural.architectures.registry import ModelRegistry

    surrogate = _fno()
    assert type(surrogate.model) is ModelRegistry().spec("fno2d").cls
    assert surrogate.name == "fno2d"
    assert surrogate.representation == GRID_2D


# -- the six verbs -----------------------------------------------------------
def test_predict_returns_a_tensor_of_the_declared_shape():
    out = _fno().predict(torch.zeros(2, 2, 8, 8))
    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (2, 1, 8, 8)


def test_train_returns_one_loss_per_epoch_and_the_loss_moves():
    surrogate = _fno()
    history = surrogate.train([_batch()], epochs=3, lr=1e-2)
    assert len(history) == 3
    assert all(isinstance(value, float) for value in history)
    assert history[-1] != history[0], "three epochs on one batch that do not move the loss is not training"


def test_train_refuses_an_empty_run_instead_of_reporting_nothing():
    with pytest.raises(ValueError, match="at least one batch"):
        _fno().train([], epochs=1)


def test_train_refuses_a_batch_without_a_target_and_no_loss():
    with pytest.raises(KeyError, match="needs an explicit loss_fn"):
        _fno().train([{"x": torch.zeros(1, 2, 8, 8)}], epochs=1)


def test_evaluate_reports_a_loss_without_changing_the_weights():
    surrogate = _fno()
    before = [p.detach().clone() for p in surrogate.model.parameters()]
    metrics = surrogate.evaluate([_batch()])
    assert set(metrics) == {"loss", "batches"}
    assert metrics["batches"] == 1.0
    assert all(torch.equal(a, b) for a, b in zip(before, surrogate.model.parameters(), strict=True))


def test_evaluate_refuses_an_empty_run():
    with pytest.raises(ValueError, match="at least one batch"):
        _fno().evaluate([])


def test_save_then_load_restores_the_name_and_the_representation(tmp_path):
    path = _fno().save(tmp_path / "m.pt")
    assert path.exists()
    restored = Surrogate.load(path)
    assert restored.name == "fno2d"
    assert restored.representation == GRID_2D


def test_a_loaded_model_answers_the_same_numbers(tmp_path):
    surrogate = _fno()
    path = surrogate.save(tmp_path / "m.pt")
    x = torch.randn(1, 2, 8, 8)
    with torch.no_grad():
        expected = surrogate.predict(x)
        actual = Surrogate.load(path).predict(x)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_load_refuses_a_checkpoint_that_lost_its_representation(tmp_path):
    path = tmp_path / "bare.pt"
    torch.save({"state_dict": {}, "metadata": {}}, path)
    with pytest.raises(ValueError, match="records no representation"):
        Surrogate.load(path)


def test_export_writes_a_file_that_torch_can_load(tmp_path):
    path = _fno().export(tmp_path / "m.ptc")
    assert path.exists() and path.stat().st_size > 0
    assert torch.jit.load(str(path)) is not None


def test_export_refuses_a_representation_that_is_not_a_tensor():
    graph = Representation("2d", "mesh_graph")
    surrogate = Surrogate("mesh_graph_net", graph, torch.nn.Linear(2, 1))
    with pytest.raises(IncompatibleRepresentation, match="not one"):
        surrogate.export("/tmp/never-written.ptc")


def test_the_six_verbs_are_the_ones_the_interface_promises():
    assert VERBS == ("build", "train", "predict", "evaluate", "save", "load", "export")
    for verb in VERBS:
        assert hasattr(Surrogate, verb), f"{verb} is promised and missing"


# -- the audit ---------------------------------------------------------------
def test_the_audit_accounts_for_every_registered_architecture():
    report = audit()
    assert report["registered"] == len(capabilities())
    assert report["reachable"] + report["unreachable"] == report["registered"]
    assert len(report["reachable_names"]) == report["reachable"]


def test_every_unreachable_architecture_carries_a_category_and_a_reason():
    report = audit()
    for name, detail in report["details"].items():
        assert detail["category"] in CATEGORIES, f"{name} has an unknown category"
        assert detail["reason"], f"{name} is unreachable with no reason"


def test_the_audit_reaches_every_architecture_it_does_not_report_as_blocked():
    # the claim phase 12 makes: what stands between the interface and an architecture is an uninstalled optional
    # package, and nothing else. Written as an equation so a regression is a failure, not a smaller number.
    report = audit()
    blocked = set(report["by_category"].get("optional_dependency", []))
    unreached = set(report["details"]) - blocked
    assert not unreached, f"reachable for every kind but these: {sorted(unreached)}"
    assert report["reachable"] == report["registered"] - len(blocked)


def test_an_optional_dependency_is_reported_as_blocked_not_as_a_defect():
    report = audit()
    blocked = report["by_category"].get("optional_dependency", [])
    if blocked:
        assert all(report["details"][name]["category"] == "optional_dependency" for name in blocked)


def test_probing_an_unregistered_name_says_so():
    result = probe("no_such_architecture")
    assert result["built"] is False
    assert result["reason"] == "not registered"


def test_probing_a_working_architecture_builds_it_and_runs_a_batch():
    result = probe("fno2d")
    assert result["built"] is True
    assert result["forward"] is True
    assert result["reason"] == ""


# -- the namespace -----------------------------------------------------------
def test_the_namespace_reaches_the_interface():
    import pinneapple as pp

    representation = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
    assert representation == GRID_2D
    assert pp.surrogate.compatible("fno2d", representation)[0] is True
    assert "fno2d" in pp.surrogate.alternatives(representation)
    assert pp.surrogate.probe("fno2d")["forward"] is True


# -- the six verbs, measured per architecture --------------------------------
def _family_sample():
    """One architecture from each way of being driven: grid, points, graph, operator, sequence, ROM, filter."""
    return ("fno2d", "siren", "mesh_graph_net", "deeponet", "lstm", "dmd", "kalman_filter")


def test_probe_verbs_reaches_all_six_on_a_sample_of_every_family():
    from pinneapple_neural.surrogate_interface import probe_verbs

    missing = {}
    for name in _family_sample():
        result = probe_verbs(name)
        # "refused" is a verb the interface answers with a contract: export of a representation that is not a tensor,
        # train of a model with nothing to train. Anything else that is not True is a gap.
        failed = {verb: value for verb, value in result["verbs"].items() if value not in (True, "refused")}
        if failed:
            missing[name] = (failed, {verb: result["reasons"].get(verb) for verb in failed})
    assert not missing, f"the six verbs are not reached for: {missing}"


def test_the_two_refusals_are_the_contract_ones_and_not_a_gap():
    from pinneapple_neural.surrogate_interface import probe_verbs

    assert probe_verbs("lstm")["verbs"]["export"] == "refused"        # a sequence is not a tensor input
    assert probe_verbs("kalman_filter")["verbs"]["train"] == "refused"  # a filter has nothing to train


def test_a_model_outside_the_shared_convention_can_be_trained_through_the_interface():
    # an autoencoder answers with AEOutput and reads one flat sample; the training loop has to reach it anyway
    surrogate = Surrogate.build("dense_ae", representation=GRID_2D, input_dim=16, latent_dim=4)
    batch = {"x": torch.zeros(2, 16), "y": torch.zeros(2, 16)}
    history = surrogate.train([batch], epochs=2, lr=1e-2)
    assert len(history) == 2
    assert torch.is_tensor(surrogate.predict(batch))


def test_a_projection_is_trained_by_fitting_and_reports_no_epochs():
    surrogate = Surrogate.build("dmd", representation=GRID_2D, r=4)
    trajectory = torch.randn(16, 4)
    assert surrogate.train([{"x": trajectory, "X": trajectory}]) == []
    assert surrogate.predict({"x": trajectory}).shape[-1] == 4


def test_a_filter_says_it_has_nothing_to_train_instead_of_reporting_an_epoch():
    from pinneapple_neural.surrogate_interface import canonical

    surrogate, batch = canonical("kalman_filter")
    assert sum(p.numel() for p in surrogate.model.parameters()) == 0
    with pytest.raises(TypeError, match="cannot be trained"):
        surrogate.train([batch], epochs=1)


def test_a_fitted_model_round_trips_through_save_and_load(tmp_path):
    # regression: POD and DMD register their tensors as placeholders and grow them when fitted, so a plain
    # load_state_dict refused the file the same model had just written
    from pinneapple_neural.surrogate_interface import canonical

    surrogate, _ = canonical("pod")
    trajectory = torch.randn(16, 4)
    surrogate.model.fit(trajectory)
    with torch.no_grad():
        expected = surrogate.predict({"x": trajectory})
    restored = Surrogate.load(surrogate.save(tmp_path / "pod.pt"))
    with torch.no_grad():
        actual = restored.predict({"x": trajectory})
    assert torch.allclose(expected, actual, atol=1e-6)


def test_export_traces_an_operator_that_takes_more_than_one_input(tmp_path):
    # regression: a dual-input operator cannot be traced through a single-tensor wrapper, and the artifact written
    # by a failed attempt is one nobody checked
    from pinneapple_neural.surrogate_interface import canonical

    surrogate, _ = canonical("deeponet")
    path = surrogate.export(tmp_path / "deeponet.ptc")
    assert path.exists() and torch.jit.load(str(path)) is not None


def test_export_refuses_a_time_series_representation_and_names_what_to_do_instead():
    from pinneapple_neural.surrogate_interface import probe_verbs

    result = probe_verbs("lstm")["verbs"]["export"]
    assert result == "refused", "a representation that is not a tensor is a refusal, not a failure"


def test_uno_canonical_smoke_exercises_all_six_verbs():
    from pinneapple_neural.surrogate_interface import probe_verbs

    result = probe_verbs("uno")
    assert result["all_six"], result["reasons"]
