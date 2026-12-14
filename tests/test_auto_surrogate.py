"""Choosing a surrogate automatically: filter first, search on validation, claim only what was measured."""
from __future__ import annotations

import pytest
import torch

from pinneapple_neural.auto_surrogate import (
    SPACE,
    Budget,
    Result,
    Trial,
    screen,
    search,
)
from pinneapple_neural.surrogate_interface import Representation

GRID_2D = Representation("2d", "structured_grid", ("u", "v"))


def _batches(n=1):
    return [{"x": torch.randn(n, 2, 8, 8), "y": torch.randn(n, 1, 8, 8)}]


# -- the budget --------------------------------------------------------------
def test_a_budget_of_no_trial_is_refused():
    with pytest.raises(ValueError, match="max_trials must be at least 1"):
        Budget(max_trials=0)


def test_a_non_positive_time_limit_is_refused():
    with pytest.raises(ValueError, match="max_seconds must be positive"):
        Budget(max_seconds=0.0)


def test_a_budget_of_no_epoch_is_refused():
    with pytest.raises(ValueError, match="epochs_per_trial must be at least 1"):
        Budget(epochs_per_trial=0)


# -- the filter comes first --------------------------------------------------
def test_the_filter_keeps_what_fits_and_names_the_reason_for_what_does_not():
    kept, rejected = screen(GRID_2D, ["fno2d", "mesh_graph_net", "vanilla_pinn"])
    assert kept == ["fno2d"]
    assert "mesh_graph" in rejected["mesh_graph_net"]
    assert "point_cloud" in rejected["vanilla_pinn"]


def test_the_filter_covers_every_registered_architecture_when_none_is_named():
    from pinneapple_neural.architectures.capabilities import capabilities

    kept, rejected = screen(GRID_2D)
    assert set(kept) | set(rejected) == set(capabilities())
    assert not set(kept) & set(rejected)


def test_the_search_records_what_the_filter_removed():
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=1, epochs_per_trial=1),
                    architectures=["fno2d", "mesh_graph_net"])
    assert "mesh_graph_net" in result.screened_out
    assert all(trial.architecture != "mesh_graph_net" for trial in result.trials)


# -- the test set is not an argument ----------------------------------------
def test_the_search_has_no_parameter_for_a_test_set():
    import inspect

    parameters = set(inspect.signature(search).parameters)
    assert "train" in parameters and "validate" in parameters
    assert not any("test" in name for name in parameters), (
        "a search that can see the test set will tune against it"
    )


# -- the claim ---------------------------------------------------------------
def test_the_claim_never_says_optimal():
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=2, epochs_per_trial=1),
                    architectures=["fno2d"])
    claim = result.claim
    assert claim.startswith("best observed within the budget")
    assert "not a global optimum" in claim
    assert "optimal" not in claim.replace("not a global optimum", "")


def test_the_claim_names_what_stopped_the_search():
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=1, epochs_per_trial=1),
                    architectures=["fno2d"])
    assert result.stopped_by == "trials"
    assert "stopped by trials" in result.claim


def test_a_search_that_found_nothing_says_so_instead_of_inventing_a_winner():
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=1, epochs_per_trial=1),
                    architectures=["mesh_graph_net"])
    assert result.best is None
    assert result.claim.startswith("no architecture was reachable")
    assert "no winner" in result.claim


def test_a_result_describes_itself_with_the_screened_out_and_the_trials():
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=1, epochs_per_trial=1),
                    architectures=["fno2d", "mesh_graph_net"])
    text = result.describe()
    assert "Screened out before the search" in text
    assert "mesh_graph_net" in text
    assert "Trials, best first" in text


# -- the search --------------------------------------------------------------
def test_the_search_runs_the_grid_and_ranks_by_the_validation_score():
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=3, epochs_per_trial=1),
                    architectures=["fno2d"])
    assert len(result.trials) == 3
    scores = [trial.score for trial in result.trials]
    assert result.best.score == min(scores)


def test_the_search_stops_at_the_trial_limit():
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=2, epochs_per_trial=1),
                    architectures=["fno2d"])
    assert len(result.trials) == 2
    assert result.stopped_by == "trials"


def test_the_search_stops_at_the_time_limit():
    result = search(GRID_2D, _batches(), _batches(),
                    budget=Budget(max_trials=100, max_seconds=1e-9, epochs_per_trial=1),
                    architectures=["fno2d"])
    assert result.stopped_by == "seconds"
    assert result.trials == ()


def test_a_search_with_no_data_is_refused():
    with pytest.raises(ValueError, match="training set and a validation set"):
        search(GRID_2D, [], _batches())
    with pytest.raises(ValueError, match="training set and a validation set"):
        search(GRID_2D, _batches(), [])


def test_a_trial_describes_itself():
    trial = Trial("fno2d", {"hidden_channels": 8}, 0.5, 1.25)
    assert trial.describe() == "fno2d(hidden_channels=8) validation 0.5 in 1.25s"


def test_a_trial_with_no_settings_says_defaults():
    assert "defaults" in Trial("fno2d", {}, 0.5, 1.0).describe()


def test_the_space_covers_every_input_kind_the_registry_uses():
    from pinneapple_neural.architectures.capabilities import capabilities

    kinds = {cap.input_kind for cap in capabilities().values()}
    missing = kinds - set(SPACE)
    assert missing == set(), f"input kinds with no search space: {sorted(missing)}"


def test_the_search_uses_the_probe_table_for_the_required_arguments():
    # the space carries the size; the required constructor arguments come from the probe's own table, so a
    # search cannot drift from what the probe measured
    from pinneapple_neural.surrogate_interface import synthetic

    settings = synthetic("fno2d")
    assert settings is not None
    assert "in_channels" in settings[1]
    result = search(GRID_2D, _batches(), _batches(), budget=Budget(max_trials=1, epochs_per_trial=1),
                    architectures=["fno2d"])
    assert result.best is not None


# -- the namespace -----------------------------------------------------------
def test_the_surrogate_namespace_reaches_the_search():
    import pinneapple as pp

    representation = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
    batches = _batches()
    result = pp.surrogate.auto(representation, batches, batches,
                               budget=pp.surrogate.budget(max_trials=1, epochs_per_trial=1),
                               architectures=["fno2d"])
    assert isinstance(result, Result)
    assert result.best is not None
    kept, rejected = pp.surrogate.screen(representation, ["mesh_graph_net"])
    assert kept == [] and rejected
