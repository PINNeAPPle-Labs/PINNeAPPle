"""Real PyTorch integrations: exercise the existing registry, Arena and FieldBench trainers."""
import numpy as np
import pytest
import torch

import pinneapple as pp
from pinneapple_arena.fieldbench import FieldDataset, FieldSample


def _data():
    samples = []
    for i in range(5):
        points = np.stack([np.linspace(0, 1, 12), np.full(12, i / 5), np.zeros(12)], axis=-1)
        values = (points[:, :1] + points[:, 1:2]).astype(np.float32)
        samples.append(FieldSample(str(i), points.astype(np.float32), values))
    return FieldDataset("analytic", samples, {"train": ["0", "1", "2"], "val": ["3"], "test": ["4"]})


def test_field_auto_trains_actual_rows_and_explicitly_scores_test():
    data = _data()
    result = pp.surrogate.auto(
        data, architectures=["pointnet", "deeponet"],
        space={"pointnet": {"dim": [8, 16], "depth": [1], "dropout": [0.0]},
               "deeponet": {"hidden": [8], "modes": [4], "depth": [1]}},
        training_space={"lr": [1e-3], "batch_size": [1]}, device="cpu",
        budget=pp.surrogate.budget(max_trials=3, rungs=(1, 2), reduction_factor=2),
    )
    assert result.best is not None, result.describe()
    assert result.best.epochs == 2
    assert {t.architecture for t in result.trials if t.status == "completed"} == {"pointnet", "deeponet"}
    pointnet = [t for t in result.trials if t.architecture == "pointnet" and t.epochs == 1]
    assert len({t.details[0]["params_m"] for t in pointnet}) == 2
    assert not result.metadata["test_evaluated"]
    assert result.evaluate(data)["split"] == "test"


def test_explicit_registry_dimensions_and_grid():
    rep = pp.surrogate.representation("2d", "structured_grid", ("u",))
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(1, 2, 8, 8, generator=generator)
    y = x[:, :1].clone()
    val = x * 2
    result = pp.surrogate.auto(
        rep, [{"x": x, "y": y}], [{"x": val, "y": val[:, :1]}],
        architectures=["fno2d"], space={"fno2d": {"width": [8, 16]}},
        model_kwargs={"fno2d": {"in_channels": 2, "out_channels": 1, "modes1": 4, "modes2": 4}},
        training_space={"lr": [1e-3], "weight_decay": [0.0]},
        budget=pp.surrogate.budget(max_trials=2, epochs_per_trial=1),
    )
    assert result.best_model is not None, result.describe()
    assert len({t.details[0]["params"] for t in result.trials if t.status == "completed"}) == 2


def test_field_gate_rejects_candidate_and_cannot_see_test():
    seen = []

    def reject(validation, predictions):
        seen.extend(v.id for v in validation.samples)
        return False

    result = pp.surrogate.auto(
        _data(), architectures=["pointnet"], space={"pointnet": {"dim": [8], "depth": [1]}},
        training_space={}, device="cpu", validation_gate=reject,
        budget=pp.surrogate.budget(max_trials=1, epochs_per_trial=1),
    )
    assert seen == ["3"]
    assert result.best is None
    assert "physics gate rejected" in result.trials[0].error


def test_field_benchmark_routes_to_same_result():
    from pinneapple_neural.auto_surrogate import Result
    result = pp.surrogate.benchmark(_data(), architectures=["pointnet"], seeds=(0,),
                                    workflow={"epochs": 1, "device": "cpu"}, budget_seconds=60)
    assert isinstance(result, Result)
    assert result.metadata["backend"] == "fieldbench"
    assert not result.metadata["test_evaluated"]


def test_arena_problem_uses_shared_campaign(tmp_path):
    from pinneapple_neural.auto_surrogate import Result
    problem = pp.arena.get_problem("poisson_2d")
    result = pp.surrogate.auto(
        problem, architectures=["vanilla_pinn"],
        budget=pp.surrogate.budget(max_trials=1, rungs=(1, 2)), seeds=(0,),
        arena_options={"n_train": 8, "n_bc": 8, "n_col": 8, "grid_n": 4, "physics_aware": True},
    )
    assert isinstance(result, Result)
    assert result.best is not None, result.describe()
    assert result.best.epochs == 2
    assert result.best.details[0]["physics_residual"] is not None
    points = np.array([[0.17, 0.23], [0.41, 0.76], [0.39, 0.81]])
    ref = problem.analytical(points[:, 0], points[:, 1])["u"]
    report_path = tmp_path / "arena_frozen.json"
    assessed = result.evaluate({"points": points, "reference": ref, "field_names": ["u"],
                                "reference_origin": "analytic Poisson fixture"},
                               report_path=report_path)
    assert assessed["split"] == "caller_reference"
    assert np.isfinite(assessed["accuracy"])
    assert assessed["qualification"] == "NOT_ASSESSED"
    assert report_path.is_file()
    _, _, _, _, selection_points, selection_values, fields = problem.supervised_data(8, 8, 4)
    with pytest.raises(ValueError, match="repeats"):
        result.evaluate({"points": selection_points[::-1], "reference": selection_values[::-1],
                         "field_names": fields})


def test_serialized_structural_row_participates_in_campaign():
    data = _data()
    result = pp.surrogate.auto(
        data, architectures=["serialized_point_regressor"],
        space={"serialized_point_regressor": {"width": [8, 16], "heads": [2],
                                              "depth": [1], "patch_size": [4]}},
        training_space={}, device="cpu",
        budget=pp.surrogate.budget(max_trials=2, epochs_per_trial=1),
    )
    assert result.best is not None, result.describe()
    successful = [row for row in result.trials if row.status == "completed"]
    assert len(successful) == 2
    assert len({row.details[0]["params_m"] for row in successful}) == 2
    assert result.evaluate(data)["split"] == "test"


def test_adaptive_field_search_with_measured_gate_and_frozen_test():
    from pinneapple_veriphysics.check_record import CheckReport, CheckResult

    validation_ids = []
    test_ids = []

    def finite_gate(dataset, predictions, seen):
        seen.extend(s.id for s in dataset.samples)
        # A measured software-test fixture, not a PDE or engineering qualification.
        nonfinite = sum(int((~np.isfinite(p)).sum()) for p in predictions)
        return CheckReport.of("finite-output fixture", [
            CheckResult("finite_output", "pass" if nonfinite == 0 else "fail",
                        float(nonfinite), 0.0)])

    data = _data()
    result = pp.surrogate.auto(
        data, architectures=["pointnet"],
        space={"pointnet": {"dim": [8, 16], "depth": [1]}},
        training_space={"lr": ("float", (1e-4, 1e-3, "log"))},
        budget=pp.surrogate.budget(max_trials=2, epochs_per_trial=1, sampler="random"),
        validation_gate=lambda d, p: finite_gate(d, p, validation_ids),
        required_checks=("finite_output",), device="cpu",
    )
    assert result.best is not None, result.describe()
    assert set(validation_ids) == {"3"}
    assert result.metadata["qualification"] == "NOT_ASSESSED"
    assert result.best.details[0]["validation_gate"]["passed"]
    evaluated = result.evaluate(
        data, verification_gate=lambda d, p: finite_gate(d, p, test_ids),
        required_checks=("finite_output",))
    assert test_ids == ["4"]
    assert evaluated["verification_status"] == "CHECKS_PASSED"
    assert evaluated["qualification"] == "NOT_ASSESSED"
