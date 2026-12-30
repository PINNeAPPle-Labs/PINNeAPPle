"""Resume a single CPU registry fit at a complete Adam epoch."""

from __future__ import annotations

import math
from unittest.mock import Mock, create_autospec

import pytest
import torch

from pinneapple_neural.auto_surrogate import Budget, TrainingCancelled, search
from pinneapple_neural.surrogate_interface import EpochControlError, Representation, Surrogate

GRID = Representation("2d", "structured_grid", ("u", "v"))


@pytest.fixture(scope="module", autouse=True)
def single_threaded_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


class CPUCheckpoint:
    """One trusted local file, one writer and a fixed training recipe."""

    def __init__(self, path, stop_at=None):
        self.path = path
        self.stop_at = stop_at
        self.executed = []

    def restore(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.8)
        if not self.path.exists():
            return []
        state = torch.load(self.path, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["adam"])
        self.scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        return state["history"]

    def after_epoch(self, history):
        self.scheduler.step()
        self.executed.append(len(history))
        if len(history) == self.stop_at:
            torch.save(
                {
                    "model": self.model.state_dict(),
                    "adam": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "rng": torch.get_rng_state(),
                    "history": history,
                },
                self.path,
            )
            raise TrainingCancelled


def test_resume_matches_uninterrupted_fno(tmp_path):
    """Run the same CPU plan continuously and as epochs 1–5 plus 6–12."""
    generator = torch.Generator().manual_seed(2026)

    def batch():
        x = torch.randn(2, 2, 8, 8, generator=generator)
        return {"x": x, "y": 0.6 * x[:, :1] - 0.25 * x[:, 1:]}

    def loss(out, row):
        # Dropout exercises RNG restoration. Validation is deterministic.
        out = torch.nn.functional.dropout(out, p=0.1, training=torch.is_grad_enabled())
        return torch.nn.functional.mse_loss(out, row["y"])

    train, validate = [batch(), batch()], [batch()]

    def run(control):
        return search(
            GRID,
            train,
            validate,
            architectures=["fno2d"],
            space={"fno2d": [{"width": 8, "modes1": 4, "modes2": 4, "layers": 2}]},
            budget=Budget(max_trials=1, epochs_per_trial=12),
            seed=42,
            loss_fn=loss,
            epoch_control=control,
        )

    full = run(CPUCheckpoint(tmp_path / "full.pt"))
    path = tmp_path / "interrupted.pt"
    first = CPUCheckpoint(path, stop_at=5)
    with pytest.raises(TrainingCancelled):
        run(first)
    second = CPUCheckpoint(path)
    resumed = run(second)

    assert first.executed == list(range(1, 6))
    assert second.executed == list(range(6, 13))
    assert resumed.best.settings == full.best.settings
    assert resumed.best.seeds == full.best.seeds == (42,)
    assert resumed.best.history == full.best.history
    assert resumed.best.score == full.best.score
    with torch.no_grad():
        assert torch.equal(
            resumed.best_model.predict(validate[0]), full.best_model.predict(validate[0])
        )


@pytest.mark.parametrize("when", ["restore", "after_epoch"])
def test_cancellation_propagates_without_scoring(monkeypatch, when):
    score = Mock()
    monkeypatch.setattr(Surrogate, "evaluate", score)
    control = Mock()
    control.restore.return_value = []
    getattr(control, when).side_effect = TrainingCancelled("stop")
    with pytest.raises(TrainingCancelled, match="stop"):
        search(
            GRID,
            [{"x": torch.zeros(1, 2, 8, 8), "y": torch.zeros(1, 1, 8, 8)}],
            [{"x": torch.ones(1, 2, 8, 8), "y": torch.ones(1, 1, 8, 8)}],
            budget=Budget(max_trials=1, epochs_per_trial=1),
            architectures=["fno2d"],
            epoch_control=control,
        )
    score.assert_not_called()


def test_fit_only_model_refuses_control_before_fitting(monkeypatch):
    surrogate = Surrogate.build("dmd", representation=GRID, r=4)
    trajectory = torch.randn(16, 4)
    fit = create_autospec(surrogate.model.fit, side_effect=surrogate.model.fit)
    monkeypatch.setattr(surrogate.model, "fit", fit)
    control = Mock()
    with pytest.raises(EpochControlError, match="epoch_control.*Adam"):
        surrogate.train([{"x": trajectory, "X": trajectory}], epoch_control=control)
    fit.assert_not_called()
    control.restore.assert_not_called()


def test_search_propagates_the_fit_only_refusal():
    with pytest.raises(EpochControlError, match="epoch_control.*Adam"):
        search(
            GRID,
            [{}],
            [{}],
            architectures=["dmd"],
            model_kwargs={"dmd": {"r": 4}},
            budget=Budget(max_trials=1),
            epoch_control=Mock(),
        )


@pytest.mark.parametrize("case", ["frozen", "invalid_lr", "detached", "disconnected"])
def test_epoch_control_never_falls_back_to_fit(case):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()), requires_grad=case != "frozen")

        def forward(self, x):
            return self.scale * x

        def fit(self, x):
            pytest.fail("A controlled fit must not call fit()")

    surrogate = Surrogate("scale", GRID, Model())
    control = Mock()
    control.restore.return_value = []
    with pytest.raises(EpochControlError, match="epoch_control.*Adam"):
        surrogate.train(
            [{"x": torch.ones(1)}],
            lr=-1.0 if case == "invalid_lr" else 0.001,
            loss_fn=lambda out, row: out.detach().sum().requires_grad_(case == "disconnected"),
            epoch_control=control,
        )
    control.after_epoch.assert_not_called()
    if case in {"frozen", "invalid_lr"}:
        control.restore.assert_not_called()


@pytest.mark.parametrize("restored", [None, [1.0, 0.5], [float("nan")], ["bad"]])
def test_restore_needs_a_valid_history_within_budget(restored):
    control = Mock()
    control.restore.return_value = restored
    surrogate = Surrogate("linear", GRID, torch.nn.Linear(1, 1))
    with pytest.raises(EpochControlError):
        surrogate.train([{}], epochs=1, epoch_control=control)
    control.after_epoch.assert_not_called()


def test_finished_history_skips_training_and_callbacks():
    control = Mock()
    control.restore.return_value = (1.0, 0.5)
    surrogate = Surrogate("linear", GRID, torch.nn.Linear(1, 1))
    assert surrogate.train([{}], epochs=2, epoch_control=control) == [1.0, 0.5]
    control.after_epoch.assert_not_called()


def test_each_callback_gets_its_own_complete_history():
    restored = [1.0]
    control = Mock()
    control.restore.return_value = restored
    surrogate = Surrogate("linear", GRID, torch.nn.Linear(1, 1))
    batch = {"input": torch.ones(1, 1), "y": torch.zeros(1, 1)}
    history = surrogate.train([batch], epochs=3, epoch_control=control)
    assert restored == [1.0]
    assert [call.args[0] for call in control.after_epoch.call_args_list] == [
        tuple(history[:2]),
        tuple(history),
    ]


def test_control_rejects_a_soft_deadline_or_incomplete_callbacks():
    surrogate = Surrogate("linear", GRID, torch.nn.Linear(1, 1))
    with pytest.raises(EpochControlError, match="fixed"):
        surrogate.train([{}], budget_seconds=1, epoch_control=Mock())
    with pytest.raises(EpochControlError, match="after_epoch"):
        surrogate.train([{}], epoch_control=Mock(spec=["restore"]))


@pytest.mark.parametrize(
    ("budget", "seeds"),
    [
        (Budget(max_trials=2), None),
        (Budget(max_trials=1, rungs=(1, 2)), None),
        (Budget(max_trials=1, max_seconds=5), None),
        (Budget(max_trials=1), (0, 1)),
    ],
)
def test_control_is_restricted_to_one_fixed_length_fit(budget, seeds):
    with pytest.raises(EpochControlError, match="one fit"):
        search(GRID, [{}], [{}], budget=budget, seeds=seeds, epoch_control=Mock())


@pytest.mark.parametrize("bad_loss", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_controlled_loss_refuses_before_backward_or_checkpoint(bad_loss):
    model = torch.nn.Linear(1, 1, bias=False)
    initial = model.weight.detach().clone()
    backward = Mock()
    model.weight.register_hook(backward)
    surrogate = Surrogate("linear", GRID, model)
    control = Mock()
    control.restore.return_value = []
    batch = {"input": torch.ones(1, 1)}

    with pytest.raises(EpochControlError, match="finite Adam losses"):
        surrogate.train(
            [batch],
            loss_fn=lambda out, row: out.sum() + bad_loss,
            epoch_control=control,
        )

    control.restore.assert_called_once()
    control.after_epoch.assert_not_called()
    backward.assert_not_called()
    assert torch.equal(model.weight, initial)


@pytest.mark.parametrize("bad_loss", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_controlled_loss_is_never_scored(monkeypatch, bad_loss):
    score = Mock(return_value={"loss": 1.0})
    monkeypatch.setattr(Surrogate, "evaluate", score)
    control = Mock()
    control.restore.return_value = []
    batch = {"x": torch.ones(1, 2, 8, 8), "y": torch.zeros(1, 1, 8, 8)}

    def loss(out, row):
        normal = torch.nn.functional.mse_loss(out, row["y"])
        return normal + bad_loss if torch.is_grad_enabled() else normal

    with pytest.raises(EpochControlError, match="finite Adam losses"):
        search(
            GRID,
            [batch],
            [batch],
            budget=Budget(max_trials=1, epochs_per_trial=1),
            architectures=["fno2d"],
            loss_fn=loss,
            epoch_control=control,
        )

    control.after_epoch.assert_not_called()
    score.assert_not_called()


def test_nonfinite_epoch_mean_from_finite_batches_refuses_checkpoint():
    model = torch.nn.Linear(1, 1, bias=False).double()
    surrogate = Surrogate("linear", GRID, model)
    control = Mock()
    control.restore.return_value = []
    batch = {"input": torch.ones(1, 1, dtype=torch.float64)}

    with pytest.raises(EpochControlError, match="finite epoch losses"):
        surrogate.train(
            [batch, batch],
            loss_fn=lambda out, row: out.sum() * 0 + 1e308,
            epoch_control=control,
        )

    control.after_epoch.assert_not_called()


@pytest.mark.parametrize("bad_loss", [float("nan"), float("inf"), -float("inf")])
def test_uncontrolled_nonfinite_loss_keeps_existing_behavior(bad_loss):
    model = torch.nn.Linear(1, 1, bias=False)
    initial = model.weight.detach().clone()
    surrogate = Surrogate("linear", GRID, model)
    batch = {"input": torch.ones(1, 1)}

    history = surrogate.train([batch], loss_fn=lambda out, row: out.sum() + bad_loss)

    assert len(history) == 1
    if math.isnan(bad_loss):
        assert math.isnan(history[0])
    else:
        assert history[0] == bad_loss
    assert torch.isfinite(model.weight).all()
    assert not torch.equal(model.weight, initial)
