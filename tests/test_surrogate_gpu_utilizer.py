"""The adapter's checkpoint contract runs without GPU Utilizer, Redis or a GPU."""

import random
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from pinneapple_neural.gpu_utilizer_adapter import SurrogateFit, surrogate_task
from pinneapple_neural.surrogate_interface import Surrogate
from tests._surrogate_gpu_worker import prepare, schedule

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="local flock checkpoints")
SPEC = {"id": "trial", "seed": 42, "epochs": 4}


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def fit(tmp_path):
    return SurrogateFit(tmp_path, "grid-v1", prepare, schedule)


def context(stop_at=None):
    seen = []
    return SimpleNamespace(
        task=SimpleNamespace(tenant_id="t", team_id=None, project_id=None, user_id="alice"),
        job_id="job",
        worker_id="worker",
        progress=seen.append,
        is_cancelled=lambda: len(seen) == stop_at,
        seen=seen,
    )


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def test_only_registration_needs_gpu_utilizer(fit, monkeypatch):
    monkeypatch.setitem(sys.modules, "gpu_utilizer", None)
    decorate = surrogate_task("test.fit", checkpoint_dir=fit.checkpoint_dir, recipe=fit.recipe)
    with pytest.raises(ImportError, match=r"pinneapple\[gpu-utilizer\]"):
        fit.register("test.fit")
    with pytest.raises(ImportError, match=r"pinneapple\[gpu-utilizer\]"):
        decorate(prepare)


def test_decorator_builds_inputs_only_on_the_worker(fit, tmp_path, monkeypatch):
    gpu_task = Mock(return_value=lambda handler: handler)
    monkeypatch.setitem(sys.modules, "gpu_utilizer", SimpleNamespace(gpu_task=gpu_task))
    inputs = Mock(side_effect=prepare)

    @surrogate_task(
        "study.fit",
        checkpoint_dir=str(tmp_path),
        recipe="grid-v1",
        scheduler=schedule,
        max_epochs=4,
        timeout=120,
    )
    def train_grid(seed):
        """Train the grid model."""
        return inputs(seed)

    gpu_task.assert_called_once_with(
        "study.fit", task_type="training", allow_batching=False, timeout=120, retries=0
    )
    assert train_grid.__name__ == "train_grid"
    assert train_grid.__doc__ == "Train the grid model."
    with pytest.raises(ValueError, match="specification"):
        train_grid(context(), dict(SPEC, epochs=5))
    inputs.assert_not_called()
    assert train_grid(context(2), SPEC) is None
    assert fit(context(), SPEC)["epochs_run"] == 2
    assert train_grid(context(), SPEC)["cached"]
    inputs.assert_called_once_with(SPEC["seed"])


def test_decorator_rejects_async_preparation_before_registration(tmp_path):
    async def build(seed):
        return prepare(seed)

    with pytest.raises(TypeError, match="synchronous"):
        surrogate_task("study.fit", checkpoint_dir=tmp_path, recipe="grid-v1")(build)


@pytest.mark.parametrize("stop", [2, 4])
def test_cancel_before_scoring_then_resume_and_reuse(fit, tmp_path, stop, monkeypatch):
    original_rng = random.getstate(), torch.get_rng_state()
    path = tmp_path / "trial.pt"
    with monkeypatch.context() as patch:
        evaluate = Mock()
        patch.setattr(Surrogate, "evaluate", evaluate)
        ctx = context(stop)
        assert fit(ctx, SPEC) is None
        evaluate.assert_not_called()
        assert ctx.seen == [i / 4 for i in range(1, stop + 1)]
        assert "score" not in read(path)

    ctx = context()
    result = fit(ctx, SPEC)
    assert ctx.seen == [i / 4 for i in range(stop + 1, 5)]
    assert result["epochs_run"] == 4 - stop
    assert not result["cached"]
    reference = fit(context(), dict(SPEC, id="full"))
    assert reference["score"] == result["score"]
    resumed, full = read(path), read(tmp_path / "full.pt")
    for field in ("model", "adam", "scheduler", "history", "torch_rng", "python_rng"):
        torch.testing.assert_close(resumed[field], full[field], rtol=0, atol=0)
    before = path.read_bytes()
    cached = replace(fit, prepare=Mock(side_effect=AssertionError))
    assert cached(context(), SPEC) == {"score": result["score"], "epochs_run": 0, "cached": True}
    assert path.read_bytes() == before
    assert random.getstate() == original_rng[0]
    assert torch.equal(torch.get_rng_state(), original_rng[1])


def test_cancelled_before_start_never_builds_the_model(fit, tmp_path):
    assert replace(fit, prepare=Mock(side_effect=AssertionError))(context(0), SPEC) is None
    assert not list(tmp_path.iterdir())


def test_completed_duplicate_cancelled_during_checkpoint_read(fit, tmp_path):
    fit(context(), SPEC)
    path = tmp_path / "trial.pt"
    before = path.read_bytes()
    cached = replace(fit, prepare=Mock(side_effect=AssertionError))
    ctx = context()
    # First check occurs before reading the checkpoint; the next observes cancellation.
    ctx.is_cancelled = Mock(side_effect=[False, True])
    assert cached(ctx, SPEC) is None
    assert ctx.is_cancelled.call_count == 2
    assert ctx.seen == []
    assert path.read_bytes() == before


@pytest.mark.parametrize("mode", ["cancel", "prepare_failure"])
def test_id_is_unbound_until_first_checkpoint(fit, tmp_path, mode):
    ctx = context()
    if mode == "cancel":
        # Cancel after lock acquisition and before any epoch is saved.
        ctx.is_cancelled = Mock(side_effect=[False, True, True])
        assert fit(ctx, SPEC) is None
    else:
        unsuccessful = replace(fit, prepare=Mock(side_effect=RuntimeError("prepare failed")))
        with pytest.raises(RuntimeError, match="prepare failed"):
            unsuccessful(ctx, SPEC)
    assert not (tmp_path / "trial.pt").exists()
    other = context()
    other.task.user_id = "bob"
    assert fit(other, SPEC)["epochs_run"] == SPEC["epochs"]
    assert read(tmp_path / "trial.pt")["identity"]["owner"][-1] == "bob"
    # Once published, the original owner cannot use that checkpoint.
    with pytest.raises(ValueError, match="already bound"):
        fit(context(), SPEC)


def test_resetting_only_adam_moments_changes_the_result(fit, tmp_path):
    fit(context(2), SPEC)
    path = tmp_path / "trial.pt"
    partial = read(path)
    fit(context(), SPEC)
    reference = read(path)
    for parameter in partial["adam"]["state"].values():
        parameter["exp_avg"].zero_()
        parameter["exp_avg_sq"].zero_()
    torch.save(partial, path)
    fit(context(), SPEC)
    altered = read(path)
    assert reference["score"] != altered["score"]
    assert altered["scheduler"] == reference["scheduler"]
    assert torch.equal(altered["torch_rng"], reference["torch_rng"])
    assert altered["python_rng"] == reference["python_rng"]


@pytest.mark.parametrize(
    "change",
    [
        {"id": "../escape"},
        {"id": "/absolute"},
        {"id": None},
        {"seed": True},
        {"seed": -1},
        {"epochs": 101},
        {"epochs": False},
        {"prepare": "untrusted"},
    ],
)
def test_refuse_invalid_queue_input_before_creating_files(fit, tmp_path, change):
    with pytest.raises(ValueError, match="specification"):
        fit(context(), SPEC | change)
    assert not list(tmp_path.iterdir())


def test_refuse_conflicts_even_on_completed_trial(fit, tmp_path):
    fit(context(), SPEC)
    path = tmp_path / "trial.pt"
    before = path.read_bytes()
    other = context()
    other.task.user_id = "bob"
    for adapter, ctx, spec in [
        (fit, other, SPEC),
        (fit, context(), dict(SPEC, seed=7)),
        (fit, context(), dict(SPEC, epochs=5)),
        (replace(fit, recipe="grid-v2"), context(), SPEC),
        (replace(fit, scheduler=None), context(), SPEC),
    ]:
        with pytest.raises(ValueError, match="already bound"):
            adapter(ctx, spec)
        assert path.read_bytes() == before


def test_a_second_writer_cannot_start_during_cancellation(fit, tmp_path):
    import fcntl

    with (tmp_path / "trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            fit(context(), SPEC)
    assert not (tmp_path / "trial.pt").exists()


@pytest.mark.parametrize("target", ["torch.save", "os.replace"])
def test_failed_publish_preserves_last_epoch_and_removes_temp(fit, tmp_path, monkeypatch, target):
    fit(context(1), SPEC)
    path = tmp_path / "trial.pt"
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(target, Mock(side_effect=OSError("interrupted write")))
        with pytest.raises(RuntimeError, match="interrupted write"):
            fit(context(), SPEC)
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == {path, path.with_suffix(".lock")}
    assert fit(context(), SPEC)["epochs_run"] == 3


def test_inconsistent_checkpoint_is_never_used_as_a_cache_hit(fit, tmp_path):
    fit(context(1), SPEC)
    path = tmp_path / "trial.pt"
    state = read(path)
    torch.save(dict(state, score=0.0), path)
    with pytest.raises(ValueError, match="invalid completed"):
        fit(context(), SPEC)
    torch.save(dict(state, epoch=3), path)
    with pytest.raises(ValueError, match="inconsistent"):
        fit(context(), SPEC)


def test_resume_without_scheduler(fit):
    plain = replace(fit, scheduler=None)
    assert plain(context(1), SPEC) is None
    assert plain(context(), SPEC)["epochs_run"] == 3


def test_no_compatible_candidate_fails_the_job(fit):
    empty = replace(fit, prepare=lambda seed: dict(prepare(seed), architectures=["mesh_graph_net"]))
    with pytest.raises(RuntimeError, match="no compatible candidate"):
        empty(context(), dict(SPEC, id="empty"))
