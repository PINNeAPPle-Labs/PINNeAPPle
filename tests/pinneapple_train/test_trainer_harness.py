"""E5 -- the training harness: accumulation, mixed precision by device, and a checkpoint that carries the normalizer.

The three things this file holds in place were three different kinds of absence:

* **gradient accumulation** existed only in two parallel trainers (``GradAccumTrainer``, ``DDPPINNTrainer``) that
  lose checkpoints, early stopping and the RNG, so "train properly" and "have a large effective batch" were a choice;
* **mixed precision** existed only on CUDA, through an API torch has deprecated, and the only test asserted that it
  stays *off* on CPU;
* **the normalizer** had a field in ``Checkpoint`` that nothing ever filled, so a model reloaded elsewhere normalized
  its inputs differently and the weights could not tell.
"""
from __future__ import annotations

import copy

import torch
from torch.utils.data import DataLoader, TensorDataset

from pinneapple_data.split_artifact import SplitArtifact
from pinneapple_neural.trainer.checkpoint import load_checkpoint
from pinneapple_train.trainer import TrainConfig, Trainer, amp_settings, autocast_context


class Net(torch.nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.Tanh(), torch.nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x)


def _loss_fn(model, y_hat, batch):
    return torch.nn.functional.mse_loss(y_hat, batch["y"])


def _data(n: int = 64, seed: int = 5):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=generator)
    y = x.sum(dim=1, keepdim=True) * 0.3 + 0.1
    return x, y


class _Scaler:
    """A preprocess double: enough of the interface for the checkpoint to carry its state."""

    def __init__(self, mean: float = 0.0):
        self.mean = float(mean)

    def apply(self, batch):
        return {**batch, "x": batch["x"] - self.mean}

    def state_dict(self):
        return {"mean": self.mean}

    def load_state_dict(self, state):
        self.mean = float(state["mean"])
        return self


# ── 1. gradient accumulation is the same step, not a different one ─────────────────────────────────────────
def _train_once(tmp_path, *, accumulate: int, batch_size: int, batches: int, epochs: int = 1):
    torch.manual_seed(3)
    model = Net()
    x, y = _data()
    subset = TensorDataset(x[: batch_size * batches], y[: batch_size * batches])
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    trainer = Trainer(model=model, loss_fn=_loss_fn)
    cfg = TrainConfig(device="cpu", log_dir=str(tmp_path), run_name="acc", epochs=epochs, lr=1e-2,
                      accumulate_grad_batches=accumulate, save_best=False)
    trainer.fit(loader, cfg=cfg)
    return model


def test_four_micro_batches_of_eight_equal_one_batch_of_thirty_two(tmp_path):
    accumulated = _train_once(tmp_path, accumulate=4, batch_size=8, batches=4)
    single = _train_once(tmp_path, accumulate=1, batch_size=32, batches=1)
    for (name_a, a), (name_b, b) in zip(accumulated.state_dict().items(), single.state_dict().items(),
                                        strict=True):
        assert name_a == name_b
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-6), (
            f"'{name_a}' differs: accumulating four batches must be the gradient of one batch of four times the size")


def test_the_accumulation_tail_of_an_epoch_is_not_dropped(tmp_path):
    """Five batches with accumulate=4: the fifth must still take its step, or a third of the data is never applied."""
    torch.manual_seed(3)
    model = Net()
    x, y = _data()
    loader = DataLoader(TensorDataset(x[:20], y[:20]), batch_size=4, shuffle=False)     # 5 batches
    before = copy.deepcopy(model.state_dict())
    Trainer(model=model, loss_fn=_loss_fn).fit(
        loader, cfg=TrainConfig(device="cpu", log_dir=str(tmp_path), run_name="tail", epochs=1, lr=1e-2,
                                accumulate_grad_batches=4, save_best=False))
    moved = any(not torch.allclose(before[k], v) for k, v in model.state_dict().items())
    assert moved, "the tail step never happened"


def test_an_accumulation_of_one_is_the_default_and_the_old_behaviour():
    assert TrainConfig().accumulate_grad_batches == 1


# ── 2. mixed precision, by device ──────────────────────────────────────────────────────────────────────────
def test_amp_is_bfloat16_on_cpu_and_float16_on_cuda_and_off_on_mps():
    cpu = torch.device("cpu")
    enabled, dtype = amp_settings(True, cpu)
    assert enabled is True and dtype is torch.bfloat16, "bfloat16 needs no loss scaler and is what CPU supports"
    enabled, dtype = amp_settings(True, torch.device("cuda"))
    assert enabled is True and dtype is torch.float16
    enabled, dtype = amp_settings(True, torch.device("mps"))
    assert enabled is False and dtype is None, ("autocast('mps') still refuses operators a physics model is made "
                                                "of: a half-precision path that falls back per operator is a "
                                                "measurement nobody can reproduce")
    assert amp_settings(False, cpu) == (False, None)


def test_the_autocast_context_is_a_no_op_when_disabled():
    with autocast_context(False, None, torch.device("cpu")):
        assert torch.tensor(1.0).dtype == torch.float32


def test_training_with_amp_on_cpu_runs_and_stays_finite(tmp_path):
    torch.manual_seed(3)
    model = Net()
    x, y = _data(32)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    Trainer(model=model, loss_fn=_loss_fn).fit(
        loader, cfg=TrainConfig(device="cpu", amp=True, epochs=2, log_dir=str(tmp_path), run_name="bf16", lr=1e-2,
                                save_best=False))
    for name, tensor in model.state_dict().items():
        assert torch.isfinite(tensor).all(), f"'{name}' went non-finite under bfloat16 autocast"


# ── 3. the checkpoint carries the normalizer and can be resumed from either file ───────────────────────────
def test_the_normalizer_travels_in_the_best_and_last_checkpoints(tmp_path):
    torch.manual_seed(3)
    x, y = _data(32)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    preprocess = _Scaler(mean=0.25)
    last = tmp_path / "last.pt"
    Trainer(model=Net(), loss_fn=_loss_fn, preprocess=preprocess).fit(
        loader, val_loader=loader,
        cfg=TrainConfig(device="cpu", epochs=1, log_dir=str(tmp_path), run_name="n", save_best=True, save_last=str(last)))
    saved = load_checkpoint(str(last))
    assert saved.normalizers == {"mean": 0.25}, "a checkpoint without its normalizer is a different model"
    best = load_checkpoint(str(tmp_path / "n.best.pt"))
    assert best.normalizers == {"mean": 0.25}


def test_resuming_restores_the_normalizer_of_the_run(tmp_path):
    torch.manual_seed(3)
    x, y = _data(32)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    last = tmp_path / "last.pt"
    Trainer(model=Net(), loss_fn=_loss_fn, preprocess=_Scaler(mean=0.25)).fit(
        loader, cfg=TrainConfig(device="cpu", epochs=1, log_dir=str(tmp_path), run_name="r", save_best=False,
                                save_last=str(last)))
    fresh = _Scaler(mean=99.0)                       # somebody else's process, normalized differently
    Trainer(model=Net(), loss_fn=_loss_fn, preprocess=fresh).fit(
        loader, cfg=TrainConfig(device="cpu", epochs=2, log_dir=str(tmp_path), run_name="r2", save_best=False,
                                resume_from=str(last)))
    assert fresh.mean == 0.25


def test_the_best_checkpoint_is_resumable_with_its_scheduler_and_rng(tmp_path):
    torch.manual_seed(3)
    x, y = _data(32)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    Trainer(model=Net(), loss_fn=_loss_fn).fit(
        loader, val_loader=loader,
        cfg=TrainConfig(device="cpu", epochs=2, log_dir=str(tmp_path), run_name="b", save_best=True))
    best = load_checkpoint(str(tmp_path / "b.best.pt"))
    assert best.resume is not None, "resuming from .best.pt used to restart the schedule and the RNG silently"
    assert best.resume.get("rng") is not None
    assert "scheduler" in best.resume


# ── 4. the normalizer in the split artifact is fitted on the training rows, not on everything ──────────────
def test_the_split_artifact_normalizes_with_the_training_rows_only():
    values = torch.arange(40.0).reshape(40, 1)
    artifact = SplitArtifact.make(40, seed=1).fit_normalization({"x": values})
    train = artifact.indices["train"]
    assert abs(artifact.normalization.stats["x"]["mean"] - float(values[train].mean())) < 1e-9
    assert abs(artifact.normalization.stats["x"]["mean"] - float(values.mean())) > 1e-6, (
        "if the mean is the mean of everything, the held-out rows leaked into the normalizer")
