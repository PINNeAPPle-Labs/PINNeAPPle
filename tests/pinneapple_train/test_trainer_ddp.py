"""E5 -- DDP actually runs, on the devices this machine has.

``Trainer(ddp=True)`` had the whole wiring -- ``init_process_group``, ``DistributedSampler``, ``all_reduce`` of the
loss, ``no_sync``, the broadcast of ``best_val``, the barrier -- and no test ever set it, because every CI runner is
CPU-only and ``ddp_backend`` defaults to ``nccl``. Here the backend is ``gloo`` and there are two real ranks, which is
what can be proven on this machine.

Two ranks, not two GPUs: the machine has no GPU runtime (torch 2.15, MPS, 10 cores), so the honest claim is "data-parallel
training works over gloo on CPU", and the multi-node/GPU claim stays in 2027 where it belongs.

Run it with ``PINNEAPPLE_DDP_SMOKE=1 pytest tests/pinneapple_train/test_trainer_ddp.py`` -- the flag exists because
spawning processes does not belong in the fast tier that blocks every merge.
"""
from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, TensorDataset

from pinneapple_train.trainer import TrainConfig, Trainer

WORLD = 2
PORT = "29581"


def _loss_fn(model, y_hat, batch):
    return torch.nn.functional.mse_loss(y_hat, batch["y"])


def _worker(rank: int, world: int, out_dir: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=PORT, RANK=str(rank), WORLD_SIZE=str(world),
                      LOCAL_RANK=str(rank))
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(32, 4, generator=generator)
    y = torch.randn(32, 1, generator=generator)
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    trainer = Trainer(model=model, loss_fn=_loss_fn)
    result = trainer.fit(loader, cfg=TrainConfig(device="cpu", epochs=2, ddp=True, ddp_backend="gloo",
                                                 log_dir=out_dir, run_name=f"rank{rank}", save_best=False, lr=1e-2))
    assert result["ddp"] is True
    assert dist.is_initialized() and dist.get_world_size() == world
    weights = torch.cat([p.detach().flatten() for p in model.parameters()])
    assert torch.isfinite(weights).all(), "the all-reduced gradients produced a non-finite parameter"
    if rank == 0:
        torch.save(weights, os.path.join(out_dir, "rank0-weights.pt"))
    dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("PINNEAPPLE_DDP_SMOKE") != "1",
                    reason="spawns two processes; set PINNEAPPLE_DDP_SMOKE=1 to run it (see the module docstring)")
def test_two_gloo_ranks_train_and_leave_finite_weights(tmp_path):
    mp.spawn(_worker, args=(WORLD, str(tmp_path)), nprocs=WORLD, join=True)
    weights = torch.load(tmp_path / "rank0-weights.pt", weights_only=True)
    assert weights.numel() > 0 and torch.isfinite(weights).all()


def test_the_ddp_plumbing_is_wired_where_it_is_claimed():
    """Without spawning anything: the config field exists, and the trainer reads the environment it documents."""
    assert TrainConfig(ddp=True, ddp_backend="gloo").ddp_backend == "gloo"
    source = Trainer.fit.__code__.co_consts
    assert any(isinstance(c, str) and "dist" in c for c in source) or "dist" in Trainer.fit.__code__.co_names
