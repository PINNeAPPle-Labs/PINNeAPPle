"""Synthetic CPU recipe and test-only synchronization for the two-agent test."""

import os
import random
import time
from pathlib import Path

import torch

from pinneapple_neural.gpu_utilizer_adapter import SurrogateFit, surrogate_task
from pinneapple_neural.surrogate_interface import Representation

NAME = "pinneapple.test.fno"
GRID = Representation("2d", "structured_grid", ("u", "v"))
MODEL = dict(in_channels=2, out_channels=1, width=8, modes1=4, modes2=4, layers=2)


def prepare(seed):
    generator = torch.Generator().manual_seed(2026)

    def batch():
        x = torch.randn(2, 2, 8, 8, generator=generator)
        return {"x": x, "y": 0.6 * x[:, :1] - 0.25 * x[:, 1:]}

    def loss(out, row):
        if torch.is_grad_enabled():
            out = torch.nn.functional.dropout(out, p=random.uniform(0.05, 0.15))
        return torch.nn.functional.mse_loss(out, row["y"])

    return dict(
        representation=GRID,
        train=[batch(), batch()],
        validate=[batch()],
        architectures=["fno2d"],
        model_kwargs={"fno2d": MODEL},
        space={"fno2d": [{}]},
        loss_fn=loss,
    )


def schedule(optimizer):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.8)


class _PauseAtFive(SurrogateFit):
    """Hold the real progress callback until the API cancellation reaches this process."""

    def __call__(self, ctx, spec):
        publish = ctx.progress

        def progress(fraction):
            publish(fraction)
            if fraction == 5 / spec["epochs"]:
                deadline = time.monotonic() + 45
                while not ctx.is_cancelled():
                    if time.monotonic() > deadline:
                        raise TimeoutError("expected cancellation on the first worker")
                    time.sleep(0.05)
                    publish(fraction)

        ctx.progress = progress
        return super().__call__(ctx, spec)


def register(root, pause=False):
    if pause:
        return _PauseAtFive(root, "grid-v1", prepare, schedule).register(NAME, timeout=180)

    @surrogate_task(NAME, checkpoint_dir=root, recipe="grid-v1", scheduler=schedule, timeout=180)
    def fit(seed):
        return prepare(seed)

    return fit


if "PINNEAPPLE_TEST_CHECKPOINTS" in os.environ:
    register(Path(os.environ["PINNEAPPLE_TEST_CHECKPOINTS"]), os.getenv("PAUSE_FIT") == "1")
