"""Opt-in GPU Utilizer binding for a single CPU registry fit on one Linux host."""

from __future__ import annotations

import math
import os
import random
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from inspect import iscoroutinefunction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from pinneapple_neural.auto_surrogate import Budget, TrainingCancelled, search

if TYPE_CHECKING:
    from gpu_utilizer.handlers import RegisteredHandler, TaskContext

_Prepare = Callable[[int], dict[str, Any]]
_MAX_EPOCHS = 100
_TIMEOUT = 3600


def surrogate_task(
    name: str,
    *,
    checkpoint_dir: str | Path,
    recipe: str,
    scheduler: Callable | None = None,
    max_epochs: int = _MAX_EPOCHS,
    timeout: int = _TIMEOUT,
) -> Callable[[_Prepare], RegisteredHandler]:
    """Register a synchronous function that builds search arguments from a seed.

    The worker calls the function only when a fit needs to run. Submit a trial
    with the decorated handler's .delay({"id": "trial-42", "seed": 42, "epochs": 12}).
    """

    def decorate(prepare: _Prepare) -> RegisteredHandler:
        adapter = SurrogateFit(
            checkpoint_dir=Path(checkpoint_dir),
            recipe=recipe,
            prepare=prepare,
            scheduler=scheduler,
            max_epochs=max_epochs,
        )
        return adapter.register(name, timeout=timeout)

    return decorate


def _publish(path: Path, state: dict) -> None:
    # Leave the last complete epoch readable if serialization or replacement fails.
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class _Checkpoint:
    def __init__(self, path, ctx, identity, scheduler):
        self.path = path
        self.ctx = ctx
        self.identity = identity
        self.make_scheduler = scheduler
        self.epochs = identity["spec"]["epochs"]
        self.restored = 0
        self.saved = None

    def load(self):
        if not self.path.exists():
            return None
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["identity"] != self.identity:
            raise ValueError("trial ID already bound to another recipe, owner or specification")
        self.restored = len(state["history"])
        if (
            not 1 <= self.restored <= self.epochs
            or state["epoch"] != self.restored
            or not all(math.isfinite(x) for x in state["history"])
        ):
            raise ValueError("inconsistent checkpoint history")
        if "score" in state:
            if self.restored != self.epochs or not math.isfinite(state["score"]):
                raise ValueError("invalid completed checkpoint")
            return state["score"]
        self.saved = state
        return None

    def restore(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = self.make_scheduler(optimizer) if self.make_scheduler else None
        if self.ctx.is_cancelled():
            raise TrainingCancelled
        state, self.saved = self.saved, None
        if state is None:
            return []
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["adam"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        return state["history"]

    def after_epoch(self, history):
        if not math.isfinite(history[-1]):
            raise ValueError("non-finite training loss")
        if self.scheduler is not None:
            self.scheduler.step()
        self.save(history)
        self.ctx.progress(len(history) / self.epochs)
        if self.ctx.is_cancelled():
            raise TrainingCancelled

    def save(self, history, **extra):
        _publish(
            self.path,
            {
                "identity": self.identity,
                "job_id": self.ctx.job_id,
                "worker_id": self.ctx.worker_id,
                "epoch": len(history),
                "history": history,
                "model": self.model.state_dict(),
                "adam": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                **extra,
            },
        )


@dataclass(frozen=True)
class SurrogateFit:
    """Bind a worker-owned training recipe to a GPU Utilizer handler.

    prepare(seed) builds local keyword arguments for registry search. Give the
    recipe a new version whenever the data, model, loss or schedule changes.
    Use a private local directory shared by the workers and a scheduler that
    takes one argument (Adam) and supports step() once per completed epoch.
    An ID binds to an owner and recipe only after the first checkpoint is
    published. Exact replay requires identical deterministic batches and no
    mutable stochastic state beyond the captured Python and CPU Torch global
    RNGs, model, Adam, and optional scheduler state.
    """

    checkpoint_dir: Path
    recipe: str
    prepare: _Prepare
    scheduler: Callable | None = None
    max_epochs: int = _MAX_EPOCHS

    def register(self, name: str, *, timeout: int = _TIMEOUT) -> RegisteredHandler:
        """Register once in a handler module. The returned task supports .delay()."""
        if iscoroutinefunction(self.prepare):
            raise TypeError("prepare(seed) must be synchronous")
        try:
            from gpu_utilizer import gpu_task
        except ModuleNotFoundError as exc:
            if exc.name != "gpu_utilizer":
                raise
            raise ImportError("Install pinneapple[gpu-utilizer] on Python 3.11+") from exc

        @gpu_task(name, task_type="training", allow_batching=False, timeout=timeout, retries=0)
        @wraps(self.prepare, updated=())
        def fit(ctx, spec):
            return self(ctx, spec)

        return fit

    def __call__(self, ctx: TaskContext, spec: dict) -> dict | None:
        """Run or resume one logical trial. Only its ID, seed and epoch target cross the queue."""
        try:
            import fcntl
        except ImportError as exc:
            raise RuntimeError("SurrogateFit requires local workers with flock support") from exc

        if (
            not isinstance(spec, dict)
            or set(spec) != {"id", "seed", "epochs"}
            or not isinstance(spec["id"], str)
            or not re.fullmatch(r"[a-z0-9_-]{1,48}", spec["id"])
            or type(spec["seed"]) is not int
            or not 0 <= spec["seed"] < 2**31
            or type(spec["epochs"]) is not int
            or not 1 <= spec["epochs"] <= self.max_epochs
        ):
            raise ValueError("invalid trial specification")
        if not self.recipe.strip():
            raise ValueError("a versioned recipe is required")
        if ctx.is_cancelled():
            return None

        task = ctx.task
        identity = {
            "version": 1,
            "spec": spec,
            "recipe": self.recipe,
            "scheduled": self.scheduler is not None,
            "owner": (task.tenant_id, task.team_id, task.project_id, task.user_id),
        }
        root = Path(self.checkpoint_dir)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = root / (spec["id"] + ".pt")
        # A cancelled job can still be writing during its grace period.
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError("another worker still owns this trial") from exc
            control = _Checkpoint(path, ctx, identity, self.scheduler)
            score = control.load()
            if score is not None:
                # Loading a checkpoint can take time. Do not report a cached
                # result if cancellation arrived during that operation.
                if ctx.is_cancelled():
                    return None
                return {"score": score, "epochs_run": 0, "cached": True}
            previous = random.getstate()
            try:
                with torch.random.fork_rng(devices=[]):
                    return self._run(control, spec)
            except TrainingCancelled:
                if not ctx.is_cancelled():
                    raise
                return None
            finally:
                random.setstate(previous)

    def _run(self, control, spec):
        seed, epochs = spec["seed"], spec["epochs"]
        random.seed(seed)
        torch.manual_seed(seed)
        args = self.prepare(seed)
        if {"seed", "seeds", "budget", "epoch_control"} & args.keys():
            raise ValueError("the adapter owns the seed, budget and epoch control")
        result = search(
            **args,
            seed=seed,
            budget=Budget(max_trials=1, epochs_per_trial=epochs),
            epoch_control=control,
        )
        best = result.best
        if control.ctx.is_cancelled():
            return None
        if best is None or len(best.history) != epochs:
            reason = result.trials[0].error if result.trials else "no compatible candidate"
            raise RuntimeError(f"surrogate fit incomplete: {reason}")
        control.save(best.history, score=best.score)
        return {"score": best.score, "epochs_run": epochs - control.restored, "cached": False}
