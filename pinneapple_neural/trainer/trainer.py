"""Unified Trainer with physics-aware losses, callbacks, and audit logging.

Key capabilities:
- loss_fn may return torch.Tensor OR dict with a mandatory 'total' key.
- optional DistributedDataParallel (DDP) support via TrainConfig.ddp=True.
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

try:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler
except Exception:  # pragma: no cover
    dist = None
    DDP = None
    DistributedSampler = None

from .audit import RunLogger, env_fingerprint, set_deterministic, set_seed
from .callbacks import EarlyStopping, ModelCheckpoint
from .checkpoint import Checkpoint, load_checkpoint, restore_rng, rng_state, save_checkpoint
from .metrics import Metric, MetricBundle, Metrics, default_metrics
from .preprocess import PreprocessPipeline

LossOut = torch.Tensor | dict[str, torch.Tensor]


def amp_settings(enabled: bool, device: torch.device) -> tuple[bool, torch.dtype | None]:
    """Whether mixed precision runs on this device, and in which dtype.

    ``float16`` is what CUDA wants and what needs a loss scaler; ``bfloat16`` is what CPU wants and does not (its
    exponent range is float32's); MPS is left out on purpose, because ``torch.autocast("mps")`` still refuses the
    operators a physics model is made of and a half-precision path that silently falls back per-operator is a
    measurement nobody can reproduce. Asking for ``amp`` on an unsupported device is therefore a no-op, not an error --
    the same run has to work everywhere the campaign runs it."""
    if not enabled:
        return False, None
    if device.type == "cuda":
        return True, torch.float16
    if device.type == "cpu":
        return True, torch.bfloat16
    return False, None


def autocast_context(enabled: bool, dtype: torch.dtype | None, device: torch.device):
    """The autocast context, or a no-op one -- one call site for every device."""
    if not enabled or dtype is None:
        from contextlib import nullcontext
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def _normalizers_of(preprocess: Any) -> dict[str, Any] | None:
    """The fitted preprocessing state, or ``None`` when there is none to carry.

    ``Checkpoint.normalizers`` has existed since #76 and nothing ever filled it, which is why a resumed or served model
    lost the normalization even when the pipeline had fitted one."""
    if preprocess is None or not hasattr(preprocess, "state_dict"):
        return None
    try:
        state = preprocess.state_dict()
    except Exception:                                          # a step that cannot describe itself is not a crash
        return None
    return state or None


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 0.0
    amp: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    #: Micro-batches per optimizer step. The gradient of ``k`` micro-batches of size ``b`` is the gradient of one batch
    #: of size ``k·b`` (to floating point), which is the only way to get a large effective batch on this machine: a 3-D
    #: field at batch 64 does not fit, the same data in eight steps of eight does. The per-batch loss is divided by
    #: ``k`` so the loss curve stays comparable with the un-accumulated run.
    accumulate_grad_batches: int = 1

    # auditability
    seed: int | None = None
    deterministic: bool = False
    log_dir: str = "runs"
    run_name: str = "run"
    save_best: bool = True

    # Resuming (#76): ``resume_from`` is a checkpoint written by ``save_last``; ``epochs`` is then the *total* the
    # run should reach, not the number of extra epochs, and the history comes back with the epochs already done.
    resume_from: str | None = None
    save_last: str | None = None

    # DistributedDataParallel
    ddp: bool = False
    ddp_backend: str = "nccl"  # "nccl" (GPU) or "gloo" (CPU)
    ddp_find_unused_parameters: bool = False

    # Physics-aware validation: run the validation pass with autograd
    # enabled instead of inside torch.no_grad(). A loss_fn that computes a
    # PDE residual via torch.autograd.grad(..., create_graph=True) (e.g.
    # anything from pinneapple_physics.pinn_solver.compiler.compile
    # .compile_problem, or a hand-rolled physics residual) raises inside a
    # no_grad block even when its input tensor has requires_grad=True --
    # the outer no-grad context blocks new graph construction regardless.
    # Default True since it is strictly more capable (a validation loss_fn
    # that needs no gradient at all still works fine under enable_grad());
    # set False only to reclaim the extra graph-construction memory when
    # you know your loss_fn never needs a validation-time gradient.
    physics_aware_validation: bool = True

    # Per-term accounting (``pp.loss``'s LossTracker). Off by default because it costs one extra backward per named
    # term at the first step of every epoch; on, the run reports each term's value, weight and gradient norm, so a
    # stalled run answers "which term" from its own record instead of from a rerun with instruments attached.
    track_terms: bool = False


class Trainer:
    """Trainer for PINNs and general supervised models."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[nn.Module, torch.Tensor, dict[str, Any]], LossOut],
        metrics: Metrics | list[Metric] | None = None,
        preprocess: PreprocessPipeline | None = None,
        early_stopping: EarlyStopping | None = None,
        checkpoint: ModelCheckpoint | None = None,
        scheduler: Any = None,
        loss_balancer: Any = None,
        readiness: Any = None,
        review: Any = None,
        constraints: Any = None,
    ):
        self.model = model
        # both are optional and both are saved/restored, because a resumed run that restarts the learning rate or the
        # loss weights is not the same run (#76)
        self.scheduler = scheduler
        self.loss_balancer = loss_balancer
        # the data-readiness gate (#1491): a report from pinneapple_data.readiness, and the review store that may
        # accept its warnings. Without a report nothing changes -- existing runs keep running.
        self.readiness = readiness
        self.review = review
        # the limits the model has to respect (#221): the same ``pp.Constraint`` objects the optimizer receives and
        # the deployment guard enforces. They enter as a differentiable penalty term, so the network learns them
        # instead of being told about them afterwards.
        self.constraints = list(constraints or ())
        self.loss_fn = loss_fn
        self.preprocess = preprocess
        self.early_stopping = early_stopping
        self.checkpoint = checkpoint

        if metrics is None:
            self.metrics_obj: Metrics | None = MetricBundle(default_metrics())
        elif isinstance(metrics, list):
            self.metrics_obj = MetricBundle(metrics)
        else:
            self.metrics_obj = metrics

    def _weights_in_force(self) -> dict[str, float] | None:
        """The balancer's weights at this point in the run, or ``None`` when there is no balancer.

        ``None`` and ``{}`` are not the same answer: the tracker records 1.0 for a term it was given no weight
        for, so an empty dict would claim every term weighs one, which is only true when nothing weighted them.
        """
        source = self.loss_balancer
        if source is None:
            return None
        weights = getattr(source, "weights", None)
        if weights is None:
            return None
        weights = weights() if callable(weights) else weights
        try:
            return {str(k): float(v) for k, v in dict(weights).items()}
        except (TypeError, ValueError):
            return None

    def _xy_batch(self, batch: Any) -> dict[str, Any]:
        if isinstance(batch, dict):
            return batch
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            return {"x": batch[0], "y": batch[1]}
        raise TypeError("Batch must be dict or (x,y) tuple")

    def _move(self, obj: Any, device: torch.device) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        return obj

    def _move_batch(self, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
        out = {}
        for k, v in batch.items():
            if isinstance(v, dict):
                out[k] = {kk: self._move(vv, device) for kk, vv in v.items()}
            else:
                out[k] = self._move(v, device)
        return out

    def _unwrap_pred(self, y_hat: Any, batch: dict[str, Any] | None = None) -> torch.Tensor:
        if isinstance(y_hat, torch.Tensor):
            return y_hat
        for attr in ("y", "pred", "logits", "x_hat", "recon", "out"):
            if hasattr(y_hat, attr):
                v = getattr(y_hat, attr)
                if isinstance(v, torch.Tensor):
                    return v
        raise TypeError("Model output is not a torch.Tensor and has no known tensor attribute.")

    def _parse_loss(self, loss_out: LossOut) -> dict[str, torch.Tensor]:
        if isinstance(loss_out, torch.Tensor):
            return {"total": loss_out}
        if isinstance(loss_out, dict):
            if "total" not in loss_out:
                raise ValueError("loss_fn returned dict but missing 'total'.")
            return loss_out
        raise TypeError("loss_fn must return torch.Tensor or dict[str, torch.Tensor].")

    def _add_constraint_penalty(self, losses: dict[str, torch.Tensor], y_hat: torch.Tensor,
                                batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Add the constraint term to ``total`` and record it under ``"constraint"`` (#221).

        The trainer is one of the three places the *same* ``pp.Constraint`` objects are applied -- the others are
        ``PhysicsOptimizer(constraints=...)`` and a ``ConstraintGuard`` at serving time. Here they are a penalty, so
        the network learns the limit; the report a run leaves behind keeps the term separate from the data loss, so
        "the model fits and violates" is visible in the history instead of averaged away.
        """
        if not self.constraints:
            return losses
        from pinneapple_physics.constraint_engine import penalty

        term = penalty(self.constraints, y_hat, values=batch)
        out = dict(losses)
        out["constraint"] = term
        out["total"] = out["total"] + term
        return out

    def _ddp_info(self) -> dict[str, int]:
        return {
            "rank": int(os.environ.get("RANK", "0")),
            "world": int(os.environ.get("WORLD_SIZE", "1")),
            "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
        }

    def _ddp_init(self, cfg: TrainConfig) -> dict[str, int]:
        if dist is None:
            raise ImportError("torch.distributed is not available.")
        info = self._ddp_info()
        if not dist.is_initialized():
            dist.init_process_group(backend=cfg.ddp_backend)
        return info

    def _ddp_wrap(self, cfg: TrainConfig, info: dict[str, int]) -> nn.Module:
        if DDP is None:
            raise ImportError("DistributedDataParallel is not available.")
        if cfg.device.startswith("cuda"):
            torch.cuda.set_device(info["local_rank"])
            return DDP(
                self.model,
                device_ids=[info["local_rank"]],
                find_unused_parameters=cfg.ddp_find_unused_parameters,
            )
        return DDP(self.model, find_unused_parameters=cfg.ddp_find_unused_parameters)

    def _maybe_rewrap_loader_ddp(self, loader, *, shuffle: bool):
        if DistributedSampler is None:
            return loader
        ds = loader.dataset
        return torch.utils.data.DataLoader(
            ds,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=getattr(loader, "num_workers", 0),
            pin_memory=getattr(loader, "pin_memory", False),
            collate_fn=getattr(loader, "collate_fn", None),
            sampler=DistributedSampler(ds, shuffle=shuffle),
            drop_last=getattr(loader, "drop_last", False),
        )

    def fit(self, train_loader, val_loader=None, cfg: TrainConfig | None = None) -> dict[str, Any]:
        """Train ``self.model`` for ``cfg.epochs`` epochs.

        Args:
            train_loader: iterable of batches. A batch is a dict (with ``"x"`` or ``"x_col"`` as model input, and
                optionally ``"y"``) or an ``(x, y)`` tuple, which becomes ``{"x": x, "y": y}``.
            val_loader: same form as ``train_loader``, or ``None`` (default) to train without validation.
            cfg: a ``TrainConfig``; ``None`` uses the defaults. ``fit(train_loader, cfg)`` is also accepted.

        The loss callable given to ``Trainer`` is called as ``loss_fn(model, y_hat, batch)``, where ``y_hat`` is
        the model output for ``batch["x"]`` (or ``batch["x_col"]``) and ``batch`` is the dict above, moved to the
        device. It returns a scalar tensor, or a dict of tensors with a ``"total"`` entry (the one minimised).

        Returns:
            dict with ``best_val`` (lowest selection loss seen), ``best_path`` (checkpoint of that epoch when
            ``cfg.save_best``, else ``None``), ``ddp``, ``rank0``, ``validated`` (whether a validation loader was
            given) and ``history``: one entry per epoch, ``{"epoch", "train_total", "val_total", **metrics}``.

        Without a validation loader, ``val_total`` is ``None`` in the history, and the training loss takes its
        place for checkpoint selection (``best_val``) and for ``EarlyStopping``/``ModelCheckpoint`` callbacks that
        monitor ``"val_total"``: selection then rewards fitting the training data, not generalisation.
        """
        if isinstance(val_loader, TrainConfig) and cfg is None:
            val_loader, cfg = None, val_loader
        if cfg is None:
            cfg = TrainConfig()
        validated = val_loader is not None
        if cfg.seed is not None:
            set_seed(cfg.seed)
        if cfg.deterministic:
            set_deterministic(True)

        ddp_info = {"rank": 0, "world": 1, "local_rank": 0}
        if cfg.ddp:
            ddp_info = self._ddp_init(cfg)

        # device selection
        device = torch.device(cfg.device)
        if cfg.ddp and cfg.device.startswith("cuda"):
            device = torch.device(f"cuda:{ddp_info['local_rank']}")

        self.model.to(device)

        # DDP samplers
        if cfg.ddp:
            train_loader = self._maybe_rewrap_loader_ddp(train_loader, shuffle=True)
            if validated:
                val_loader = self._maybe_rewrap_loader_ddp(val_loader, shuffle=False)

        # DDP wrap
        if cfg.ddp:
            self.model = self._ddp_wrap(cfg, ddp_info)

        is_rank0 = ddp_info["rank"] == 0


        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        if callable(self.scheduler):
            # a factory is the only way to schedule the optimizer this class builds itself; an instance is stepped as
            # given (and may schedule an optimizer of its own)
            self.scheduler = self.scheduler(opt)
        amp_on, amp_dtype = amp_settings(bool(cfg.amp), device)
        # the scaler exists for float16 only: bfloat16 has float32's exponent range and scaling it would divide a
        # loss that did not need the help
        scaler = torch.amp.GradScaler(device.type, enabled=amp_on and amp_dtype is torch.float16)

        logger = RunLogger(cfg.log_dir, cfg.run_name) if is_rank0 else None
        if logger is not None:
            logger.save_config(asdict(cfg))
            logger.save_artifact(f"{cfg.run_name}.env.json", env_fingerprint())

        # ----- the gate (#1491): no training on a dataset with no verdict, a failed verdict, or unreviewed warnings
        readiness_result: dict[str, Any] | None = None
        if self.readiness is not None:
            from pinneapple_data.readiness import require as require_readiness

            verdict = require_readiness(self.readiness, review=self.review)
            readiness_result = {"verdict": verdict.status, "digest": verdict.digest,
                                "score": verdict.score.get("overall"),
                                "findings": verdict.ids(), "review": verdict.score.get("review")}
            if is_rank0 and logger is not None:
                logger.save_artifact("readiness.json", verdict.to_dict())

        best_val = float("inf")
        best_path: str | None = None
        # Per-epoch history: previously not returned at all (only the
        # final best_val/best_path), even though RunLogger already
        # persists this same data to disk per epoch -- found via
        # tests/pinneapple_train/test_trainer_minimal.py expecting a
        # "history" key that never existed. Kept lightweight (train/val
        # totals only, not the full metrics dict) to avoid duplicating
        # RunLogger's own more detailed on-disk log.
        history: list[dict[str, float]] = []

        # ----- per-term accounting (phase 16): what each named term is worth and what it actually pushes on
        tracker = None
        if cfg.track_terms:
            from pinneapple_core.loss_tracking import LossTracker

            tracker = LossTracker(parameters=list(self.model.parameters()))
        self.loss_tracker = tracker

        # ----- resume (#76): weights, optimizer, RNG, scheduler, balancer, history and the epoch to continue from
        start_epoch = 0
        if cfg.resume_from:
            saved = load_checkpoint(cfg.resume_from)
            self.model.load_state_dict(saved.model_state)
            if saved.optim_state is not None:
                opt.load_state_dict(saved.optim_state)
            extra = dict(saved.resume or {})
            start_epoch = int(extra.get("epoch", saved.meta.get("epoch", -1))) + 1
            history = [dict(h) for h in extra.get("history", [])]
            best_val = float(extra.get("best_val", float("inf")))
            best_path = extra.get("best_path")
            if extra.get("scaler") is not None:
                scaler.load_state_dict(extra["scaler"])
            if extra.get("scheduler") is not None and self.scheduler is not None:
                self.scheduler.load_state_dict(extra["scheduler"])
            if extra.get("loss_balancer") is not None and self.loss_balancer is not None:
                self.loss_balancer.load_state_dict(extra["loss_balancer"])
            if saved.normalizers and self.preprocess is not None:
                # the normalizer used to live only in the process that fitted it: a model reloaded by somebody else
                # normalized its inputs differently and nobody could tell from the weights
                self.preprocess.load_state_dict(saved.normalizers)
            restore_rng(extra.get("rng"))
            if is_rank0 and logger is not None:
                logger.log({"resumed_from": cfg.resume_from, "start_epoch": start_epoch,
                            "resume_state": "rng+scheduler+balancer" if extra.get("rng") else "weights+optimizer"})

        for epoch in range(start_epoch, cfg.epochs):
            t_epoch = time.time()

            if cfg.ddp and hasattr(train_loader, "sampler") and isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)

            # ----- train
            self.model.train()
            tr_total, n_tr = 0.0, 0
            tr_parts: dict[str, float] = {}

            accumulate = max(1, int(cfg.accumulate_grad_batches))
            step_index = -1

            def optimizer_step() -> None:
                if cfg.grad_clip and cfg.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()

            for step_index, raw in enumerate(train_loader):
                batch = self._xy_batch(raw)
                if self.preprocess is not None:
                    batch = self.preprocess.apply(batch)
                batch = self._move_batch(batch, device)

                x = batch.get("x", None)
                if x is None:
                    x = batch.get("x_col", None)
                if x is None:
                    raise ValueError("Batch must include 'x' or 'x_col'.")

                if step_index % accumulate == 0:
                    opt.zero_grad(set_to_none=True)

                with autocast_context(amp_on, amp_dtype, device):
                    y_hat_raw = self.model(x)
                    y_hat = self._unwrap_pred(y_hat_raw, batch=batch)
                    loss_out = self.loss_fn(self.model, y_hat, batch)
                    losses = self._parse_loss(loss_out)
                    losses = self._add_constraint_penalty(losses, y_hat, batch)
                    loss = losses["total"]

                # One snapshot per epoch, before the backward that would free the graph: the terms and the norm of
                # the gradient each one contributes. Recording every step would multiply the backward passes by the
                # number of terms for a series nobody reads at that resolution.
                if tracker is not None and step_index == 0:
                    # the weight in force is the balancer's, when there is one: the trainer does not apply weights
                    # itself, so reading them from the balancer is the only place they are knowable here
                    tracker.record({k: v for k, v in losses.items() if k != "total"},
                                   weights=self._weights_in_force())

                # divided by the number of micro-batches, so accumulating k of them gives the gradient of one batch of
                # k·b and the loss curve is the one the un-accumulated run would have drawn
                (scaler.scale(loss) / accumulate).backward()

                if (step_index + 1) % accumulate == 0:
                    optimizer_step()

                bs = int(x.shape[0]) if isinstance(x, torch.Tensor) and x.ndim > 0 else 1
                tr_total += float(loss.item()) * bs
                n_tr += bs

                for k, v in losses.items():
                    if not isinstance(v, torch.Tensor):
                        continue
                    tr_parts[k] = tr_parts.get(k, 0.0) + float(v.detach().item()) * bs

            if step_index >= 0 and (step_index + 1) % accumulate != 0:
                optimizer_step()          # the tail of an epoch whose length is not a multiple of the accumulation

            train_total = tr_total / max(1, n_tr)
            train_parts = {k: v / max(1, n_tr) for k, v in tr_parts.items()}

            if cfg.ddp and dist is not None and dist.is_initialized():
                t = torch.tensor([train_total], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                train_total = float((t / ddp_info["world"]).item())

            # ----- val
            self.model.eval()
            va_total, n_va = 0.0, 0
            va_parts: dict[str, float] = {}
            yhat_acc, y_acc = [], []

            for raw in (val_loader if validated else ()):
                batch = self._xy_batch(raw)
                if self.preprocess is not None:
                    batch = self.preprocess.apply(batch)
                batch = self._move_batch(batch, device)

                x = batch.get("x", None)
                if x is None:
                    x = batch.get("x_col", None)
                if x is None:
                    raise ValueError("Batch must include 'x' or 'x_col'.")

                y = batch.get("y")

                # See TrainConfig.physics_aware_validation's docstring: a
                # physics-residual loss_fn needs create_graph=True autograd
                # even at validation time, which torch.no_grad() forbids
                # outright regardless of the input tensor's requires_grad.
                grad_ctx = torch.enable_grad() if cfg.physics_aware_validation else torch.no_grad()
                with grad_ctx:
                    if cfg.physics_aware_validation and isinstance(x, torch.Tensor) and not x.requires_grad:
                        x = x.clone().requires_grad_(True)
                    y_hat_raw = self.model(x)
                    y_hat = self._unwrap_pred(y_hat_raw, batch=batch)

                    loss_out = self.loss_fn(self.model, y_hat, batch)
                    losses = self._parse_loss(loss_out)
                    losses = self._add_constraint_penalty(losses, y_hat, batch)
                    loss = losses["total"]

                bs = int(x.shape[0]) if isinstance(x, torch.Tensor) and x.ndim > 0 else 1
                va_total += float(loss.detach().item()) * bs
                n_va += bs

                for k, v in losses.items():
                    if not isinstance(v, torch.Tensor):
                        continue
                    va_parts[k] = va_parts.get(k, 0.0) + float(v.detach().item()) * bs

                if y is not None and isinstance(y_hat, torch.Tensor) and isinstance(y, torch.Tensor):
                    yhat_acc.append(y_hat.detach().cpu())
                    y_acc.append(y.detach().cpu())

            val_total = va_total / max(1, n_va) if validated else None
            val_parts = {k: v / max(1, n_va) for k, v in va_parts.items()}

            if validated and cfg.ddp and dist is not None and dist.is_initialized():
                t = torch.tensor([val_total], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                val_total = float((t / ddp_info["world"]).item())

            metrics_dict: dict[str, float] = {}
            if self.metrics_obj is not None and yhat_acc and y_acc:
                yhat_all = torch.cat(yhat_acc, dim=0)
                y_all = torch.cat(y_acc, dim=0)
                metrics_dict = self.metrics_obj.compute(yhat_all, y_all)

            if is_rank0 and logger is not None:
                logger.log(
                    {
                        "epoch": epoch,
                        "train_total": train_total,
                        "val_total": val_total,
                        "train_parts": train_parts,
                        "val_parts": val_parts,
                        "metrics": metrics_dict,
                        "epoch_sec": time.time() - t_epoch,
                    }
                )

            logs = {"val_total": None if val_total is None else float(val_total), "train_total": float(train_total),
                    **metrics_dict}
            history.append({"epoch": epoch, **logs})
            # Without validation the training loss is what selection and the callbacks see (see the docstring).
            select = float(val_total) if validated else float(train_total)
            if not validated:
                logs = {**logs, "val_total": select}

            if is_rank0 and self.checkpoint is not None:
                self.checkpoint.maybe_save(self.model, extra={"epoch": epoch, "cfg": asdict(cfg)}, logs=logs)

            if is_rank0 and self.early_stopping is not None:
                self.early_stopping.update(logs)
                if self.early_stopping.stop:
                    break

            if is_rank0 and cfg.save_best and select < best_val:
                best_val = select
                best_path = os.path.join(cfg.log_dir, f"{cfg.run_name}.best.pt")
                # the same resume payload ``save_last`` carries: a ``.best.pt`` used to hold the weights, the optimizer
                # and a meta block, so resuming from it silently restarted the LR schedule and the RNG. Two files with
                # the same extension and different amounts of state is how a run continues from the wrong place.
                ckpt = Checkpoint(
                    model_state=self.model.state_dict(),
                    optim_state=opt.state_dict(),
                    cfg=asdict(cfg),
                    normalizers=_normalizers_of(self.preprocess),
                    meta={
                        "epoch": epoch,
                        "best_val": best_val,
                        "metrics": metrics_dict,
                        "train_parts": train_parts,
                        "val_parts": val_parts,
                        "history": list(history),
                    },
                    resume={"epoch": epoch, "history": list(history), "best_val": best_val, "best_path": best_path,
                            "rng": rng_state(), "scaler": scaler.state_dict(),
                            "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
                            "loss_balancer": (self.loss_balancer.state_dict()
                                              if hasattr(self.loss_balancer, "state_dict") else None)},
                )
                save_checkpoint(best_path, ckpt)

            if is_rank0 and self.scheduler is not None:
                self.scheduler.step()

            if is_rank0 and cfg.save_last:
                # written every epoch, so an interrupted run loses at most the epoch it was in; the RNG is captured
                # after the epoch, which is exactly the state the next epoch has to start from
                save_checkpoint(cfg.save_last, Checkpoint(
                    model_state={k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                    optim_state=opt.state_dict(), cfg=asdict(cfg),
                    normalizers=_normalizers_of(self.preprocess),
                    meta={"epoch": epoch, "best_val": best_val, "history": list(history)},
                    resume={"epoch": epoch, "history": list(history), "best_val": best_val, "best_path": best_path,
                            "rng": rng_state(), "scaler": scaler.state_dict(),
                            "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
                            "loss_balancer": (self.loss_balancer.state_dict()
                                              if hasattr(self.loss_balancer, "state_dict") else None)}))

            if cfg.ddp and dist is not None and dist.is_initialized():
                t = torch.tensor([best_val], device=device)
                dist.broadcast(t, src=0)
                best_val = float(t.item())

        if cfg.ddp and dist is not None and dist.is_initialized():
            dist.barrier()

        return {"best_val": best_val, "best_path": best_path, "ddp": cfg.ddp, "rank0": is_rank0,
                "validated": validated, "history": history, "readiness": readiness_result,
                # None, not an empty summary, when tracking was off: "no record" and "two terms that never moved"
                # are different answers and an empty dict would read as the second
                "loss_terms": None if tracker is None else tracker.summary()}