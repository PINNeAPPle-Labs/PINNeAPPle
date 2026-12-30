"""Choosing a surrogate automatically: filter by what fits, search on validation, and claim only what was measured.

Three things make an automatic search honest, and this module does all three or it does not run.

**The filter comes first.** An architecture whose declared geometry is not the data's is removed *before* the
search starts, with the reason recorded. Searching first and discarding the failures afterwards spends the budget
on models that could never have won, and reports a winner chosen from a smaller field than the caller believes.

**The test set is not an argument.** :func:`search` takes ``train`` and ``validate`` and has no parameter for a
test set, so a search cannot tune against it — not by discipline, by signature. The score a trial is ranked on is
the validation score, and :attr:`Result.claim` says so.

**The winner is the best observed, not the best.** A search over a finite budget returns the best point it
visited; calling that "optimal" is a claim about the space it never explored. :attr:`Result.claim` prints the
trials run, the time spent and the reason the search stopped, and the word "optimal" does not appear in it.

    >>> import torch
    >>> from pinneapple_neural.auto_surrogate import Budget, search
    >>> from pinneapple_neural.surrogate_interface import Representation
    >>> rep = Representation("2d", "structured_grid", ("u", "v"))
    >>> batches = [{"x": torch.randn(1, 2, 8, 8), "y": torch.randn(1, 1, 8, 8)}]
    >>> result = search(rep, batches, batches, budget=Budget(max_trials=2, epochs_per_trial=1))
    >>> result.claim.startswith("best observed")
    True

Candidates are explicit, architecture-conditional grids. Optional successive halving retrains
promoted configurations at larger epoch budgets. Only validation results rank candidates.
"""
from __future__ import annotations

import itertools
import json
import math
import random
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pinneapple_neural.surrogate_interface import EpochControl, EpochControlError, TrainingCancelled

#: The small grid each architecture is searched over, by input kind. A size, not a hyperparameter sweep.
SPACE: dict[str, tuple[dict[str, Any], ...]] = {
    "grid_2d": ({"hidden_channels": 8}, {"hidden_channels": 16}, {"hidden_channels": 8, "n_modes": (8, 8)}),
    "grid_1d": ({"hidden_channels": 8}, {"hidden_channels": 16}),
    "grid_3d": ({"hidden_channels": 8},),
    "grid_2d_temporal": ({"hidden_channels": 8}, {"hidden_channels": 16}),
    "grid": ({"hidden_channels": 8}, {"hidden_channels": 16}),
    "pointwise_coords": ({"hidden_dim": 16, "n_layers": 2}, {"hidden_dim": 32, "n_layers": 3}),
    "point_cloud": ({"hidden_dim": 16, "n_layers": 2},),
    "point_cloud_3d": ({"width": 32, "depth": 2}, {"width": 64, "depth": 2}),
    "point_cloud_geometry": ({"hidden_dim": 16, "n_layers": 2},),
    "point_operator": ({"hidden_dim": 16},),
    "operator_branch_trunk": ({"hidden": 16, "basis_dim": 8},),
    "sequence": ({"hidden_dim": 16, "n_layers": 1},),
    "dynamics": ({"hidden_dim": 16, "n_layers": 1},),
    "autoencoder": ({"latent_dim": 4, "base_channels": 4},),
    "graph": ({"hidden_dim": 16, "n_layers": 1, "n_message_passing": 1},),
    "graph_trajectory": ({"hidden_dim": 16, "n_layers": 1, "n_message_passing": 1},),
}


# Native FNO constructors use width/modes1/modes2, not the probe's
# hidden_channels/n_modes aliases. Sweep actual knobs, not ignored kwargs.
ARCHITECTURE_SPACE = {
    "fno2d": ({"width": 8, "modes1": 4, "modes2": 4, "layers": 2},
              {"width": 16, "modes1": 4, "modes2": 4, "layers": 3},
              {"width": 32, "modes1": 4, "modes2": 4, "layers": 4}),
    "vanilla_pinn": ({"hidden": [32, 32]}, {"hidden": [64] * 4}, {"hidden": [128] * 6}),
    "modified_mlp": ({"hidden_dim": 32, "n_layers": 2}, {"hidden_dim": 64, "n_layers": 4},
                     {"hidden_dim": 128, "n_layers": 6}),
    "siren": ({"hidden_dim": 32, "n_layers": 2}, {"hidden_dim": 64, "n_layers": 4},
              {"hidden_dim": 128, "n_layers": 6}),
}


@dataclass(frozen=True)
class Budget:
    """What the search is allowed to spend. Both limits are checked, and whichever binds is reported."""

    max_trials: int = 8
    max_seconds: float | None = None
    epochs_per_trial: int = 2
    lr: float = 1e-2
    rungs: tuple[int, ...] = ()
    reduction_factor: int = 3
    sampler: str = "grid"

    def __post_init__(self) -> None:
        if type(self.max_trials) is not int or self.max_trials < 1:
            raise ValueError(f"max_trials must be at least 1; got {self.max_trials}")
        if self.max_seconds is not None and (not math.isfinite(self.max_seconds) or self.max_seconds <= 0):
            raise ValueError(f"max_seconds must be positive or None; got {self.max_seconds}")
        if type(self.epochs_per_trial) is not int or self.epochs_per_trial < 1:
            raise ValueError(f"epochs_per_trial must be at least 1; got {self.epochs_per_trial}")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if type(self.reduction_factor) is not int or self.reduction_factor < 2:
            raise ValueError("reduction_factor must be at least 2")
        if self.sampler not in ("grid", "random", "tpe"):
            raise ValueError("sampler must be grid, random or tpe")
        if self.rungs and (any(type(x) is not int or x < 1 for x in self.rungs)
                           or tuple(sorted(set(self.rungs))) != tuple(self.rungs)):
            raise ValueError("rungs must be strictly increasing positive epoch budgets")

    @property
    def stages(self) -> tuple[int, ...]:
        return tuple(self.rungs) or (self.epochs_per_trial,)


@dataclass(frozen=True)
class Trial:
    """One architecture at one point of the grid, and what it scored on the validation set."""

    architecture: str
    settings: dict[str, Any]
    score: float
    seconds: float
    history: tuple[float, ...] = ()
    training: dict[str, Any] = field(default_factory=dict)
    config_id: int = 0
    epochs: int = 0
    seeds: tuple[int, ...] = ()
    seed_scores: tuple[float, ...] = ()
    status: str = "completed"
    error: str = ""
    details: tuple[dict[str, Any], ...] = ()

    def describe(self) -> str:
        settings = ", ".join(f"{k}={v}" for k, v in sorted(self.settings.items())) or "defaults"
        if self.status != "completed":
            return f"{self.architecture}({settings}) {self.status}: {self.error}"
        return f"{self.architecture}({settings}) validation {self.score:.6g} in {self.seconds:.2f}s"


@dataclass(frozen=True)
class Result:
    """What the search found, what it rejected before looking, and why it stopped."""

    best: Trial | None = None
    trials: tuple[Trial, ...] = ()
    screened_out: dict[str, str] = field(default_factory=dict)
    budget: Budget = field(default_factory=Budget)
    stopped_by: str = "exhausted"
    seconds: float = 0.0
    best_model: Any = field(default=None, repr=False, compare=False)
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, data, *, report_path=None, **kwargs):
        """Explicit evaluation of the frozen winner; optionally attach to its trial report."""
        if self.best_model is None:
            raise ValueError("no completed model to evaluate")
        if self.metadata.get("backend") == "fieldbench":
            from pinneapple_arena.fieldbench.tuning import evaluate_fields

            evaluation = evaluate_fields(self, data, **kwargs)
        elif self.metadata.get("backend") == "arena":
            from pinneapple_arena.nas import evaluate_campaign_winner

            evaluation = evaluate_campaign_winner(self, data, **kwargs)
        else:
            evaluation = self.best_model.evaluate(data, **kwargs)
        if report_path is not None:
            self.save_report(report_path, evaluation=evaluation)
        return evaluation

    def save_report(self, path, *, evaluation=None):
        """Persist trial settings, seeds, scores, failures and optional explicit evaluation."""
        target = Path(path)
        payload = {
            "best": asdict(self.best) if self.best else None,
            "trials": [asdict(t) for t in self.trials],
            "screened_out": self.screened_out, "budget": asdict(self.budget),
            "stopped_by": self.stopped_by, "seconds": self.seconds,
            "metadata": self.metadata, "claim": self.claim,
        }

        if evaluation is not None:
            payload["frozen_winner_evaluation"] = evaluation

        def safe(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {k: safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [safe(v) for v in value]
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            return repr(value)

        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(safe(payload), indent=2, allow_nan=False) + "\n"
        temporary = None
        try:
            # Close the unique same-directory file before replacing (also required on Windows).
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target.parent,
                prefix=".report-", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                if stream.write(text) != len(text):
                    raise OSError("incomplete report write")
            temporary.replace(target)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return target

    @property
    def claim(self) -> str:
        """The sentence a report may print. It never says "optimal", because nothing here measured that."""
        if self.best is None:
            return (
                f"no architecture was reachable within the budget ({len(self.screened_out)} screened out); "
                "there is no winner to report"
            )
        return (
            f"best observed within the budget: {self.best.architecture} at validation {self.best.score:.6g}, "
            f"at {self.best.epochs} epoch budget ({len(self.best.seeds)} seed(s)), "
            f"from {len(self.trials)} trial(s) in {self.seconds:.1f}s, stopped by {self.stopped_by}. "
            "This is the best point visited, not a global optimum: the space was not searched exhaustively."
        )

    def describe(self) -> str:
        lines = [self.claim]
        if self.screened_out:
            lines.append("")
            lines.append("Screened out before the search:")
            for name, reason in sorted(self.screened_out.items()):
                lines.append(f"  - {name}: {reason}")
        if self.trials:
            lines.append("")
            lines.append("Trials, best first:")
            for trial in sorted(self.trials, key=lambda t: (-t.epochs, t.score)):
                lines.append(f"  - {trial.describe()}")
        return "\n".join(lines)


def screen(representation: Any, architectures: Sequence[str] | None = None) -> tuple[list[str], dict[str, str]]:
    """The architectures that can take this representation, and the reason for each one that cannot."""
    from pinneapple_neural.architectures.capabilities import capabilities
    from pinneapple_neural.surrogate_interface import compatible

    if isinstance(architectures, str):
        raise TypeError("architectures must be a sequence of names")
    candidates = list(architectures) if architectures is not None else sorted(capabilities())
    if len(candidates) != len(set(candidates)):
        raise ValueError("architecture names must be distinct")
    kept: list[str] = []
    rejected: dict[str, str] = {}
    for name in candidates:
        ok, reason = compatible(name, representation)
        if ok:
            kept.append(name)
        else:
            rejected[name] = reason
    return kept, rejected


def _grid(options):
    """Accept legacy lists of settings or Cartesian grids of named choices."""
    if isinstance(options, Mapping):
        keys = tuple(options)
        choices = [options[k] for k in keys]
        if any(isinstance(v, (str, bytes)) or not isinstance(v, Sequence) or not v for v in choices):
            raise ValueError("each grid parameter needs a nonempty sequence of choices")
        if any(isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str)
               and v[0] in ("float", "int", "categorical") for v in choices):
            raise ValueError("ParamSpec ranges require sampler='random' or sampler='tpe'")
        # Bound materialization: a typo must not allocate billions of configurations.
        if math.prod(len(v) for v in choices) > 100_000:
            raise ValueError("grid exceeds 100,000 combinations; narrow the ranges")
        return [dict(zip(keys, values, strict=True)) for values in itertools.product(*choices)]
    result = [dict(x) for x in options]
    if not result:
        raise ValueError("a search grid must not be empty")
    return result


def _candidates(names, spaces, training_space, *, seed, defaults):
    """Interleave architecture grids, with reproducible exploration beyond their first row."""
    rng = random.Random(seed)
    queue = []
    for name in names:
        model_rows = _grid(spaces.get(name, defaults(name)))
        train_rows = _grid(training_space)
        if len(model_rows) * len(train_rows) > 100_000:
            raise ValueError(f"combined grid for {name} exceeds 100,000 combinations")
        rows = [(name, model, train) for model in model_rows for train in train_rows]
        # Retain first (baseline) config, sample the rest in seeded order.
        first, rest = rows[:1], rows[1:]
        rng.shuffle(rest)
        queue.append(iter(first + rest))
    while queue:
        remaining = []
        for rows in queue:
            item = next(rows, None)
            if item is not None:
                yield item
                remaining.append(rows)
        queue = remaining


def _proposal_source(names, spaces, training_space, *, seed, defaults, budget, force_adaptive=False):
    """One proposal selection path for all campaign adapters."""
    if budget.sampler == "grid" and not force_adaptive:
        return _candidates(names, spaces, training_space, seed=seed, defaults=defaults)
    from pinneapple_neural._campaign_sampling import AdaptiveCandidates

    sampler = "random" if budget.sampler == "grid" else budget.sampler
    return AdaptiveCandidates(names, spaces, training_space, seed=seed, defaults=defaults,
                              sampler=sampler, requested=budget.sampler)


class CandidateRejected(ValueError):
    """A measured candidate rejected by a gate; keep the evidence in Trial.details."""

    def __init__(self, message, details):
        super().__init__(message)
        self.details = dict(details)


def _campaign(candidates, evaluate, *, budget, seeds, rejected, metadata=None):
    """One scheduling policy for registry and FieldBench trainers.

    max_trials counts initial configurations, not promoted fits or seed repeats.
    Each rung trains from scratch with its declared epoch budget. Only the
    highest rung with a completed candidate can supply a winner.
    """
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    started = time.perf_counter()
    source = iter(candidates)
    observer = getattr(candidates, "observe", None)
    stopped = "exhausted"
    active = []
    trials = []
    best = best_model = None

    def remaining():
        return None if budget.max_seconds is None else budget.max_seconds - (time.perf_counter() - started)

    def initial():
        nonlocal stopped
        for config_id in range(budget.max_trials):
            if remaining() is not None and remaining() <= 0:
                stopped = "seconds"
                return
            try:
                item = next(source)
            except StopIteration:
                return
            entry = (config_id, item)
            active.append(entry)
            yield entry
        if stopped != "seconds":
            stopped = "trials"

    for stage_index, epochs in enumerate(budget.stages):
        stage = []
        stage_best = stage_model = None
        entries = initial() if stage_index == 0 else active
        for config_id, (name, settings, training) in entries:
            if remaining() is not None and remaining() <= 0:
                stopped = "seconds"
                if stage_index == 0:
                    trial = Trial(name, dict(settings), math.inf, 0., training=dict(training),
                                  config_id=config_id, epochs=epochs, seeds=seeds, status="incomplete",
                                  error="time budget after proposal")
                    trials.append(trial)
                    if observer is not None:
                        observer(trial)
                break
            t0 = time.perf_counter()
            scores, details, history = [], [], ()
            representative = None
            error, status = "", "completed"
            for run_seed in seeds:
                left = remaining()
                if left is not None and left <= 0:
                    status, error, stopped = "incomplete", "time budget before remaining seeds", "seconds"
                    break
                try:
                    score, model, hist, info = evaluate(name, settings, training, epochs, run_seed, left)
                    score = float(score)
                    if not math.isfinite(score):
                        raise ValueError("non-finite validation metric")
                    scores.append(score)
                    details.append(dict(info))
                    if info.get("budget_hit") and info.get("epochs_run", epochs) < epochs:
                        status, error, stopped = "incomplete", "time budget during training", "seconds"
                        break
                    if representative is None:
                        representative, history = model, tuple(hist)
                except (TrainingCancelled, EpochControlError):
                    raise
                except CandidateRejected as exc:
                    details.append(exc.details)
                    status, error = "rejected", str(exc)
                    break
                except Exception as exc:  # individual failed trials must not kill the campaign
                    status, error = "failed", f"{type(exc).__name__}: {exc}"
                    break
            if remaining() is not None and remaining() <= 0:
                stopped = "seconds"
            trial = Trial(name, dict(settings), sum(scores) / len(scores) if status == "completed" else math.inf,
                          time.perf_counter() - t0, history, dict(training), config_id, epochs,
                          seeds, tuple(scores), status, error, tuple(details))
            trials.append(trial)
            if stage_index == 0 and observer is not None:
                observer(trial)
            if status == "completed":
                stage.append(trial)
                if stage_best is None or trial.score < stage_best.score:
                    stage_best, stage_model = trial, representative
            if stopped == "seconds":
                break
        if stage_best is not None:
            best, best_model = stage_best, stage_model
        if stopped == "seconds" or not stage:
            break
        ranked = sorted(stage, key=lambda t: (t.score, t.config_id))
        keep = max(1, math.ceil(len(ranked) / budget.reduction_factor))
        promoted = {t.config_id for t in ranked[:keep]}
        active = [x for x in active if x[0] in promoted]
    sampler_meta = (candidates.report() if hasattr(candidates, "report")
                    else {"sampler_requested": budget.sampler, "sampler_used": "grid", "sampler_fallback": False})
    return Result(best=best, trials=tuple(trials), screened_out=rejected, budget=budget,
                  stopped_by=stopped, seconds=time.perf_counter() - started, best_model=best_model,
                  metadata={**(metadata or {}), **sampler_meta,
                            "strategy": "successive_halving" if len(budget.stages) > 1 else sampler_meta["sampler_used"],
                            "seeds": list(seeds), "epochs": list(budget.stages),
                            "selection": "mean validation score at highest completed rung"})


def search(
    representation: Any,
    train: Sequence[dict[str, Any]],
    validate: Sequence[dict[str, Any]],
    *,
    budget: Budget | None = None,
    architectures: Sequence[str] | None = None,
    space: dict | None = None,
    training_space: dict | None = None,
    model_kwargs: dict[str, dict[str, Any]] | None = None,
    seed: int = 0,
    seeds: Sequence[int] | None = None,
    loss_fn: Any = None,
    epoch_control: EpochControl | None = None,
) -> Result:
    """Search existing registry models; pass real input/output dimensions in model_kwargs.

    The legacy synthetic constructor table is only a fallback for old callers.
    The validation set alone determines promotion and selection.

    An optional epoch_control can restore and observe a single Adam fit. Use
    max_trials=1, one seed and a fixed epoch count without rungs or a time limit.
    TrainingCancelled propagates to the caller without scoring the partial model.
    """
    import torch

    from pinneapple_neural.architectures.instantiate import instantiate
    from pinneapple_neural.architectures.registry import ModelRegistry
    from pinneapple_neural.surrogate_interface import Surrogate, synthetic

    budget = budget or Budget()
    if epoch_control is not None and (
        budget.max_trials != 1
        or budget.rungs
        or budget.max_seconds is not None
        or (seeds is not None and len(seeds) != 1)
    ):
        raise EpochControlError("epoch_control supports one fit, one seed and a fixed epoch budget")
    space = {**SPACE, **ARCHITECTURE_SPACE} if space is None else space
    training_space = {"lr": [budget.lr]} if training_space is None else training_space
    if set(training_space) - {"lr", "weight_decay"}:
        raise ValueError("registry training_space supports lr and weight_decay; batch sizes are caller-defined")
    if not train or not validate:
        raise ValueError("a search needs both a training set and a validation set; one of them is empty")
    kept, rejected = screen(representation, architectures)
    explicit = model_kwargs or {}
    if loss_fn is None:
        def loss_fn(out, batch):
            target = batch["y"]
            if out.shape != target.shape:
                raise ValueError(f"prediction shape {out.shape} does not match target {target.shape}")
            return torch.nn.functional.mse_loss(out, target)

    def evaluate(name, settings, training, epochs, run_seed, remaining):
        lr = training.get("lr", budget.lr)
        wd = training.get("weight_decay", 0.0)
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(wd) or wd < 0:
            raise ValueError("lr must be positive and weight_decay nonnegative, both finite")
        torch.manual_seed(run_seed)  # before initialization, not only before training
        base = synthetic(name) if name not in explicit else None
        required = dict(base[1]) if base is not None else dict(explicit.get(name, {}))
        kwargs = {**required, **settings}
        # Probe constructor defaults can include irrelevant keys; actual searched
        # settings and explicit dimensions must never be silently ignored.
        strict = name in explicit
        model, report = instantiate(ModelRegistry().spec(name).cls, kwargs, strict=strict)
        ignored = {report.used_aliases.get(key, key) for key in report.dropped} & set(settings)
        if ignored:
            raise ValueError(f"constructor ignored searched settings: {sorted(ignored)}")
        surrogate = Surrogate(name, representation, model, report.normalized)
        history = surrogate.train(train, epochs=epochs, seed=run_seed, loss_fn=loss_fn,
                                  budget_seconds=remaining, epoch_control=epoch_control,
                                  **{"lr": budget.lr, **training})
        score = surrogate.evaluate(validate, loss_fn=loss_fn)["loss"]
        info = {"params": sum(p.numel() for p in model.parameters()),
                "constructor": report.normalized, "dropped": report.dropped,
                "epochs_run": len(history),
                "budget_hit": bool(history and len(history) < epochs)}
        return score, surrogate, history, info

    candidates = _proposal_source(kept, space, training_space, seed=seed, budget=budget,
                                  defaults=lambda name: ({},) if name in explicit else space.get(_input_kind(name), ({},)))
    return _campaign(candidates, evaluate, budget=budget, seeds=(seed,) if seeds is None else seeds,
                     rejected=rejected, metadata={"metric": "validation_loss", "explicit_dimensions": sorted(explicit)})


def _input_kind(name: str) -> str:
    from pinneapple_neural.architectures.capabilities import capabilities

    cap = capabilities().get(name)
    return cap.input_kind if cap is not None else ""
