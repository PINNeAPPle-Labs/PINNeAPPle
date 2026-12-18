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

What it does not do: it does not search a continuous space. The candidates are a small explicit grid per
architecture, because a search whose space is a guess produces a winner whose margin is a guess too.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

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


@dataclass(frozen=True)
class Budget:
    """What the search is allowed to spend. Both limits are checked, and whichever binds is reported."""

    max_trials: int = 8
    max_seconds: float | None = None
    epochs_per_trial: int = 2
    lr: float = 1e-2

    def __post_init__(self) -> None:
        if self.max_trials < 1:
            raise ValueError(f"max_trials must be at least 1; got {self.max_trials}")
        if self.max_seconds is not None and not self.max_seconds > 0:
            raise ValueError(f"max_seconds must be positive or None; got {self.max_seconds}")
        if self.epochs_per_trial < 1:
            raise ValueError(f"epochs_per_trial must be at least 1; got {self.epochs_per_trial}")


@dataclass(frozen=True)
class Trial:
    """One architecture at one point of the grid, and what it scored on the validation set."""

    architecture: str
    settings: dict[str, Any]
    score: float
    seconds: float
    history: tuple[float, ...] = ()

    def describe(self) -> str:
        settings = ", ".join(f"{k}={v}" for k, v in sorted(self.settings.items())) or "defaults"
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
            for trial in sorted(self.trials, key=lambda t: t.score):
                lines.append(f"  - {trial.describe()}")
        return "\n".join(lines)


def screen(representation: Any, architectures: Sequence[str] | None = None) -> tuple[list[str], dict[str, str]]:
    """The architectures that can take this representation, and the reason for each one that cannot."""
    from pinneapple_neural.architectures.capabilities import capabilities
    from pinneapple_neural.surrogate_interface import compatible

    candidates = list(architectures) if architectures is not None else sorted(capabilities())
    kept: list[str] = []
    rejected: dict[str, str] = {}
    for name in candidates:
        ok, reason = compatible(name, representation)
        if ok:
            kept.append(name)
        else:
            rejected[name] = reason
    return kept, rejected


def search(
    representation: Any,
    train: Sequence[dict[str, Any]],
    validate: Sequence[dict[str, Any]],
    *,
    budget: Budget | None = None,
    architectures: Sequence[str] | None = None,
    space: dict[str, tuple[dict[str, Any], ...]] | None = None,
    seed: int = 0,
) -> Result:
    """Search the grid on the validation set, within the budget, and report the best observed.

    ``train`` and ``validate`` are the only data this function can see: there is no test parameter, so a search
    cannot tune against the set the result will be quoted on.
    """
    from pinneapple_neural.surrogate_interface import Surrogate, synthetic

    budget = budget or Budget()
    space = space or SPACE
    if not train or not validate:
        raise ValueError("a search needs both a training set and a validation set; one of them is empty")

    kept, rejected = screen(representation, architectures)
    started = time.perf_counter()
    trials: list[Trial] = []
    stopped_by = "exhausted"

    for name in kept:
        kind = _input_kind(name)
        for settings in space.get(kind, ({},)):
            if len(trials) >= budget.max_trials:
                stopped_by = "trials"
                break
            if budget.max_seconds is not None and time.perf_counter() - started >= budget.max_seconds:
                stopped_by = "seconds"
                break
            trial_started = time.perf_counter()
            try:
                # the space carries the *size*; the required constructor arguments come from the same table the
                # probe uses, so a search cannot drift from what the probe measured
                base = synthetic(name)
                required = dict(base[1]) if base is not None else {}
                surrogate = Surrogate.build(name, representation=representation, **{**required, **settings})
                history = surrogate.train(train, epochs=budget.epochs_per_trial, lr=budget.lr, seed=seed)
                score = surrogate.evaluate(validate)["loss"]
            except Exception as exc:  # noqa: BLE001 - a candidate that cannot run is not a candidate
                rejected[name] = f"{type(exc).__name__}: {exc}"
                break
            trials.append(
                Trial(name, dict(settings), float(score), time.perf_counter() - trial_started, tuple(history))
            )
        if stopped_by != "exhausted":
            break

    best = min(trials, key=lambda t: t.score) if trials else None
    return Result(
        best=best,
        trials=tuple(trials),
        screened_out=rejected,
        budget=budget,
        stopped_by=stopped_by,
        seconds=time.perf_counter() - started,
    )


def _input_kind(name: str) -> str:
    from pinneapple_neural.architectures.capabilities import capabilities

    cap = capabilities().get(name)
    return cap.input_kind if cap is not None else ""
