"""Conditional proposal sources for the existing validation-only campaign.

A TPE study only observes the first-rung validation score, at matched
fidelity. Promotions are handled by AutoSurrogate's scheduler, not Optuna.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence

from pinneapple_neural.trainer.adaptive_sweep import _suggest_optuna, _suggest_random


def _choice_sequence(value):
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) > 0


def _range_spec(value):
    return (isinstance(value, tuple) and len(value) == 2
            and isinstance(value[0], str) and value[0] in ("float", "int", "categorical"))


def _validated_spec(value):
    """Reuse the existing ParamSpec format; discrete choices are index-coded.

    Indices avoid passing lists, tuples or classes as unsupported Optuna
    categorical values, while preserving the actual constructor choice.
    """
    if not _range_spec(value):
        if not _choice_sequence(value):
            raise ValueError("each parameter needs nonempty choices or a ParamSpec")
        return ("categorical", (list(range(len(value))),)), list(value)
    kind, args = value
    if not _choice_sequence(args):
        raise ValueError(f"empty {kind} parameter specification")
    if kind == "categorical":
        choices = args[0] if len(args) == 1 else args
        if not _choice_sequence(choices):
            raise ValueError("categorical parameter needs nonempty choices")
        return ("categorical", (list(range(len(choices))),)), list(choices)
    if len(args) not in (2, 3) or (len(args) == 3 and args[2] != "log"):
        raise ValueError(f"{kind} range needs (low, high[, 'log'])")
    lo, hi = args[:2]
    if kind == "int" and (type(lo) is not int or type(hi) is not int):
        raise ValueError("integer range bounds must be integers")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
               for x in (lo, hi)) or lo > hi:
        raise ValueError("range bounds must be finite and ordered")
    if len(args) == 3 and lo <= 0:
        raise ValueError("log range requires strictly positive bounds")
    return (kind, tuple(args)), None


def _check_parameter_names(options):
    # Constructor and training keyword names must not be coerced: e.g.
    # 1 and "1" would otherwise collapse into a single parameter.
    if any(not isinstance(key, str) for key in options):
        raise ValueError("parameter names must be strings")


def _compile(options):
    if isinstance(options, Mapping):
        _check_parameter_names(options)
        return {key: _validated_spec(value) for key, value in options.items()}, False
    rows = [dict(row) for row in options]
    if not rows:
        raise ValueError("candidate rows must not be empty")
    for row in rows:
        _check_parameter_names(row)
    return {"row": _validated_spec(rows)}, True


class AdaptiveCandidates:
    """Seeded, architecture-conditional random or optional TPE proposals.

    One study per architecture avoids comparing model-specific distributions
    of the same parameter name. Architecture coverage is round-robin; TPE
    adapts the parameter suggestions within each architecture.
    """

    def __init__(self, names, spaces, training_space, *, seed, defaults, sampler, requested=None):
        if sampler not in ("random", "tpe"):
            raise ValueError("adaptive sampler must be random or tpe")
        self.requested = requested or sampler
        self.sampler = sampler
        self.rng = random.Random(seed)
        self.models = {name: _compile(spaces.get(name, defaults(name))) for name in names}
        self.training = _compile(training_space)
        self.names = list(names)
        self.seen = {name: set() for name in self.names}
        self.studies = {}
        self.pending = None
        self.duplicates = 0
        self.exhausted = []
        self.optuna = None
        if sampler == "tpe":
            try:
                import optuna
            except ImportError:
                self.sampler = "random"
            else:
                self.optuna = optuna
                for index, name in enumerate(self.names):
                    self.studies[name] = optuna.create_study(
                        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed + index),
                        pruner=optuna.pruners.NopPruner(),
                    )

    def __iter__(self):
        return self

    def _draw(self, compiled, prefix, trial):
        specs, row_mode = compiled
        values = {}
        for key, (spec, decode) in specs.items():
            value = (_suggest_random(self.rng, prefix + key, spec) if trial is None
                     else _suggest_optuna(trial, prefix + key, spec))
            values[key] = value if decode is None else decode[value]
        return dict(values["row"]) if row_mode else values

    def __next__(self):
        if self.pending is not None:
            raise RuntimeError("proposal must be observed before asking for another")
        while self.names:
            name = self.names.pop(0)
            study = self.studies.get(name)
            # Avoid retraining identical proposals. Bound retries for tiny
            # finite spaces; exhaustion is reported rather than hidden.
            for _ in range(64):
                trial = study.ask() if study is not None else None
                model = self._draw(self.models[name], "model/", trial)
                train = self._draw(self.training, "training/", trial)
                key = json.dumps([model, train], sort_keys=True, default=repr)
                if key in self.seen[name]:
                    self.duplicates += 1
                    if trial is not None:
                        study.tell(trial, state=self.optuna.trial.TrialState.PRUNED)
                    continue
                self.seen[name].add(key)
                self.names.append(name)
                self.pending = (name, trial)
                return name, model, train
            self.exhausted.append(name)
        raise StopIteration

    def observe(self, result):
        """Tell the sampler only the comparable first-rung validation score."""
        if self.pending is None or self.pending[0] != result.architecture:
            raise RuntimeError("proposal/result mismatch")
        name, trial = self.pending
        if trial is not None:
            study = self.studies[name]
            if result.status == "completed":
                study.tell(trial, float(result.score))
            else:
                state = (self.optuna.trial.TrialState.PRUNED if result.status == "incomplete"
                         else self.optuna.trial.TrialState.FAIL)
                study.tell(trial, state=state)
        self.pending = None

    def report(self):
        return {"sampler_requested": self.requested, "sampler_used": self.sampler,
                "sampler_fallback": self.requested == "tpe" and self.sampler != "tpe",
                "sampler_duplicate_proposals": self.duplicates,
                "sampler_retry_exhausted": list(self.exhausted),
                "sampler_observation": "first-rung mean validation score"}
