"""Architecture + hyperparameter search over the existing model catalog.

**What this is**: a *search-based* joint selection of (architecture family,
architecture hyperparameters, learning rate) over a fixed, already-registered
catalog (``pinneapple_neural.architectures.ModelRegistry``), driven by the
same Optuna TPE-sampler-with-median-pruner / random-search-fallback
machinery that ``pinneapple_neural.trainer.adaptive_sweep`` already uses.
Each Optuna "trial" both picks an architecture *and* samples that
architecture's hyperparameters (architecture choice is treated as just
another categorical hyperparameter — a flat search space, exactly the shape
``AdaptiveSweepConfig.param_space`` already expects), builds it via
``ModelRegistry.build()``, trains it for a small number of epochs on a real
``ArenaProblem`` via the real ``pinneapple_arena.trainer.train_pinn`` path,
and scores it from the real evaluation metrics (+ optionally the real
``TrainResult.physics_residual``).

**What this is not**: this is *not* a differentiable / weight-sharing NAS
(no DARTS-style supernet, no shared weights across candidates, no gradient
w.r.t. architecture choice). Every trial trains an independent model from
scratch. That is a deliberate scope decision — a true weight-sharing NAS
would be a much larger undertaking than the existing infrastructure (a
fixed architecture catalog + a black-box Optuna sweep) naturally supports,
and "search over the catalog + its hyperparameters" is what is actually
useful on top of what already exists (:mod:`pinneapple_arena.arena`'s
Arena, :mod:`pinneapple_neural.trainer.adaptive_sweep`'s AdaptiveSweep).

Why only re-implement part of ``adaptive_sweep``'s Optuna wiring
------------------------------------------------------------------
``adaptive_sweep.run_adaptive_sweep`` samples one *flat, unconditional*
parameter space every trial and returns a plain list of trial dicts — no
access to the underlying ``optuna.Study`` object. That flat-space model is
exactly what we want here too (architecture name + every candidate
architecture's hyperparameters, all sampled every trial; the trial function
below simply ignores whichever candidates' hyperparameters weren't the ones
selected for that trial — wasted samples, but harmless with the small
trial budgets a search inner-loop like this uses). But ``NASResult`` is
required to expose the raw ``optuna.Study`` (useful for external
introspection, e.g. ``optuna.visualization``), which
``run_adaptive_sweep``'s return type cannot carry. Since touching
``adaptive_sweep.py`` is out of scope for this module, :func:`search_architecture`
reuses ``adaptive_sweep``'s actual parameter-sampling primitives
(``_suggest_optuna``/``_suggest_random`` — the part that knows how to turn a
``("float"|"int"|"categorical", args)`` spec into a sampled value, including
log-uniform ranges) and follows the exact same
``TPESampler`` + ``MedianPruner`` / "``ImportError`` -> dependency-free
random-search fallback" pattern, rather than writing a second, parallel
parsing of the parameter-spec mini-language.
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pinneapple_neural.architectures import ModelRegistry
from pinneapple_neural.trainer.adaptive_sweep import (
    ParamSpec,
    _suggest_optuna,
    _suggest_random,
)

from .config import ModelConfig, NetworkConfig, TrainingConfig
from .problems import ArenaProblem
from .trainer import TrainResult, evaluate_model, train_pinn

# ── per-architecture hyperparameter search spaces ──────────────────────────
#
# Default candidate set is deliberately a small, tractable subset of the 12
# registered architecture families, not all of them:
#
#   - vanilla_pinn : plain MLP PINN (pinneapple_neural.architectures.pinns
#                    .vanilla.VanillaPINN) — constructor takes only
#                    (in_dim, out_dim, hidden: List[int], activation: str).
#   - modified_mlp : Wang et al. "modified MLP" PINN with a Fourier
#                    embedding gate — constructor takes
#                    (in_dim, out_dim, hidden_dim: int, n_layers: int,
#                    activation: Type[nn.Module]).
#   - siren        : sinusoidal-activation PINN (Sitzmann et al.) —
#                    constructor takes (in_dim, out_dim, hidden_dim: int,
#                    n_layers: int, omega_0: float).
#
# These three were picked because: (a) they all train through the same
# `train_pinn` autograd-residual path used elsewhere in Arena (no grids,
# graphs, or branch/trunk operator splits to assemble), (b) their
# constructors expose a handful of simple scalar/categorical
# hyperparameters with no cross-parameter constraints, and (c) they span a
# genuinely different inductive bias each (plain MLP vs. Fourier-embedded
# MLP vs. sinusoidal activations), so the search is not just re-discovering
# the same architecture three times. Other registered families (FNO,
# DeepONet, MeshGraphNet, transformer variants, the imported operator framework-equivariant
# operators, ...) need structurally different training data (grids, graphs,
# branch/trunk pairs) and were left out of the *default* space rather than
# forced through a one-size-fits-all trial loop; a caller can still search
# over them by passing a custom `ArchitectureSearchSpace` with an
# appropriate `build_kwargs_fn` (see `ArchitectureCandidate`).

_ACTIVATIONS = ["tanh", "silu", "gelu"]
_ACTIVATION_CLASSES = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}


def _vanilla_pinn_kwargs(params: dict[str, Any], in_dim: int, out_dim: int) -> dict[str, Any]:
    hidden = [params["width"]] * params["n_layers"]
    return dict(in_dim=in_dim, out_dim=out_dim, hidden=hidden, activation=params["activation"])


def _modified_mlp_kwargs(params: dict[str, Any], in_dim: int, out_dim: int) -> dict[str, Any]:
    return dict(
        in_dim=in_dim, out_dim=out_dim,
        hidden_dim=params["hidden_dim"], n_layers=params["n_layers"],
        activation=_ACTIVATION_CLASSES[params["activation"]],
    )


def _siren_kwargs(params: dict[str, Any], in_dim: int, out_dim: int) -> dict[str, Any]:
    return dict(
        in_dim=in_dim, out_dim=out_dim,
        hidden_dim=params["hidden_dim"], n_layers=params["n_layers"],
        omega_0=params["omega_0"],
    )


@dataclass
class ArchitectureCandidate:
    """One searchable architecture: its ``ModelRegistry`` key, its own
    hyperparameter search space (in the same ``ParamSpec`` mini-language
    ``AdaptiveSweepConfig.param_space`` uses — ``("float"|"int", (lo, hi))``,
    optionally ``(..., "log")``, or ``("categorical", (choices,))``), and a
    function that turns one sampled-hyperparameter dict into the exact
    kwargs ``ModelRegistry.build(name, **kwargs)`` needs. The build-kwargs
    indirection exists because constructors are not uniform — e.g.
    ``modified_mlp`` wants an actual ``Type[nn.Module]`` for ``activation``
    where ``vanilla_pinn`` wants a plain string; ``instantiate()`` filters
    *unknown* kwargs but does not type-convert known ones, so this mapping
    has to be exact per architecture rather than generic.
    """
    name: str
    param_space: dict[str, ParamSpec]
    build_kwargs_fn: Callable[[dict[str, Any], int, int], dict[str, Any]]


DEFAULT_CANDIDATES: dict[str, ArchitectureCandidate] = {
    "vanilla_pinn": ArchitectureCandidate(
        name="vanilla_pinn",
        param_space={
            "n_layers": ("int", (2, 5)),
            "width": ("int", (16, 128)),
            "activation": ("categorical", (_ACTIVATIONS,)),
        },
        build_kwargs_fn=_vanilla_pinn_kwargs,
    ),
    "modified_mlp": ArchitectureCandidate(
        name="modified_mlp",
        param_space={
            "n_layers": ("int", (2, 6)),
            "hidden_dim": ("int", (16, 128)),
            "activation": ("categorical", (_ACTIVATIONS,)),
        },
        build_kwargs_fn=_modified_mlp_kwargs,
    ),
    "siren": ArchitectureCandidate(
        name="siren",
        param_space={
            "n_layers": ("int", (2, 6)),
            "hidden_dim": ("int", (16, 128)),
            "omega_0": ("float", (5.0, 60.0)),
        },
        build_kwargs_fn=_siren_kwargs,
    ),
}

_DEFAULT_LR_SPACE: ParamSpec = ("float", (1e-4, 1e-2, "log"))


@dataclass
class ArchitectureSearchSpace:
    """Which architectures are candidates, plus each one's hyperparameter
    search space and a shared learning-rate range applied to every
    candidate (learning rate isn't architecture-specific, so it lives
    outside `candidates` rather than being duplicated in each one).
    """
    candidates: dict[str, ArchitectureCandidate] = field(
        default_factory=lambda: dict(DEFAULT_CANDIDATES))
    lr_param_space: ParamSpec = _DEFAULT_LR_SPACE

    @property
    def architecture_names(self) -> list[str]:
        return sorted(self.candidates)

    def _flat_param_space(self) -> dict[str, ParamSpec]:
        """Flatten into the shape ``AdaptiveSweepConfig.param_space``
        expects: one unconditional entry per parameter, architecture
        candidates' hyperparameters namespaced by ``"<arch>__<param>"`` so
        names never collide across architectures."""
        space: dict[str, ParamSpec] = {
            "architecture": ("categorical", (self.architecture_names,)),
            "lr": self.lr_param_space,
        }
        for arch_name, cand in self.candidates.items():
            for pname, pspec in cand.param_space.items():
                space[f"{arch_name}__{pname}"] = pspec
        return space


# ── scoring ──────────────────────────────────────────────────────────────

def _accuracy_score(eval_out: dict[str, Any], field_names: list[str]) -> float:
    """Mean relative-L2 error across fields — lower is better. Mirrors
    ``pinneapple_arena.arena._accuracy_score`` exactly (same metric Arena's
    own ranking uses), computed locally here rather than imported since
    that helper is a private symbol of a different module."""
    m = eval_out.get("metrics", {})
    rels = [m[f"rel_{f}"] for f in field_names if f"rel_{f}" in m]
    if not rels:
        return float("nan")
    return float(np.mean(rels))


def _score(eval_out: dict[str, Any], field_names: list[str],
          physics_residual: float | None, physics_aware: bool, lam: float) -> tuple[float, float]:
    """The search objective (lower is better). Returns ``(score, accuracy)``
    — the plain accuracy component is returned alongside the combined score
    so callers (and ``all_trials`` records) can see how much of the score
    came from accuracy vs. the physics-residual penalty.

    Plain mode: ``score == accuracy`` (mean relative-L2 error), the same
    notion Arena's default ranking already uses.

    ``physics_aware=True``: reuses the *actual* ``TrainResult.physics_residual``
    that ``train_pinn`` already computes (never re-derived — see
    ``pinneapple_arena.trainer.TrainResult.physics_residual``'s own
    docstring) and combines it with accuracy as
    ``score = accuracy + lambda * physics_residual``. This is a simple
    additive penalty, not a principled multi-objective scalarization: a
    model that fits the *evaluation points* well but violates the PDE
    between them (the exact failure mode ``physics_aware_rank`` in
    ``arena.py`` flags post-hoc) scores worse here and is less likely to be
    selected as "best" by the search. ``lambda`` (default 1.0) trades the
    two off — larger values bias the search toward low-residual (physically
    consistent) models even at some accuracy cost; there is no universally
    "right" value since accuracy and residual are typically on different
    scales, so callers with unusual scaling (e.g. very small/large PDE
    residual magnitudes) should override it. Falls back to pure accuracy
    for any trial where no residual is available (e.g. non-PINN candidates,
    or `physics_aware=False`).
    """
    acc = _accuracy_score(eval_out, field_names)
    if physics_aware and physics_residual is not None:
        return float(acc + lam * physics_residual), acc
    return float(acc), acc


# ── result container ────────────────────────────────────────────────────

@dataclass
class NASResult:
    best_architecture: str | None
    best_hyperparams: dict[str, Any]
    best_score: float
    all_trials: list[dict[str, Any]]
    study: Any | None = None  # raw optuna.Study, or None under the random-search fallback


# ── the search loop ─────────────────────────────────────────────────────

def _prepare_problem(problem, *, n_train, n_bc, n_col, grid_n, seed):
    # One fixed reference grid and collocation set for the entire campaign.
    xy_int, _, xy_bc, y_bc, xy_eval, y_eval, fields = problem.supervised_data(
        n_train=n_train, n_bc=n_bc, grid_n=grid_n)
    rng = np.random.default_rng(seed if seed is not None else 0)
    xy_col = rng.uniform(xy_int.min(axis=0), xy_int.max(axis=0), (n_col, problem.input_dim))
    return xy_col, xy_bc, y_bc, xy_eval, y_eval, fields


def _fit_candidate(problem, prepared, candidate, params, training, *, epochs, seed, device, physics_aware, lam):
    xy_col, xy_bc, y_bc, xy_eval, y_eval, fields = prepared
    if seed is not None:
        torch.manual_seed(seed)
    kwargs = candidate.build_kwargs_fn(params, problem.input_dim, problem.output_dim)
    model = ModelRegistry.build(candidate.name, **kwargs)
    tc = dict(training)
    if seed is not None:
        tc["seed"] = seed
    cfg = ModelConfig(name=f"nas__{candidate.name}", type=candidate.name, network=NetworkConfig(),
                      training=TrainingConfig(epochs=epochs, **tc))
    result = train_pinn(model, cfg, pinn_residuals_fn=problem.pinn_residuals,
                        xy_int=xy_col, xy_bc=xy_bc, uv_bc=y_bc, problem_params={}, device=device)
    evaluated = evaluate_model(result, cfg, xy_eval, y_eval, fields, device=device)
    score, accuracy = _score(evaluated, fields, result.physics_residual, physics_aware, lam)
    if not np.isfinite(score):
        raise ValueError("non-finite validation score")
    return score, accuracy, result, evaluated["metrics"]


def _grid_fingerprint(points, *, reject_duplicate_rows=False):
    """Reuse the mesh identity digest for an order-independent grid.

    Only independent, single-problem reference requests require unique
    canonical coordinate rows; historical training grid digests stay unchanged.
    """
    from pinneapple_data.geometry_identity import GeometryIdentity

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("reference coordinates must be a finite nonempty matrix")
    points = np.round(points, 9)
    points[points == 0] = 0.0
    points = points[np.lexsort(points.T[::-1])]
    if reject_duplicate_rows and np.any(np.all(points[1:] == points[:-1], axis=1)):
        raise ValueError("reference grid contains duplicate canonical coordinate rows")
    return GeometryIdentity.from_points(points, name="reference_grid").digest


def evaluate_campaign_winner(result, data, *, device="cpu"):
    """Score the frozen first-seed Arena model on a caller-provided reference.

    Refuse duplicate canonical coordinate rows within this request, and exact
    reuse (including reordered rows) of the selection grid or complete
    collocation/boundary grids. The caller remains responsible for genuinely
    independent reference provenance, including partial overlap.
    """
    if not isinstance(data, dict) or not {"points", "reference", "field_names"} <= data.keys():
        raise ValueError("Arena evaluation expects points, reference and field_names")
    points = np.asarray(data["points"])
    ref = np.asarray(data["reference"])
    fields = list(data["field_names"])
    metadata = result.metadata
    if fields != metadata["field_names"]:
        raise ValueError("reference field names must match the campaign")
    if points.ndim != 2 or points.shape[1] != metadata["input_dim"]:
        raise ValueError("reference input dimensions differ from campaign")
    digest = _grid_fingerprint(points, reject_duplicate_rows=True)
    if digest in metadata["used_grid_fingerprints"]:
        raise ValueError("reference grid repeats a training or validation grid")
    if ref.ndim == 1 and len(fields) == 1:
        ref = ref[:, None]
    if ref.shape != (len(points), len(fields)) or not np.isfinite(ref).all():
        raise ValueError("reference values must be finite and aligned with points and fields")
    name = result.best.architecture
    cfg = ModelConfig(name=f"frozen__{name}", type=name, network=NetworkConfig(), training=TrainingConfig())
    model = result.best_model.to(device)
    try:
        fitted = TrainResult(name=name, model=model, train_losses=[], train_time=0.)
        assessed = evaluate_model(fitted, cfg, points, ref, fields, device=device)
        pred = np.asarray(assessed["pred"])
        if pred.shape != ref.shape or not np.isfinite(pred).all():
            raise ValueError("frozen prediction must be finite and match the reference shape")
        metrics = assessed["metrics"]
        if not all(np.isfinite(float(v)) for v in metrics.values()):
            raise ValueError("non-finite frozen evaluation metric")
        accuracy = _accuracy_score(assessed, fields)
    finally:
        model.to("cpu")
    return {"split": "caller_reference", "architecture": name, "seed": result.best.seeds[0],
            "n_points": len(points), "reference_grid_fingerprint": digest,
            "reference_origin": data.get("reference_origin"), "metrics": metrics,
            "accuracy": accuracy, "qualification": "NOT_ASSESSED",
            "independence": "caller-declared; exact training/validation grid reuse refused"}


def search_campaign(problem, *, budget=None, architectures=None, seed=0, seeds=None,
                    search_space=None, training_space=None, physics_aware=False, lam=1.0,
                    n_train=64, n_bc=32, n_col=128, grid_n=12, device="cpu", **train_kwargs):
    """Arena PDE adapter for the same bounded campaign as AutoSurrogate and FieldBench.

    Uses the existing NAS conditional parameter samplers and Arena PINN trainer.
    The reference grid is validation; an independent final grid is not generated
    or scored automatically. The legacy search_architecture retains its Optuna API.
    """
    from pinneapple_neural.auto_surrogate import Budget, _campaign, _proposal_source

    budget = budget or Budget(max_trials=20, epochs_per_trial=300, lr=1e-3)
    if search_space is not None and architectures is not None:
        raise ValueError("pass architectures or search_space, not both")
    if isinstance(architectures, str):
        raise TypeError("architectures must be a sequence of names")
    names = list(DEFAULT_CANDIDATES if architectures is None else architectures)
    if search_space is None and (not names or len(set(names)) != len(names)):
        raise ValueError("provide distinct architecture names")
    space = search_space or ArchitectureSearchSpace(candidates={n: DEFAULT_CANDIDATES[n] for n in names})
    if not space.candidates:
        raise ValueError("empty Arena search space")
    allowed = set(TrainingConfig.__dataclass_fields__) - {"epochs", "seed"}
    fixed = dict(train_kwargs)
    if set(fixed) - allowed or set(training_space or {}) - allowed:
        raise ValueError("unsupported Arena training option")
    train_space = {"lr": space.lr_param_space, **{k: [v] for k, v in fixed.items()},
                   **(training_space or {})}
    prepared = _prepare_problem(problem, n_train=n_train, n_bc=n_bc, n_col=n_col, grid_n=grid_n, seed=seed)
    candidates = _proposal_source(list(space.candidates),
                                  {name: cand.param_space for name, cand in space.candidates.items()},
                                  train_space, seed=seed, defaults=lambda _: {}, budget=budget,
                                  force_adaptive=True)

    def evaluate(name, settings, training, epochs, run_seed, remaining):
        score, accuracy, result, metrics = _fit_candidate(
            problem, prepared, space.candidates[name], settings, training, epochs=epochs, seed=run_seed,
            device=device, physics_aware=physics_aware, lam=lam)
        if physics_aware and result.physics_residual is None:
            raise ValueError("physics-aware ranking requires a measured physics residual")
        result.model.to("cpu")
        return score, result.model, result.train_losses, {
            "accuracy": accuracy, "physics_residual": result.physics_residual, "metrics": metrics,
            "params": sum(p.numel() for p in result.model.parameters()), "epochs_run": len(result.train_losses),
            "train_seconds": result.train_time,
        }

    return _campaign(candidates, evaluate, budget=budget, seeds=(seed,) if seeds is None else seeds, rejected={},
                     metadata={"backend": "arena", "metric": "validation_grid_accuracy"
                               + ("_plus_physics_residual" if physics_aware else ""),
                               "physics_aware": physics_aware, "lambda": lam, "grid_n": grid_n,
                               "n_train": n_train, "n_bc": n_bc, "n_col": n_col,
                               "field_names": list(prepared[-1]), "input_dim": problem.input_dim,
                               "used_grid_fingerprints": [_grid_fingerprint(prepared[i]) for i in (0, 1, 3)],
                               "test_evaluated": False, "time_limit": "between Arena fits"})


def search_architecture(
    problem: ArenaProblem,
    search_space: ArchitectureSearchSpace | None = None,
    n_trials: int = 20,
    physics_aware: bool = False,
    lam: float = 1.0,
    epochs_per_trial: int = 300,
    n_train: int = 64,
    n_bc: int = 32,
    n_col: int = 128,
    grid_n: int = 12,
    device: str = "cpu",
    seed: int | None = None,
    timeout: float | None = None,
    **train_kwargs: Any,
) -> NASResult:
    """Search over ``search_space`` (architecture name + each architecture's
    hyperparameters, jointly) for the model that best solves ``problem``.

    Each trial: samples an architecture name and that architecture's
    hyperparameters (+ a shared learning rate) from ``search_space``,
    builds it via ``ModelRegistry.build``, trains it for
    ``epochs_per_trial`` epochs via the real ``train_pinn`` path (small
    epoch budget by design — this is a search *inner loop*, not a full
    training run; raise ``epochs_per_trial`` for a more accurate search at
    the cost of wall-clock time), evaluates it on ``problem``'s held-out
    grid via the real ``evaluate_model``, and scores it via :func:`_score`.

    Uses Optuna's TPE sampler + median pruner when Optuna is installed
    (same as ``pinneapple_neural.trainer.adaptive_sweep``), else falls back
    to dependency-free random search — no pruning in that case, matching
    ``adaptive_sweep``'s own fallback behaviour.

    Parameters
    ----------
    problem : an ``ArenaProblem`` (e.g. from ``pinneapple_arena.problems.get_problem``).
        Must support ``supervised_data`` + ``pinn_residuals`` (all built-in
        Arena problems do) since every default candidate architecture
        trains through ``train_pinn``.
    search_space : candidate architectures + their hyperparameter ranges.
        Defaults to :data:`DEFAULT_CANDIDATES` (``vanilla_pinn``,
        ``modified_mlp``, ``siren``) wrapped in an ``ArchitectureSearchSpace``.
    n_trials : number of architecture+hyperparameter combinations to try.
    physics_aware : if True, penalize accuracy by the trained model's
        ``TrainResult.physics_residual`` (see :func:`_score`).
    lam : the accuracy/physics-residual tradeoff weight, only used when
        ``physics_aware=True``.
    epochs_per_trial, n_train, n_bc, n_col, grid_n : kept small by default
        (this is a search mechanism, not a full training run) — override
        for a more faithful (slower) search.
    timeout : optional wall-clock budget in seconds for the whole search
        (Optuna backend: passed straight to ``study.optimize(timeout=...)``;
        random-search fallback: checked between trials).
    **train_kwargs : forwarded to ``TrainingConfig`` for every trial (e.g.
        ``grad_clip``, ``scheduler``, ``optimizer``, ``weight_decay``) —
        unrecognized keys are silently dropped, ``epochs``/``lr`` are
        ignored here since they are controlled by ``epochs_per_trial`` and
        the per-trial sampled learning rate respectively.

    Returns
    -------
    NASResult
    """
    space = search_space or ArchitectureSearchSpace()
    if not space.candidates:
        raise ValueError("search_space has no architecture candidates to search over.")
    flat_space = space._flat_param_space()

    tc_kwargs = {k: v for k, v in train_kwargs.items()
                if k in TrainingConfig.__dataclass_fields__ and k not in ("epochs", "lr")}

    prepared = _prepare_problem(problem, n_train=n_train, n_bc=n_bc, n_col=n_col, grid_n=grid_n, seed=seed)

    all_trials: list[dict[str, Any]] = []

    def _eval_params(params: dict[str, Any]) -> float:
        arch_name = params["architecture"]
        lr = params["lr"]
        cand = space.candidates[arch_name]
        arch_params = {p: params[f"{arch_name}__{p}"] for p in cand.param_space}
        record: dict[str, Any] = {"architecture": arch_name,
                                  "hyperparams": dict(arch_params, lr=lr)}
        try:
            score, accuracy, result, _ = _fit_candidate(
                problem, prepared, cand, arch_params, {"lr": lr, **tc_kwargs}, epochs=epochs_per_trial,
                seed=seed, device=device, physics_aware=physics_aware, lam=lam)
        except Exception as e:
            record["score"] = None
            record["error"] = str(e)
            all_trials.append(record)
            raise
        record["score"] = score
        record["accuracy"] = accuracy
        record["physics_residual"] = result.physics_residual
        all_trials.append(record)
        return score

    try:
        import optuna
        study = _run_optuna(_eval_params, flat_space, n_trials, seed, timeout, optuna)
    except ImportError:
        study = None
        _run_random_search(_eval_params, flat_space, n_trials, seed, timeout)

    scored = [t for t in all_trials if t.get("score") is not None]
    if not scored:
        return NASResult(best_architecture=None, best_hyperparams={},
                         best_score=float("nan"), all_trials=all_trials, study=study)

    best = min(scored, key=lambda t: t["score"])
    return NASResult(
        best_architecture=best["architecture"],
        best_hyperparams=best["hyperparams"],
        best_score=best["score"],
        all_trials=all_trials,
        study=study,
    )


def _run_optuna(objective_fn: Callable[[dict[str, Any]], float],
                flat_space: dict[str, ParamSpec], n_trials: int,
                seed: int | None, timeout: float | None, optuna) -> Any:
    """Same sampler/pruner construction as
    ``adaptive_sweep._run_with_optuna``: ``TPESampler`` + ``MedianPruner``.
    Trials here never call ``trial.report``/pruning (no natural
    intermediate metric — a training run's whole point is a single final
    score), so the pruner is effectively inert; kept for parity with
    ``adaptive_sweep`` and so a caller inspecting ``NASResult.study`` sees
    the same setup they'd get from an ``AdaptiveSweep`` run."""
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner()
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    def _objective(trial):
        params = {name: _suggest_optuna(trial, name, spec) for name, spec in flat_space.items()}
        return objective_fn(params)

    study.optimize(_objective, n_trials=n_trials, timeout=timeout, catch=(Exception,))
    return study


def _run_random_search(objective_fn: Callable[[dict[str, Any]], float],
                       flat_space: dict[str, ParamSpec], n_trials: int,
                       seed: int | None, timeout: float | None) -> None:
    """Dependency-free fallback, matching
    ``adaptive_sweep._run_with_random_search``'s behaviour (uniform/random
    sampling, no pruning)."""
    rng = random.Random(seed)
    t0 = time.time()
    for _ in range(n_trials):
        if timeout is not None and (time.time() - t0) > timeout:
            break
        params = {name: _suggest_random(rng, name, spec) for name, spec in flat_space.items()}
        try:
            objective_fn(params)
        except Exception:
            continue

