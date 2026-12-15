"""``pp.zoo.finetune_recipe``: the standard recipe for fine-tuning a shipped model on a small fraction of its data,
and the benchmark that decides whether the result may be called a success.

    import pinneapple as pp
    res = pp.zoo.finetune_recipe("airfoil_cst_rans_mlp")            # 5 % of the training split, its own gate as target
    print(res.table())                                               # pretrained | fine-tuned | from scratch | target
    res.claim()                                                      # raises when the defined error was not reached

The protocol, stated once so a result can be read without guessing:

1. **The split is leakage-safe.** The rows come from the model's own dataset. The held-out ``test`` split is read
   once, at the end, and is never passed to either fit. The fine-tuning rows are drawn from the ``train`` split
   (after the model's ``replay_mask``, so an unsteady run the model was not fitted on is not used here either); the
   validation slice that early stopping watches is drawn from the rows the fine-tune does *not* see. A row that is in
   both the fine-tuning set and the test split stops the run (:class:`ZooError`) instead of being averaged away.
2. **The budget is the fraction of the data, and nothing else.** ``fraction`` (5 % by default) of the train rows, with
   ``trainable`` (the output layers only by default), ``lr``, ``epochs``, ``batch``, ``weight_decay``, ``patience`` and
   ``min_delta`` stated as :class:`Recipe` fields with their defaults. The same recipe -- same rows, same seed, same
   optimiser, same early-stopping rule -- is what the from-scratch baseline runs.
3. **Three numbers on the untouched test split, not one.** The model *as shipped*, the *fine-tuned* model, and the
   *same architecture trained from scratch* on the same small set. Without the third there is no claim about
   pretraining, only a claim about training; without the first there is no way to see what the fine-tune cost.
4. **The error is defined before the run.** The targets default to the model's own acceptance limits on the test
   split (``spec["acceptance"]`` in ``manifest.json``, the gate the zoo publishes the model against) and can be
   overridden by the caller. :meth:`RecipeResult.claim` raises :class:`FinetuneClaimError` when a target is missed, so
   a caller cannot report a success the numbers do not support; nothing here changes a tolerance to make one hold, and
   nothing here calls the result *validated* -- that is ``pinneapple_catalog``'s word, not this module's.

``pp.zoo.finetune`` (the older entry point) answers a different question: "does fine-tuning on my new cases keep the
model good on the cases it already knew", and mixes the original training data back in (``replay=True``). This module
deliberately does not replay -- the whole point is what 5 % buys.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import datasets
from ._artifacts import ZooError
from ._models import ZooModel, copy_model, fit_early_stopping

__all__ = ["Recipe", "RecipeResult", "finetune_recipe", "FinetuneClaimError"]


class FinetuneClaimError(ZooError):
    """The fine-tuned model did not reach a target the caller defined: no claim of success is allowed."""


# ---------------------------------------------------------------------------------------------- the recipe
@dataclass(frozen=True)
class Recipe:
    """The parameters of the small-data fine-tune, with the defaults this module measures with.

    ``fraction`` -- share of the training split the fine-tune sees (5 % by default: the point of the recipe).
    ``trainable`` -- ``"readout"`` freezes the trunk and trains the output layers (:meth:`ZooModel.readout`, one per
    ensemble head), which is what a few dozen rows can determine; ``"all"`` trains every weight.
    ``lr``, ``epochs``, ``batch``, ``weight_decay`` -- Adam, as everywhere else in the zoo.
    ``patience`` -- epochs without a validation improvement before stopping (0 disables early stopping, and then the
    validation rows are not used at all); ``min_delta`` -- the absolute improvement on the normalised loss that counts.
    ``validation_fraction`` -- share of the rows the fine-tune does not take that early stopping watches.
    ``seed`` -- draw of the fine-tuning rows, of the validation rows, of the batch order and of the scratch init.
    """

    fraction: float = 0.05
    trainable: str = "readout"
    lr: float = 3e-4
    epochs: int = 300
    batch: int = 64
    weight_decay: float = 0.0
    patience: int = 30
    min_delta: float = 0.0
    validation_fraction: float = 0.2
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < float(self.fraction) <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {self.fraction}")
        if self.trainable not in ("readout", "all"):
            raise ValueError(f"trainable must be 'readout' or 'all', got {self.trainable!r}")
        if float(self.lr) <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if int(self.epochs) < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}")
        if int(self.batch) < 1:
            raise ValueError(f"batch must be at least 1, got {self.batch}")
        if float(self.weight_decay) < 0:
            raise ValueError(f"weight_decay must not be negative, got {self.weight_decay}")
        if int(self.patience) < 0:
            raise ValueError(f"patience must not be negative, got {self.patience}")
        if float(self.min_delta) < 0:
            raise ValueError(f"min_delta must not be negative, got {self.min_delta}")
        if not 0.0 <= float(self.validation_fraction) < 1.0:
            raise ValueError(f"validation_fraction must be in [0, 1), got {self.validation_fraction}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------------------------- the split
def _row_set(A: np.ndarray) -> set[bytes]:
    return {row.tobytes() for row in np.ascontiguousarray(A, dtype=float)}


def _small_data_split(m: ZooModel, dataset: str, recipe: Recipe, offline: bool | None) -> dict[str, Any]:
    """Fit rows, validation rows and the untouched test rows of ``dataset`` for this model and recipe.

    The test split is read here and never fitted on. ``replay_mask`` is honoured on the train split, so a run the
    model was not trained on is not used to fine-tune it either. Any row shared by the fine-tuning set (or the
    validation slice) and the test split is a hard error: a leaky split cannot produce a number worth reporting."""
    try:
        train = datasets.load(dataset, split="train", offline=offline)
        test = datasets.load(dataset, split="test", offline=offline)
    except KeyError as e:
        raise ZooError(f"{dataset} needs a 'train' and a 'test' split to measure a fine-tune: {e}") from e
    keep = np.asarray(m.replay_mask(train), bool)
    X, Y = train.xy(m.input_names, m.reference_outputs)
    X, Y = np.ascontiguousarray(X[keep], dtype=float), np.ascontiguousarray(Y[keep], dtype=float)
    Xt, Yt = test.xy(m.input_names, m.reference_outputs)
    Xt, Yt = np.ascontiguousarray(Xt, dtype=float), np.ascontiguousarray(Yt, dtype=float)
    if len(X) < 2:
        raise ZooError(f"{dataset}/train has {len(X)} usable rows: too few to split into a fine-tuning set and a "
                       "validation slice")

    rng = np.random.default_rng(int(recipe.seed))
    order = rng.permutation(len(X))
    n_fit = min(len(X) - 1, max(1, int(round(float(recipe.fraction) * len(X)))))
    fit_idx, rest = order[:n_fit], order[n_fit:]
    n_val = min(len(rest), max(1, int(round(float(recipe.validation_fraction) * len(rest))))) if rest.size else 0
    val_idx = rest[:n_val]

    held = _row_set(Xt)
    leak = int(sum(row.tobytes() in held for row in np.ascontiguousarray(X[fit_idx])))
    leak += int(sum(row.tobytes() in held for row in np.ascontiguousarray(X[val_idx])))
    if leak:
        raise ZooError(f"{leak} row(s) of the fine-tuning and validation slices of {dataset}/train are also in its "
                       "held-out test split: the split is not leakage-safe, refusing to report a number from it")
    return {"fit": (X[fit_idx], Y[fit_idx]), "val": (X[val_idx], Y[val_idx]) if n_val else (None, None),
            "test": (Xt, Yt),
            "rows": {"train_pool": int(len(X)), "fit": int(len(fit_idx)), "validation": int(n_val),
                     "test": int(len(Xt)), "dropped_by_replay_mask": int((~keep).sum())}}


# ---------------------------------------------------------------------------------------------- one fit
def _trainable_parameters(m: ZooModel, policy: str) -> list:
    """Freeze what the policy says to freeze and return the parameters the optimiser may move."""
    heads = [m.module] if policy == "all" else list(m.readout())
    for p in m.module.parameters():
        p.requires_grad_(False)
    for mod in heads:
        for p in mod.parameters():
            p.requires_grad_(True)
    return [p for p in m.module.parameters() if p.requires_grad]


def _fit(model: ZooModel, data: Mapping[str, Any], recipe: Recipe, policy: str, progress=None):
    Xv, Yv = data["val"]
    return fit_early_stopping(model, *data["fit"], val=(Xv, Yv) if Xv is not None and recipe.patience > 0 else None,
                              epochs=int(recipe.epochs), lr=float(recipe.lr), batch=int(recipe.batch),
                              weight_decay=float(recipe.weight_decay), seed=int(recipe.seed),
                              patience=int(recipe.patience), min_delta=float(recipe.min_delta),
                              params=_trainable_parameters(model, policy), progress=progress)


def _scored(model: ZooModel, offline: bool | None = None) -> dict[str, float]:
    """The metrics the benchmark is decided on: the model's own held-out test split."""
    return {k: float(v) for k, v in model.evaluate_splits(("test",), offline=offline).items()}


def _targets(m: ZooModel, targets: Mapping[str, float] | None) -> tuple[dict[str, float], str]:
    defined = {k: float(v) for k, v in (m.spec.get("acceptance") or {}).items() if k.startswith("test/")}
    if targets is None:
        if not defined:
            raise ZooError(f"{m.name} states no acceptance limit on its test split (manifest.json 'acceptance'); pass "
                           f"targets={{'test/<metric>': <value>}} to define the error this run must reach")
        return defined, f"the acceptance limits {m.name} is published against (manifest.json)"
    return {str(k): float(v) for k, v in targets.items()}, "the targets passed by the caller"


# ---------------------------------------------------------------------------------------------- the recipe, run
@dataclass
class RecipeResult:
    """One run of the recipe: the three sets of test-split metrics, the target of each, and what met them."""

    model: ZooModel                                   # the fine-tuned copy (``save()`` writes it)
    original: str
    dataset: str
    recipe: Recipe
    pretrained: dict[str, float]                      # the model as shipped, on the untouched test split
    finetuned: dict[str, float]                       # fine-tuned on ``recipe.fraction`` of the train split
    scratch: dict[str, float] | None                  # same architecture, same rows, random init
    targets: dict[str, float]
    target_source: str
    rows: dict[str, int] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    saved_to: str | None = None

    # ------------------------------------------------------------------ the verdict
    def _met(self, metrics: Mapping[str, float] | None) -> dict[str, bool]:
        if metrics is None:
            return {}
        return {k: bool(metrics.get(k, math.inf) <= t) for k, t in self.targets.items()}

    @property
    def met(self) -> dict[str, bool]:
        """Per target: did the fine-tuned model reach it on the untouched test split?"""
        return self._met(self.finetuned)

    @property
    def meets(self) -> bool:
        """Every defined error reached by the fine-tuned model (the benchmark's own success criterion)."""
        return bool(self.met) and all(self.met.values())

    @property
    def pretrained_met(self) -> dict[str, bool]:
        return self._met(self.pretrained)

    @property
    def scratch_met(self) -> dict[str, bool]:
        return self._met(self.scratch)

    def advantage(self) -> dict[str, float]:
        """``scratch / fine-tuned`` per target: > 1 means the fine-tune is the better model on that metric."""
        if not self.scratch:
            return {}
        return {k: float(self.scratch[k] / self.finetuned[k]) for k in self.targets
                if self.finetuned.get(k) and self.scratch.get(k)}

    def claim(self) -> str:
        """The sentence this run is allowed to write. Raises :class:`FinetuneClaimError` when a target was missed."""
        if not self.meets:
            missed = [f"{k} {self.finetuned.get(k, math.nan):.5g} > {v:.5g}" for k, v in self.targets.items()
                      if not self.met[k]]
            raise FinetuneClaimError(
                f"{self.original} fine-tuned on {100 * self.recipe.fraction:.3g} % of {self.dataset}/train does not "
                f"reach the defined error ({'; '.join(missed)}); no success can be claimed from this run")
        reached = ", ".join(f"{k} {self.finetuned[k]:.4g} <= {v:.4g}" for k, v in self.targets.items())
        already = all(self.pretrained_met.values())
        return (f"{self.original} fine-tuned on {self.rows.get('fit', 0)} rows ({100 * self.recipe.fraction:.3g} % of "
                f"{self.dataset}/train) reaches every defined error on the untouched test split: {reached}"
                + (" (the shipped model already met them; this run is what the fine-tune kept)"
                   if already else " (the shipped model did not meet them on its own)"))

    # ------------------------------------------------------------------ the report
    def table(self) -> str:
        """Markdown table: every target, the three models and whether the defined error was reached."""
        cols = [("pretrained", self.pretrained), ("fine-tuned", self.finetuned), ("from scratch", self.scratch)]
        head = "| Metric | " + " | ".join(
            [f"{k} ({100 * self.recipe.fraction:.3g} % = {self.rows.get('fit', 0)} rows)"
             if k != "pretrained" else "Pretrained (as shipped)" for k, _ in cols]) + " | Target | Fine-tune met |"
        lines = [head, "|---|" + "---|" * (len(cols) + 1),
                 *("| " + " | ".join(row) + " |" for row in self._rows(cols))]
        return "\n".join(lines)

    def _rows(self, cols) -> list[list[str]]:
        out = []
        for k, target in self.targets.items():
            cells = [f"{d[k]:.5g}" if d and k in d else "(not run)" for _, d in cols]
            met = "yes" if self.met[k] else "**no**"
            out.append([f"`{k}`", *cells, f"{target:.5g}", met])
        return out

    def summary(self) -> str:
        """The run in a few lines: the split, the three models, and what may and may not be claimed."""
        pct = 100 * self.recipe.fraction
        head = (f"fine-tune recipe: {self.original} on {self.dataset}, {pct:.3g} % of the train pool "
                f"({self.rows.get('fit', 0)} of {self.rows.get('train_pool', 0)} rows), validation "
                f"{self.rows.get('validation', 0)} rows, test {self.rows.get('test', 0)} rows, seed {self.recipe.seed}")
        lines = [head, f"  targets: {self.target_source}", ""]
        labels = [("pretrained", "as shipped"), ("fine-tuned", "fine-tuned"), ("from scratch", "from scratch")]
        for k, label in labels:
            d = self.pretrained if k == "pretrained" else self.finetuned if k == "fine-tuned" else self.scratch
            if d is None:
                continue
            met = sum(self._met(d)[t] for t in self.targets)
            cells = " ".join(f"{k2.split('/', 1)[-1]} {d[k2]:.4g}" for k2 in self.targets if k2 in d)
            lines.append(f"  {label:13s} {cells}   [{met}/{len(self.targets)} targets met]")
        lines.append("")
        if self.meets:
            lines.append("  RESULT: the defined error is reached by the fine-tuned model.")
            lines.append("  " + self.claim())
        else:
            missed = [k for k, ok in self.met.items() if not ok]
            lines.append(f"  RESULT: the defined error is NOT reached ({', '.join(missed)}); "
                         "no success may be claimed from this run.")
        if self.scratch and self.advantage():
            adv = self.advantage()
            worst = min(adv, key=adv.get)
            lines.append(f"  pretraining buys {min(adv.values()):.2f}x to {max(adv.values()):.1f}x less error than "
                         f"training from scratch on the same rows (smallest on {worst})")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """What a model card records: the recipe, the rows, the three measurements and the verdict."""
        return {"dataset": self.dataset, "recipe": self.recipe.to_dict(), "rows": self.rows,
                "targets": self.targets, "target_source": self.target_source,
                "pretrained": self.pretrained, "finetuned": self.finetuned, "scratch": self.scratch,
                "met": self.met, "meets": self.meets, "history": self.history}

    def save(self, directory: str | Path) -> Path:
        """Write the fine-tuned model (``pp.zoo.load_dir``) plus ``recipe.json`` with these numbers.

        The save is not refused when a target was missed: an honest artifact whose card says so is still useful, and
        what is refused is the *claim* (:meth:`claim`), not the file."""
        d = self.model.save(directory)
        (Path(d) / "recipe.json").write_text(json.dumps(_jsonable(self.to_dict()), indent=1))
        self.saved_to = str(d)
        return d


def _jsonable(o):
    if isinstance(o, Mapping):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def finetune_recipe(name: str | ZooModel, dataset: str | None = None, *, recipe: Recipe | None = None,
                    targets: Mapping[str, float] | None = None, scratch: bool = True,
                    offline: bool | None = None, progress=None) -> RecipeResult:
    """Fine-tune a shipped zoo model on ``recipe.fraction`` of its data and measure it on the untouched test split.

    ``name``: a zoo model name or a loaded :class:`ZooModel`. ``dataset``: whose ``train``/``test`` splits to use
    (default: the model's own). ``recipe``: the fine-tune (:class:`Recipe`; 5 % of the rows, readout only, lr 3e-4,
    300 epochs, early stopping on 20 % of the remaining rows at patience 30). ``targets``: ``{"test/<metric>": value}``
    the fine-tuned model must reach (default: the model's own acceptance limits). ``scratch``: also train the same
    architecture from scratch on the same rows, which is what makes a claim about pretraining meaningful.

    Returns a :class:`RecipeResult`: the fine-tuned model, the three sets of test-split metrics, and
    :meth:`RecipeResult.claim`, which raises :class:`FinetuneClaimError` when the defined error was not reached.

    Design-space (LPM) models are refused here: their data is a set of designs with their own point clouds, and
    :func:`pp.zoo.finetune` is the entry point for them."""
    from . import load as _load  # the package's own loader, so a name is resolved once
    m = name if isinstance(name, ZooModel) else _load(name, offline=offline)
    if getattr(m, "field_model", False):
        raise ZooError(f"{m.name} is a design-space (field) model: its data is a set of designs, not a table of rows. "
                       "Use pp.zoo.finetune(name, designs, freeze_geometry=...) for it")
    recipe = recipe or Recipe()
    dataset = dataset or m.card.data_lineage["dataset"]
    target_map, target_source = _targets(m, targets)
    data = _small_data_split(m, dataset, recipe, offline)

    pretrained = _scored(m, offline)
    fitted = copy_model(m)
    h_ft = _fit(fitted, data, recipe, recipe.trainable, progress=progress)
    finetuned = _scored(fitted, offline)
    h_sc = None
    scratch_metrics = None
    if scratch:
        import torch
        torch.manual_seed(int(recipe.seed))           # the from-scratch initialisation is seeded too
        fresh = copy_model(m)
        fresh.module = fresh._build(fresh.config)
        h_sc = _fit(fresh, data, recipe, "all")
        scratch_metrics = _scored(fresh, offline)

    # the card of the copy describes what it now is: a fine-tune of this base on these rows, with these numbers
    tag = hashlib.sha256(np.ascontiguousarray(data["fit"][0]).tobytes()
                         + np.ascontiguousarray(data["fit"][1]).tobytes()).hexdigest()[:10]
    c = fitted.card
    c.version = f"{m.card.version}+recipe.{tag}"
    c.name = f"{m.name}-finetuned"
    c.validation_metrics = {k: float(v) for k, v in fitted.evaluate_splits(fitted.eval_splits, offline=offline).items()}
    c.data_lineage = {**c.data_lineage, "finetuned_from": f"{m.name} v{m.card.version}",
                      "finetune_data_sha256_10": tag, "finetune_recipe": {
                          "recipe": recipe.to_dict(), "rows": data["rows"], "targets": target_map,
                          "target_source": target_source, "pretrained": pretrained, "finetuned": finetuned,
                          "scratch": scratch_metrics}}
    c.trust_report, c.trust_override = {}, {}
    fitted.finetuned_from = m.name

    return RecipeResult(fitted, m.name, dataset, recipe, pretrained, finetuned, scratch_metrics, target_map,
                        target_source, data["rows"],
                        {"finetuned": h_ft.to_dict(), "scratch": h_sc.to_dict() if h_sc else None})
