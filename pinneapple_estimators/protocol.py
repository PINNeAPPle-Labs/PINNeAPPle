"""One estimator contract, whatever is underneath it (#1950).

The library trains neural surrogates with autograd and everything else needs to sit beside them: a gradient-boosted
thermal model, a classical response surface, a calibrated Gaussian process. Those do not share a training loop, a
loss or a backward pass, and a contract that assumed one of them would exclude the others. So this module fixes only
what a caller needs to treat any of them the same way -- fit, predict, save, load, and an honest statement of what the
estimator can and cannot do -- and leaves the training entirely to the backend.

    from pinneapple_estimators import EstimatorRegistry, describe
    est = EstimatorRegistry.create("hgb", max_depth=3).fit(X, y)      # no torch, no autograd
    est.predict(X_new)                                                # (n, n_outputs) in physical units
    est.save("thermal.hgb")                                           # one directory, one manifest
    back = EstimatorRegistry.load("thermal.hgb")
    print(describe(back))                                             # kind, units, seed, capabilities

Three rules the contract is built on, each of them a thing that goes wrong when it is missing:

**Capabilities are declared, not discovered by trying.** :class:`EstimatorCapabilities` says up front whether the
estimator is differentiable (can sit inside a gradient-based design loop), multi-output, uncertainty-bearing,
categorical-aware, incrementally trainable and batch-predicting. A caller that needs a gradient asks and gets a
``False``, rather than an attribute error three frames down.

**The metadata travels with the artifact.** :class:`EstimatorMetadata` records the target names, the feature names,
the units of both, the seed and the version. A saved model whose metadata is lost is a matrix of numbers, and a
prediction from it has no unit. :func:`save` writes the manifest next to the weights and :func:`load` refuses a
directory without one.

**An estimator is not approved by loading.** Everything here says what the model *is*. Whether it may be used is a
review question (:mod:`pinneapple_data.review`) and a verification question
(:mod:`pinneapple_veriphysics.tabular_gates`), and neither is answered by this module.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import importlib
import json
import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "EstimatorCapabilities", "EstimatorMetadata", "Estimator", "EstimatorRegistry",
    "EstimatorCompatibilityError", "check_estimator", "describe", "save", "load", "PROTOCOL_VERSION",
]

PROTOCOL_VERSION = 1
MANIFEST_NAME = "estimator.json"
STATE_NAME = "state.pkl"


class EstimatorCompatibilityError(AssertionError):
    """An estimator claims to satisfy the protocol and does not. Raised by :func:`check_estimator`."""


# ── what the estimator can do ───────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class EstimatorCapabilities:
    """What a caller may rely on, stated by the estimator itself.

    ``differentiable`` means ``predict`` is a differentiable function of its inputs -- the condition for putting the
    estimator inside a design loop that backpropagates into the design. A gradient booster answers ``False`` and a
    network answers ``True``, and neither answer is a defect.
    """

    differentiable: bool = False
    multi_output: bool = False
    uncertainty: bool = False
    categorical: bool = False
    incremental: bool = False
    batch_predict: bool = True

    def to_dict(self) -> dict[str, bool]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class EstimatorMetadata:
    """The provenance of a fitted model: what it predicts, on what, in which units, from which seed."""

    kind: str
    target_names: tuple[str, ...] = ()
    feature_names: tuple[str, ...] = ()
    feature_units: Mapping[str, str] = field(default_factory=dict)
    target_units: Mapping[str, str] = field(default_factory=dict)
    seed: int | None = None
    version: str = "1"
    protocol_version: int = PROTOCOL_VERSION
    trained_at: str = ""
    notes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("EstimatorMetadata.kind is required: it is what a manifest is looked up by")
        if len(self.target_names) and len(self.target_units) and \
                set(self.target_units) - set(self.target_names):
            raise ValueError(f"units declared for targets that do not exist: "
                             f"{sorted(set(self.target_units) - set(self.target_names))}")
        if self.feature_units and self.feature_names and set(self.feature_units) - set(self.feature_names):
            raise ValueError(f"units declared for features that do not exist: "
                             f"{sorted(set(self.feature_units) - set(self.feature_names))}")

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["target_names"] = list(self.target_names)
        d["feature_names"] = list(self.feature_names)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EstimatorMetadata:
        known = {f.name for f in dataclasses.fields(cls)}
        payload = {k: v for k, v in d.items() if k in known}
        payload["target_names"] = tuple(payload.get("target_names") or ())
        payload["feature_names"] = tuple(payload.get("feature_names") or ())
        return cls(**payload)


# ── the protocol ────────────────────────────────────────────────────────────────────────────────────────────
@runtime_checkable
class Estimator(Protocol):
    """The four methods and two properties that make a model interchangeable with any other.

    ``fit`` returns ``self`` so a construction and its training read as one expression, which is the only ergonomic
    rule here that is not about correctness. ``predict`` returns an ``(n_samples, n_outputs)`` array in physical
    units even when there is one output: a shape that changes with the number of targets is a bug waiting for the
    second target.
    """

    @property
    def capabilities(self) -> EstimatorCapabilities: ...

    @property
    def metadata(self) -> EstimatorMetadata: ...

    def fit(self, X: Any, y: Any, **kwargs: Any) -> Estimator: ...

    def predict(self, X: Any) -> np.ndarray: ...

    def save(self, path: str | Path) -> Path: ...


# ── the registry ────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class _Entry:
    name: str
    factory: Callable[..., Estimator]
    capabilities: EstimatorCapabilities
    requires: tuple[str, ...]
    summary: str
    takes_arguments: bool = False          # a generic adapter ("sklearn", "torch") cannot be built with no input


class EstimatorRegistry:
    """Name -> constructor, so a caller can pick a family from configuration without importing it.

    A registration carries the module that has to be importable for it to work. :meth:`create` raises a sentence
    that names the package and the extra to install, instead of the ``ModuleNotFoundError`` from three frames down
    that a lazy import would otherwise give.
    """

    _entries: dict[str, _Entry] = {}

    @classmethod
    def register(cls, name: str, factory: Callable[..., Estimator], *,
                 capabilities: EstimatorCapabilities | None = None,
                 requires: Sequence[str] = (), summary: str = "",
                 takes_arguments: bool = False) -> None:
        if name in cls._entries:
            raise ValueError(f"'{name}' is already registered")
        cls._entries[name] = _Entry(name, factory, capabilities or EstimatorCapabilities(), tuple(requires), summary,
                                    bool(takes_arguments))

    @classmethod
    def names(cls) -> list[str]:
        return sorted(cls._entries)

    @classmethod
    def available(cls) -> list[str]:
        """The registered families whose dependency is importable here."""
        return [n for n, e in sorted(cls._entries.items()) if _importable(e.requires)]

    @classmethod
    def constructible(cls) -> list[str]:
        """The registered names that ``create(name)`` can build with no arguments -- the interchangeable families.

        ``sklearn`` and ``torch`` are adapters: they need the object they wrap, so a caller that iterates families
        should iterate this list and not :meth:`names`.
        """
        return [n for n, e in sorted(cls._entries.items())
                if not e.takes_arguments and _importable(e.requires)]

    @classmethod
    def capabilities(cls, name: str) -> EstimatorCapabilities:
        return cls._entry(name).capabilities

    @classmethod
    def describe(cls) -> dict[str, dict[str, Any]]:
        return {n: {"capabilities": e.capabilities.to_dict(), "requires": list(e.requires),
                    "summary": e.summary, "available": _importable(e.requires),
                    "takes_arguments": e.takes_arguments}
                for n, e in sorted(cls._entries.items())}

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> Estimator:
        entry = cls._entry(name)
        missing = [m for m in entry.requires if not _importable([m])]
        if missing:
            extra = {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost",
                     "sklearn": "sklearn"}.get(missing[0], missing[0])
            raise ImportError(
                f"the '{name}' estimator needs {missing[0]}, which is not installed. "
                f"Install it with `pip install pinneapple[ml]` (or `pip install {extra}`), or use one of "
                f"{cls.available()} which work with what is installed.")
        return entry.factory(**kwargs)

    @classmethod
    def _entry(cls, name: str) -> _Entry:
        try:
            return cls._entries[name]
        except KeyError:
            raise ValueError(f"unknown estimator '{name}'; registered: {', '.join(cls.names()) or 'none'}") from None


def _importable(modules: Sequence[str]) -> bool:
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:
            return False
    return True


# ── the compatibility tests ────────────────────────────────────────────────────────────────────────────────
def check_estimator(estimator: Any, X: Any = None, y: Any = None) -> list[str]:
    """Run the protocol against one estimator and return the failures (empty when it conforms).

    This is the test a new adapter has to pass, and it is deliberately about the contract rather than about accuracy:
    shape stability, ``fit`` returning self, ``predict`` before ``fit`` refusing, a save/load round trip that
    reproduces the predictions, and a capabilities/metadata pair that is not a plain dict.
    """
    problems: list[str] = []
    for name in ("capabilities", "metadata", "fit", "predict", "save"):
        if not hasattr(estimator, name):
            problems.append(f"missing '{name}'")
    if problems:
        return problems

    if not isinstance(estimator.capabilities, EstimatorCapabilities):
        problems.append(f"capabilities is {type(estimator.capabilities).__name__}, not EstimatorCapabilities")
    if not isinstance(estimator.metadata, EstimatorMetadata):
        problems.append(f"metadata is {type(estimator.metadata).__name__}, not EstimatorMetadata")

    X = np.zeros((4, 2)) if X is None else np.asarray(X, dtype=np.float64)
    y = np.zeros((4, 1)) if y is None else np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    try:
        estimator.predict(X)
    except RuntimeError:
        pass                                     # unfitted: the right answer
    except Exception as exc:                     # noqa: BLE001 - the point is to report it
        problems.append(f"predict before fit raised {type(exc).__name__} instead of RuntimeError: {exc}")
    else:
        problems.append("predict on an unfitted estimator returned a number instead of raising")

    fitted = estimator.fit(X, y)
    if fitted is not estimator:
        problems.append("fit did not return self")

    out = np.asarray(estimator.predict(X))
    if out.ndim != 2:
        problems.append(f"predict returned a {out.ndim}-d array; the contract is (n_samples, n_outputs)")
    else:
        if out.shape[0] != X.shape[0]:
            problems.append(f"predict returned {out.shape[0]} rows for {X.shape[0]} inputs")
        expected = y.shape[1]
        if estimator.capabilities.multi_output and out.shape[1] != expected:
            problems.append(f"predict returned {out.shape[1]} outputs for {expected} targets")
        if not estimator.capabilities.multi_output and out.shape[1] != 1:
            problems.append(f"a single-output estimator returned {out.shape[1]} columns")

    if not _importable([]) or True:              # always, kept readable
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            try:
                path = estimator.save(Path(tmp) / "model")
                reloaded = type(estimator).load(path)
            except Exception as exc:             # noqa: BLE001
                problems.append(f"save/load raised {type(exc).__name__}: {exc}")
            else:
                again = np.asarray(reloaded.predict(X))
                if again.shape != out.shape or not np.allclose(again, out, equal_nan=True):
                    problems.append("a save/load round trip changed the predictions")
                if reloaded.metadata.target_names != estimator.metadata.target_names:
                    problems.append("a save/load round trip lost the target names")
    return problems


# ── saving one estimator ───────────────────────────────────────────────────────────────────────────────────
def save(estimator: Any, path: str | Path) -> Path:
    """Write ``estimator.json`` and ``state.pkl`` into one directory and return it.

    The pickle is the backend's own object, produced with the same interpreter family it will be read by. The
    manifest is JSON so that a pipeline can read what a model is -- names, units, seed, capabilities -- without
    unpickling it, which is the only safe way to inspect an artifact that arrived from somewhere else.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = estimator.metadata
    if not metadata.trained_at:
        metadata = dataclasses.replace(metadata, trained_at=_now())
    with open(directory / STATE_NAME, "wb") as handle:
        pickle.dump(estimator, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = {"manifest_version": 1, "metadata": metadata.to_dict(),
                "capabilities": estimator.capabilities.to_dict(), "state": STATE_NAME}
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return directory


def load(path: str | Path) -> Any:
    """Read back what :func:`save` wrote, refusing a directory that has weights but no manifest."""
    directory = Path(path)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{directory} has no {MANIFEST_NAME}: an estimator without its manifest has no units and no target "
            "names, so a prediction from it cannot be reported.")
    with open(directory / STATE_NAME, "rb") as handle:
        return pickle.load(handle)


def describe(estimator: Any) -> str:
    """One paragraph a person reads before trusting the numbers."""
    meta, caps = estimator.metadata, estimator.capabilities
    lines = [f"{meta.kind} v{meta.version} (protocol v{meta.protocol_version})"]
    if meta.target_names:
        targets = ", ".join(f"{n}" + (f" [{meta.target_units[n]}]" if n in meta.target_units else "")
                            for n in meta.target_names)
        lines.append(f"  predicts: {targets}")
    if meta.feature_names:
        lines.append(f"  from {len(meta.feature_names)} features: {', '.join(meta.feature_names[:8])}"
                     + (" ..." if len(meta.feature_names) > 8 else ""))
    lines.append(f"  seed {meta.seed}" + (f", trained {meta.trained_at}" if meta.trained_at else ""))
    on = [k for k, v in caps.to_dict().items() if v]
    off = [k for k, v in caps.to_dict().items() if not v]
    lines.append(f"  can: {', '.join(on) or 'nothing beyond fit and predict'}")
    lines.append(f"  cannot: {', '.join(off) or 'nothing it declares'}")
    lines.append("  not a verification: see pinneapple_veriphysics.tabular_gates and pinneapple_data.review")
    return "\n".join(lines)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
