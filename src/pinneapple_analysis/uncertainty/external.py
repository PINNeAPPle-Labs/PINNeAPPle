"""Uncertainty for a model trained elsewhere: any ``torch.nn.Module`` or plain callable, no PINNeAPPle artefacts.

The rest of this package assumes a model it can reach: the wrappers take an ``nn.Module``, the heads read a
``(mean, std)`` contract, and the framework records what it was fitted on. A surrogate trained in someone else's
repository -- a ``state_dict`` loaded into a module, a servable ONNX graph behind a function, a NumPy model -- has
none of that, and the question "how wide is this prediction" is the same question.

:class:`ExternalModel` is the whole adapter: it puts such a model behind the one contract the heads already use,
``X -> prediction``, and adds nothing else -- the model is called as it is, its output is read as the caller declares
it (:class:`OutputSpec`), and its stochastic passes are the passes it makes on its own. :class:`ExternalUQ` composes
it with :class:`~pinneapple_analysis.uncertainty.framework.UQFramework`, so ``predict`` returns the same
:class:`~pinneapple_analysis.uncertainty.framework.UQPrediction`, ``assess`` the same
:class:`~pinneapple_analysis.uncertainty.framework.UQAssessment` with measured coverage, calibration, cost and
verdict, and ``to_dict`` the same record.

    import torch, pp
    net = ...                                        # trained elsewhere; nothing but the module and its inputs
    uq = pp.uq.external_uq(net, method="mc_dropout")  # no calibration split needed
    out = uq.predict(X_new)                           # out.value, out.std, out.lower, out.upper, out.note
    uq = pp.uq.external_uq(net, method="conformal", X_cal=X_cal, y_cal=y_cal, level=0.9)
    report = uq.assess(X_test, y_test)                # coverage measured on cases the quantile never saw
    report.coverage["empirical_case"], report.verdict["approved"]

What is needed, and what is refused
-----------------------------------
Four methods can be fitted on a model this package did not train, and each one names the ingredient it is missing
instead of returning a number that looks calibrated (:class:`MissingIngredient`):

``"mc_dropout"`` -- *nothing but the model*. The passes are the model's own: with its Dropout layers in train mode
    the width is the dropout spread; with them in ``eval()`` every pass is identical and the width is exactly zero,
    which the prediction states as a fact (``note``) rather than dressing up. A model with no Dropout layer at all is
    refused, because no setting of it could ever produce a width. Unlike the library's
    :class:`~pinneapple_analysis.uncertainty.mc_dropout.MCDropoutWrapper`, nothing is injected into an external model:
    dropout added to a network trained without it measures a network nobody trained, and the width would belong to
    that one.

``"ensemble"`` -- *a second independently trained model* (``members=[...]``). One model has no spread, and a width
    computed from a single member would be zero by construction.

``"conformal"`` -- *held-out residuals* (``X_cal=`` and ``y_cal=``). The quantile is an order statistic of residuals
    on data the model was not trained on; the model alone cannot supply it.

``"aleatoric"`` -- *a variance head* (a model whose forward returns ``(mean, variance)``, ``log_space=`` saying
    whether it is a log-variance).

Anything else the framework offers needs the model's own artefacts (the residual function, the group labels, the last
layer of the Laplace posterior, a GP object), and this adapter says so instead of pretending to fit it.

What this does not claim
------------------------
An external model's width is a measurement, not a guarantee: the framework's ``assess`` on a held-out split is what
turns it into an interval you may quote, and it is measured there, on those cases. Conformal is the exception and only
where ``fitted["conformal"]["guarantee"]`` is true and the evaluation cases are exchangeable with the calibration ones.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from pinneapple_analysis.uncertainty.framework import UQAssessment, UQFramework, UQPrediction
from pinneapple_analysis.uncertainty.heads import MeanStdHead, _as_input
from pinneapple_analysis.uncertainty.prediction import GuardedPredictor

__all__ = [
    "EXTERNAL_METHODS",
    "ExternalModel",
    "ExternalUQ",
    "MissingIngredient",
    "OutputSpec",
    "external_uq",
]

#: The methods this adapter can fit on a model it did not train. ``"mc_dropout"`` needs the model alone, ``"ensemble"``
#: several of them, ``"conformal"`` a held-out split, ``"aleatoric"`` a variance head.
EXTERNAL_METHODS = ("mc_dropout", "ensemble", "conformal", "aleatoric")

#: For the methods of :data:`~pinneapple_analysis.uncertainty.framework.METHODS` this adapter does not fit: what they
#: need from the model, and where to fit them instead (the framework takes them directly).
_ELSEWHERE: dict[str, tuple[str, str]] = {
    "gp": ("a Gaussian process reporting its own posterior width",
           "UQFramework.fit(method='gp', gp=your_gp, ...) takes any object with predict(X, return_std=True)"),
    "laplace": ("the network's own last layer, as a torch module",
                "UQFramework.fit(method='laplace', model=the_module, X_cal=..., y_cal=...) fits the posterior"),
    "residual": ("the model's PDE residual",
                 "UQFramework.fit(method='residual', model=..., residual_fn=..., X_cal=..., y_cal=...)"),
    "conformal_groups": ("one group label per case",
                         "UQFramework.fit(method='conformal_groups', model=..., group_fn=..., X_cal=..., y_cal=...)"),
}

_KINDS = ("auto", "tensor", "tuple", "mapping", "attribute")


class MissingIngredient(RuntimeError):
    """A method was asked for without what it needs to be that method.

    The message names the ingredient and where it comes from, so the caller can either supply it or choose a method
    the model and the data do support. ``method``, ``missing`` and ``hint`` carry the same three parts for a caller
    that wants to decide programmatically rather than read the message.
    """

    def __init__(self, method: str, missing: str, hint: str = "") -> None:
        self.method, self.missing, self.hint = str(method), str(missing), str(hint)
        super().__init__(f"method {self.method!r} needs {self.missing}" + (f": {self.hint}" if self.hint else ""))


# =============================================================================================== output reading
def _array(a: Any, name: str = "model") -> np.ndarray:
    """Float64 NumPy copy of a tensor, array or ``ModelOutput``-like object; a non-finite value is an error, named."""
    if hasattr(a, "y") and not isinstance(a, (np.ndarray, list, tuple)):
        a = a.y
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    arr = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: the model returned a non-finite value; a width computed from NaN is not a width")
    return arr


@dataclass(frozen=True)
class OutputSpec:
    """How to read the prediction out of what a model's forward returns.

    ``kind`` says where the prediction is: the returned object itself (``"tensor"``), the first element of a tuple
    (``"tuple"``), a key of a mapping (``"mapping"``), an attribute (``"attribute"``, the ``ModelOutput.y`` convention
    of this repository), or ``"auto"`` -- the default -- which picks among them from the object itself. ``key`` is the
    mapping key or attribute name the prediction lives under (``"y"`` by default); ``second`` is the key of the second
    column of a heteroscedastic output, and ``log_space`` whether that column is a log-variance (the
    :class:`~pinneapple_analysis.uncertainty.aleatoric.AleatoricHead` convention) or a variance. ``transform`` is
    applied last, for a model whose prediction is one column of a wider output (``lambda a: a[..., 0]``).

    The description is optional: with nothing declared, a plain tensor output, a ``ModelOutput``-style object and a
    ``(prediction, ...)`` tuple all read correctly. It says *where* the prediction is, not what it means: the channels,
    units and physical bounds of an external model are what ``pinneapple_veriphysics.ModelSchema`` declares, and the
    two describe different halves of the same contract.
    """

    kind: str = "auto"
    key: str = "y"
    second: str = "log_variance"
    log_space: bool = True
    transform: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"output kind must be one of {list(_KINDS)}; got {self.kind!r}")

    def extract(self, out: Any, name: str = "model") -> Any:
        """The prediction in ``out``, read by this description."""
        kind = self.kind
        if kind == "auto":
            if isinstance(out, (tuple, list)):
                kind = "tuple"
            elif isinstance(out, Mapping):
                kind = "mapping"
            elif isinstance(out, np.ndarray) or hasattr(out, "detach"):
                kind = "tensor"
            else:
                kind = "attribute"
        if kind == "tensor":
            value = out
        elif kind == "tuple":
            if not isinstance(out, (tuple, list)) or not len(out):
                raise ValueError(f"{name}: the output kind 'tuple' needs a non-empty tuple; got "
                                 f"{type(out).__name__}")
            value = out[0]
        elif kind == "mapping":
            if not isinstance(out, Mapping) or self.key not in out:
                keys = list(out)[:6] if isinstance(out, Mapping) else type(out).__name__
                raise ValueError(f"{name}: the output kind 'mapping' needs a mapping with a {self.key!r} key; got "
                                 f"{keys}")
            value = out[self.key]
        else:
            if not hasattr(out, self.key):
                raise ValueError(f"{name}: the output kind 'attribute' needs an object with a {self.key!r} "
                                 f"attribute; got {type(out).__name__}")
            value = getattr(out, self.key)
        return value if self.transform is None else self.transform(value)

    def parts(self, out: Any, name: str = "model") -> tuple[np.ndarray, np.ndarray]:
        """The two columns of a heteroscedastic output: the prediction and its variance (or log-variance)."""
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            return _array(out[0], name), _array(out[1], name)
        if isinstance(out, Mapping) and self.key in out and self.second in out:
            return _array(out[self.key], name), _array(out[self.second], name)
        if hasattr(out, self.key) and hasattr(out, self.second):
            return _array(getattr(out, self.key), name), _array(getattr(out, self.second), name)
        both = _array(out, name)
        if both.shape and both.shape[-1] == 2:
            return both[..., 0], both[..., 1]
        raise ValueError(f"{name}: method='aleatoric' needs a variance head -- (mean, variance) as a tuple, a mapping, "
                         f"two attributes or a two-column output; got {type(out).__name__} without a second column or "
                         f"declared key {self.second!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "key": self.key, "second": self.second, "log_space": bool(self.log_space),
                "transform": None if self.transform is None else getattr(self.transform, "__name__",
                                                                         type(self.transform).__name__)}


def _output_spec(output: Any) -> OutputSpec:
    """``output`` as an :class:`OutputSpec`: nothing, a spec, or a mapping of its fields (``{"kind": "mapping", ...}``)."""
    if output is None:
        return OutputSpec()
    if isinstance(output, OutputSpec):
        return output
    if isinstance(output, Mapping):
        return OutputSpec(**dict(output))
    raise ValueError(f"output must be an OutputSpec, a mapping of its fields or None; got {type(output).__name__}")


# ================================================================================================ the adapter
@dataclass
class ExternalModel:
    """A model this package did not train, behind the one contract the heads use: ``X -> prediction``.

    ``model`` is any ``torch.nn.Module`` or plain callable that maps a batch to a prediction; nothing about it is
    wrapped, restructured or retrained. A torch module is called in ``eval()`` for a point prediction (its previous
    train/eval state is restored afterwards) and exactly as it is for the stochastic passes, under ``no_grad``. A
    plain callable is called as it is in both cases, with the inputs it was given (NumPy; see :meth:`raw` for tensors).

    ``output`` describes how to read the prediction out of what the model returns (:class:`OutputSpec`); ``name``
    labels it in the records and in the messages, and defaults to the class name. ``declared_stochastic`` says that
    the model samples internally without a Dropout module (a Bayesian layer, a sampler), which is what lets
    ``method="mc_dropout"`` accept a callable whose randomness cannot be inspected -- the passes are measured either
    way, and a model that turns out to be deterministic reports a zero width with the reason.
    """

    model: Any
    output: OutputSpec = field(default_factory=OutputSpec)
    name: str = ""
    declared_stochastic: bool = False

    def __post_init__(self) -> None:
        if not callable(self.model):
            raise ValueError(f"an external model must be callable (a torch.nn.Module or a plain function); got "
                             f"{type(self.model).__name__}")
        self.output = _output_spec(self.output)
        if not self.name:
            self.name = type(self.model).__name__

    # ---------------------------------------------------------------------------------- what the model is
    @property
    def is_module(self) -> bool:
        """Whether the model is a ``torch.nn.Module`` (a torch module can be inspected; a callable cannot)."""
        try:
            import torch
        except ImportError:                       # pragma: no cover - torch is a required dependency
            return False
        return isinstance(self.model, torch.nn.Module)

    def describe(self) -> dict[str, Any]:
        """What this model is, as far as anything can be checked without running it (the record keeps it)."""
        out: dict[str, Any] = {"name": self.name, "kind": "torch.nn.Module" if self.is_module else "callable",
                               "class": type(self.model).__name__, "output": self.output.to_dict(),
                               "declared_stochastic": bool(self.declared_stochastic)}
        if self.is_module:
            import torch
            dropout = [m for m in self.model.modules() if isinstance(m, torch.nn.Dropout)]
            out["parameters"] = int(sum(p.numel() for p in self.model.parameters()))
            out["linear_layers"] = int(sum(1 for m in self.model.modules() if isinstance(m, torch.nn.Linear)))
            out["dropout_layers"] = {"total": len(dropout), "in_train_mode": int(sum(m.training for m in dropout))}
            out["in_train_mode"] = bool(self.model.training)
        return out

    def stochastic_sources(self) -> list[str]:
        """The reasons this model could vary across passes: its Dropout modules, or the caller's declaration."""
        found = []
        if self.declared_stochastic:
            found.append("declared: the model samples internally")
        if self.is_module:
            import torch
            n = sum(1 for m in self.model.modules() if isinstance(m, torch.nn.Dropout))
            if n:
                found.append(f"{n} Dropout module(s)")
        return found

    # ---------------------------------------------------------------------------------------- forward passes
    def _forward(self, X: np.ndarray, *, eval_mode: bool) -> np.ndarray:
        """One pass over ``X``: ``eval_mode`` puts a module in eval (and restores its flag), never the callable."""
        if self.is_module:
            import torch
            dtype = next((p.dtype for p in self.model.parameters()), torch.float32)
            device = next((p.device for p in self.model.parameters()), torch.device("cpu"))
            tensor = torch.as_tensor(np.asarray(X, dtype=float), dtype=dtype, device=device)
            was_training = self.model.training
            try:
                if eval_mode:
                    self.model.eval()
                with torch.no_grad():
                    out = self.model(tensor)
            finally:
                self.model.train(was_training)
            return _array(self.output.extract(out, self.name), self.name)
        return _array(self.output.extract(self.model(np.asarray(X, dtype=float)), self.name), self.name)

    def _checked(self, arr: np.ndarray, n_cases: int) -> np.ndarray:
        """``arr`` when its leading axis is the case axis, as the heads require; a named error when it is not."""
        if arr.ndim == 0 or arr.shape[0] != n_cases:
            raise ValueError(f"{self.name}: the model returned shape {arr.shape} for {n_cases} inputs; the leading "
                             f"axis must be the case (declare a transform= in OutputSpec if the output is not)")
        return arr

    def raw(self, X: Any, *, tensor: bool = False) -> Any:
        """The model's output object itself, for an output this adapter does not read (a dict of fields, a tuple)."""
        if not self.is_module:
            return self.model(X if tensor else np.asarray(X, dtype=float))
        import torch
        dtype = next((p.dtype for p in self.model.parameters()), torch.float32)
        device = next((p.device for p in self.model.parameters()), torch.device("cpu"))
        was_training = self.model.training
        try:
            self.model.eval()
            with torch.no_grad():
                return self.model(torch.as_tensor(np.asarray(X, dtype=float), dtype=dtype, device=device))
        finally:
            self.model.train(was_training)

    def predict(self, X: Any) -> np.ndarray:
        """The point prediction of ``X``: one pass, eval for a module, no grad, case axis first."""
        Xa = _as_input(X)
        return self._checked(self._forward(Xa, eval_mode=True), len(Xa))

    __call__ = predict

    def samples(self, X: Any, n_samples: int = 100) -> np.ndarray:
        """``n_samples`` passes of the model exactly as its owner configured it: ``(n_samples, cases, ...)``.

        Nothing is switched: a model whose Dropout layers are in train mode varies, one in ``eval()`` does not.
        """
        if int(n_samples) < 2:
            raise ValueError(f"n_samples must be >= 2 to estimate a width; got {n_samples}")
        Xa = _as_input(X)
        return np.stack([self._checked(self._forward(Xa, eval_mode=False), len(Xa)) for _ in range(int(n_samples))])

    def parts(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """``(mean, variance column)`` of a heteroscedastic model, read by :attr:`output`."""
        Xa = _as_input(X)
        out = self.raw(Xa)
        mean, second = self.output.parts(out, self.name)
        return self._checked(mean, len(Xa)), second

    def __repr__(self) -> str:  # pragma: no cover
        return f"ExternalModel({self.name!r}, kind={'module' if self.is_module else 'callable'})"


# ===================================================================================================== heads
@dataclass
class _SampledHead(MeanStdHead):
    """MC dropout over an external model: the spread of the passes the model makes on its own.

    The library's :class:`~pinneapple_analysis.uncertainty.mc_dropout.MCDropoutWrapper` injects dropout into the hidden
    activations of every ``nn.Linear`` and switches the model's own Dropout modules to train mode; that is the right
    thing for a network trained here with that convention. An external model is not restructured -- injecting dropout
    into a network trained without it would report the width of a different network -- so the passes are taken as the
    model is configured, and a model in ``eval()`` reports a width of exactly zero with the reason
    (:func:`ExternalUQ.predict`'s ``note``) instead of a number that looks like an estimate.

    The assessment counts this head per evaluation (``unit`` in the cost record), not per forward pass: the framework
    counts model calls through a torch hook, and a model behind a callable has none to hook.
    """

    model: Any
    n_samples: int = 100
    level: float = 0.9
    seed: int | None = None
    name: str = "mc dropout (external)"

    def __post_init__(self) -> None:
        if int(self.n_samples) < 2:
            raise ValueError(f"n_samples must be >= 2 to estimate a width; got {self.n_samples}")

    def _passes(self, X: Any) -> np.ndarray:
        if self.seed is None:
            return self.model.samples(X, self.n_samples)
        from pinneapple_analysis.uncertainty.mc_dropout import _sampling_state
        with _sampling_state(None, int(self.seed)):     # the caller's global RNG stream is left as it was
            return self.model.samples(X, self.n_samples)

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        S = self._passes(X)
        return S.mean(axis=0), S.std(axis=0, ddof=1)


# ===================================================================================================== external
@dataclass
class ExternalUQ:
    """A fitted uncertainty method for a model trained elsewhere: the framework's prediction, assessment and record.

    Build it with :meth:`fit`. Everything it answers afterwards is the framework's own:
    :meth:`predict` returns a :class:`~pinneapple_analysis.uncertainty.framework.UQPrediction` (with a ``note`` when
    the measured width is exactly zero and why), :meth:`assess` a
    :class:`~pinneapple_analysis.uncertainty.framework.UQAssessment` with the coverage measured on the split the
    caller holds out, and :meth:`guarded` the head and the fitted applicability domain behind
    :class:`~pinneapple_analysis.uncertainty.prediction.GuardedPredictor`.
    """

    framework: UQFramework
    method: str
    level: float
    models: list[ExternalModel] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, model: Any = None, *, method: str = "mc_dropout", members: Sequence[Any] | None = None,
            output: OutputSpec | Mapping[str, Any] | None = None, X_cal: Any = None, y_cal: Any = None,
            X_ref: Any = None, level: float = 0.9, n_samples: int = 100, seed: int | None = None,
            declared_stochastic: bool = False, **framework_kwargs: Any) -> ExternalUQ:
        """Fit ``method`` on a model this package did not train.

        ``model`` is any ``torch.nn.Module`` or plain callable (a list is read as the members of an ensemble);
        ``method`` is one of :data:`EXTERNAL_METHODS` and each one refuses, with the ingredient named, when what it
        needs is missing (:class:`MissingIngredient`). ``output=`` describes how to read the prediction out of what the
        model returns (:class:`OutputSpec`); it is optional for a plain tensor output. ``X_cal`` / ``y_cal`` are the
        held-out split -- needed by ``"conformal"`` and by anything passed through ``framework_kwargs`` that fits on
        it, not needed by ``"mc_dropout"`` or ``"ensemble"``. ``X_ref`` fits the applicability domain on the model's
        reference inputs, which is what :meth:`guarded` and the framework's out-of-domain flag use.
        ``framework_kwargs`` go to :meth:`UQFramework.fit` (``recalibrate_width=``, ``names=``, ``bounds=``, ...).
        """
        if method not in EXTERNAL_METHODS:
            missing, hint = _ELSEWHERE.get(method, (f"an estimator this adapter fits ({list(EXTERNAL_METHODS)})",
                                                      "fit it with UQFramework.fit(...) directly"))
            raise MissingIngredient(method, missing, hint)
        spec = _output_spec(output)
        adapters: list[ExternalModel] = []
        raw_models: list[Any] = list(members) if members is not None else (
            list(model) if isinstance(model, (list, tuple)) else ([] if model is None else [model]))
        for m in raw_models:
            adapters.append(m if isinstance(m, ExternalModel)
                            else ExternalModel(m, spec, declared_stochastic=declared_stochastic))
        if not adapters:
            raise MissingIngredient(method, "a model", "pass the model (or members=[...] for an ensemble)")
        if len(adapters) > 1 and method != "ensemble":
            raise ValueError(f"method={method!r} fits one model and {len(adapters)} were given: use "
                             f"method='ensemble' for the spread across several, or pass the one the question is "
                             f"about")

        if method == "ensemble":
            if len(adapters) < 2:
                raise MissingIngredient("ensemble", "a second independently trained model",
                                        "pass members=[m1, m2, ...] (or a list as model): the spread of one model "
                                        "around itself is zero by construction and is not a width")
            framework = UQFramework.fit(method="ensemble", members=adapters, X_cal=X_cal, y_cal=y_cal, X_ref=X_ref,
                                        level=level, **framework_kwargs)
        elif method == "conformal":
            if X_cal is None or y_cal is None:
                raise MissingIngredient("conformal", "held-out residuals",
                                        "pass X_cal= and y_cal= from data the model was not trained on: the half-width "
                                        "is an order statistic of calibration residuals and the model cannot supply "
                                        "it by itself")
            framework = UQFramework.fit(model=adapters[0], method="conformal", X_cal=X_cal, y_cal=y_cal,
                                        X_ref=X_ref, level=level, **framework_kwargs)
        elif method == "mc_dropout":
            adapter = adapters[0]
            if not adapter.stochastic_sources():
                raise MissingIngredient(
                    "mc_dropout", "dropout layers in train mode",
                    f"{adapter.name} has no torch.nn.Dropout module to sample and no declared internal sampler, so "
                    f"every pass would be identical and the width exactly zero. Add dropout to the model, or declare "
                    f"declared_stochastic=True if it samples internally; with dropout present but inert (eval) the "
                    f"width is measured as zero and the prediction says why")
            head = _SampledHead(model=adapter, n_samples=n_samples, level=level, seed=seed)
            framework = UQFramework.fit(method="mc_dropout", head=head, X_cal=X_cal, y_cal=y_cal, X_ref=X_ref,
                                        level=level, **framework_kwargs)
        else:                                                    # "aleatoric"
            adapter = adapters[0]
            # the two columns are read (and refused, with what is missing named) by OutputSpec.parts on the first call
            framework = UQFramework.fit(model=_TwoColumns(adapter), method="aleatoric", level=level,
                                        log_space=spec.log_space, X_cal=X_cal, y_cal=y_cal, X_ref=X_ref,
                                        **framework_kwargs)

        diagnostics = {"method": method, "level": float(level), "adapters": [m.describe() for m in adapters],
                       "sampling": ("the model's own passes, taken as it is configured: no dropout is injected and "
                                    "no module is switched" if method == "mc_dropout" else None),
                       "zero_width_reason": None}
        if method == "mc_dropout":
            diagnostics["n_samples"] = int(n_samples)
        if method == "conformal":
            diagnostics["conformal"] = dict(framework.fitted.get("conformal") or {})
        return cls(framework=framework, method=method, level=float(level), models=adapters, diagnostics=diagnostics)

    # ---------------------------------------------------------------------------------------------- prediction
    def predict(self, X: Any, level: float | None = None) -> UQPrediction:
        """The framework's prediction, with a ``note`` naming the reason whenever the width is exactly zero."""
        out = self.framework.predict(X, level)
        reason = self._zero_reason(out)
        self.diagnostics["zero_width_reason"] = reason
        return out if reason is None else replace(out, note=reason)

    def _zero_reason(self, out: UQPrediction) -> str | None:
        """Why this width is exactly zero, measured rather than assumed; ``None`` when it is not zero."""
        if float(np.max(np.abs(np.asarray(out.std, dtype=float)))) > 0.0:
            return None
        names = ", ".join(m.name for m in self.models) or "the model"
        if self.method == "mc_dropout":
            a = self.diagnostics["adapters"][0]
            drop = a.get("dropout_layers")
            if drop is None:
                state = "the model is a plain callable, so its dropout layers cannot be inspected"
            elif not drop["total"]:
                state = "the model has no Dropout module"
            else:
                state = (f"the model has {drop['total']} Dropout module(s), {drop['in_train_mode']} of them in train "
                         f"mode")
            return (f"the width is exactly zero: the {self.diagnostics['n_samples']} passes of {names} are identical, "
                    f"so nothing varied, and {state}. An external model is sampled as it is configured here -- nothing "
                    f"is injected -- so a model in eval() has no dropout to sample. Put the Dropout layers in train "
                    f"mode (model.train(), keeping BatchNorm in eval) to measure epistemic uncertainty. Zero is what "
                    f"was measured; it is not a calibrated width.")
        if self.method == "ensemble":
            return (f"the width is exactly zero: the members ({names}) predict identical values for these cases, so "
                    f"their spread carries no information -- they are the same model, or copies trained from the same "
                    f"initialisation.")
        if self.method == "conformal":
            q = (self.framework.fitted.get("conformal") or {}).get("quantile")
            return (f"the width is exactly zero: the conformal half-width is {q} -- every calibration residual was "
                    f"zero, so the model reproduced the calibration split exactly and there was no error to cover. "
                    f"Calibrate on a split whose residuals are not zero, or the interval carries no information.")
        return ("the width is exactly zero: the model's variance head returned zero everywhere, so the aleatoric part "
                "it reports is none.")

    # ---------------------------------------------------------------------------------------------- assessment
    def assess(self, X_test: Any, y_test: Any, **kwargs: Any) -> UQAssessment:
        """The framework's assessment on a split neither the head nor the calibration saw (coverage, calibration,
        cost, domain gate, verdict); ``kwargs`` go to :meth:`UQFramework.assess`."""
        return self.framework.assess(X_test, y_test, **kwargs)

    def components(self, X: Any, **kwargs: Any) -> dict[str, np.ndarray | None]:
        """The aleatoric / epistemic split, when the model exposes both (see :meth:`UQFramework.components`)."""
        return self.framework.components(X, **kwargs)

    # ------------------------------------------------------------------------------------------------- guarded
    def guarded(self, *, solver: Callable | None = None, on_out_of_domain: str | None = None,
                audit_path: str | None = None, name: str | None = None) -> GuardedPredictor:
        """The fitted head and the domain behind the one guarded ``predict`` contract, which refuses (or asks
        ``solver`` for) the cases outside the envelope."""
        if self.framework.domain is None:
            raise MissingIngredient("guarded", "an applicability envelope",
                                    "fit with X_ref=... (the model's reference inputs): the gate is fitted on them "
                                    "and travels with the predictor")
        return GuardedPredictor(self.framework.head, self.framework.domain, level=self.level, solver=solver,
                                on_out_of_domain=on_out_of_domain, audit_path=audit_path,
                                name=name or getattr(self.framework.head, "name", None))

    # ------------------------------------------------------------------------------------------------- record
    def to_dict(self) -> dict[str, Any]:
        """The framework's record, plus what the adapter is and what it measured about the model."""
        d = self.framework.to_dict()
        d["external"] = {"method": self.method, "level": self.level, "diagnostics": dict(self.diagnostics)}
        return d

    def save(self, path: str) -> str:
        """Write :meth:`to_dict` to ``path`` -- the record, not the weights, which the model loads by its own means."""
        return self.framework.save(path)

    def __repr__(self) -> str:  # pragma: no cover
        return (f"ExternalUQ(method={self.method!r}, level={self.level:g}, "
                f"models=[{', '.join(m.name for m in self.models)}])")


class _TwoColumns:
    """A heteroscedastic model's two columns as one ``(cases, 2)`` array, the shape ``AleatoricMeanStdHead`` reads."""

    def __init__(self, adapter: ExternalModel) -> None:
        self.adapter = adapter

    def __call__(self, X: Any) -> np.ndarray:
        mean, second = self.adapter.parts(X)
        return np.stack([mean, second], axis=-1)


# ==================================================================================================== facade
def external_uq(model: Any = None, *, method: str = "mc_dropout", **kwargs: Any) -> ExternalUQ:
    """``ExternalUQ.fit`` in one call: the uncertainty of a model this package did not train.

    ``model`` is any ``torch.nn.Module`` or plain callable. ``method`` is one of :data:`EXTERNAL_METHODS`; the rest of
    ``kwargs`` goes to :meth:`ExternalUQ.fit` (``members=``, ``output=``, ``X_cal=``, ``y_cal=``, ``X_ref=``,
    ``n_samples=``, ...).

        uq = external_uq(net)                                  # MC dropout, nothing but the model
        uq = external_uq(net, method="conformal", X_cal=Xc, y_cal=yc, level=0.95)
        uq = external_uq(members=[m1, m2, m3], method="ensemble")
    """
    return ExternalUQ.fit(model, method=method, **kwargs)
