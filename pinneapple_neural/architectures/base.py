"""BaseModel and ModelOutput for Pinneapple model family.

This module defines a minimal *contract* that enables the Arena and Trainer to
run heterogeneous model families in a consistent way.

Key idea
--------
Every model can be executed in two ways:
  1) ``forward(x)``: classic PyTorch signature.
  2) ``forward_batch(batch)``: takes a dict batch (PINN / operator / graph / TS).

The default ``forward_batch`` implementation simply picks ``batch['x']`` (or
``batch['x_col']``) and calls ``forward(x)``.

Models that need different inputs (coords+params, graph objects, sequences,
fields, etc.) should override ``forward_batch``.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class ModelOutput:
    y: torch.Tensor
    losses: dict[str, torch.Tensor] | None = None
    extras: dict[str, Any] | None = None


#: The attribute each family's output dataclass keeps its prediction under, in the order they are tried. Most
#: families agree on ``y``; the autoencoders call the prediction ``x_hat`` (what they reconstruct) and the latent
#: predictive model ``predicted``. Reading by name rather than by type keeps one inference door open to all of them --
#: and a reader that only knew ``y`` would claim an autoencoder has no prediction at all.
PREDICTION_ATTRIBUTES: tuple[str, ...] = ("y", "x_hat", "predicted")


def as_tensor(out: Any) -> torch.Tensor:
    """The tensor inside whatever a family's ``forward`` returns.

    Every family declares its own output dataclass (``PINNOutput``, ``OperatorOutput``, ``GraphOutput``, ``ROMOutput``,
    ``ConvOutput``, ``TSOutput``, ``AEOutput``, ...). Most carry the prediction as ``.y``; the autoencoders carry it as
    ``.x_hat`` and the latent predictive model as ``.predicted``. All of those are in
    :data:`PREDICTION_ATTRIBUTES`, which is what makes a single inference door possible."""
    if isinstance(out, torch.Tensor):
        return out
    for attribute in PREDICTION_ATTRIBUTES:
        value = getattr(out, attribute, None)
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
            # a subdomain PINN answers one field per subdomain; the first is what a single-tensor door can carry, and
            # a caller that needs them all reads the dataclass itself
            return value[0]
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(
        f"cannot read a prediction out of {type(out).__name__}: expected a tensor or an object with "
        f"{' / '.join('.' + attribute for attribute in PREDICTION_ATTRIBUTES)}"
    )


class BaseModel(nn.Module):
    """
    Unified base class for all Pinneapple models.
    """
    def _after_state_restore(self, grown: list[str]) -> None:
        """Called by :func:`restore_state` once the tensors are in place; families recover their flags here."""
        recover_fitted_state(self, grown)

    family: str = "generic"
    name: str = "base"

    def __init_subclass__(cls, **kw):
        """Record the arguments of the outermost constructor call, so a checkpoint can rebuild the model (#941)."""
        super().__init_subclass__(**kw)
        init = cls.__dict__.get("__init__")
        if init is None or getattr(init, "_pp_records_args", False):
            return

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            if "_pp_init_args" not in self.__dict__:          # the outermost call: the one the user made
                try:
                    b = inspect.signature(init).bind(self, *args, **kwargs)
                    b.apply_defaults()
                    a = dict(b.arguments)
                    a.pop("self", None)
                    for name, p in inspect.signature(init).parameters.items():
                        if p.kind is inspect.Parameter.VAR_KEYWORD:
                            a.update(a.pop(name, {}) or {})
                        elif p.kind is inspect.Parameter.VAR_POSITIONAL and a.get(name):
                            a = None                          # positional varargs cannot be replayed by name
                            break
                        elif p.kind is inspect.Parameter.VAR_POSITIONAL:
                            a.pop(name, None)
                except TypeError:
                    a = None
                self.__dict__["_pp_init_args"] = a
            init(self, *args, **kwargs)

        __init__._pp_records_args = True
        cls.__init__ = __init__

    def forward(self, *args, **kwargs) -> ModelOutput | torch.Tensor:
        raise NotImplementedError

    def forward_batch(self, batch: dict[str, Any]) -> ModelOutput | torch.Tensor:
        """Default batch execution.

        The Trainer/Arena can provide a dict batch. This default implementation
        mirrors the Trainer's convention:
          - use ``batch['x']`` if present
          - otherwise use ``batch['x_col']`` (PINN collocation)
        and then call ``forward(x)``.
        """
        x = batch.get("x")
        if x is None:
            x = batch.get("x_col")
        if x is None:
            raise KeyError("forward_batch expects batch to include 'x' or 'x_col'.")
        return self.forward(x)

    # ------------------------------------------------------------------
    # Single inference door and the declared signature
    # ------------------------------------------------------------------

    def predict(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """The one way to ask a model for numbers: it calls ``forward`` and unwraps the answer to a tensor.

        This exists because there were four doors -- ``predictor.infer`` (numpy), ``model_provider``'s loaded model
        (numpy), ``PhysicsModel.predict`` (``Prediction(mean, std)``) and ``BaseModel.predict`` (tensor) -- each with
        its own return type, so picking one was a decision the caller made by accident.

        It deliberately does **not** switch off autograd and does **not** force ``eval()``: a PINN calls ``predict``
        inside its own loss (the XPINN interface term), and a door that silently severs the graph or moves the model
        out of training mode turns a training bug into a silent zero gradient. Inference code that wants the speed
        wraps the call in ``torch.no_grad()``, which is where that decision belongs.
        """
        return as_tensor(self.forward(*args, **kwargs))

    @classmethod
    def spec(cls) -> Any:
        """The :class:`~pinneapple_neural.architectures.registry.ModelSpec` this class is registered under."""
        try:
            from .registry import ModelRegistry
            return next((sp for sp in ModelRegistry._REGISTRY.values() if sp.cls is cls), None)
        except Exception:                                     # pragma: no cover - the registry is optional here
            return None

    def input_signature(self) -> dict[str, Any]:
        """What this model accepts in a batch and what it returns -- one shape of answer for every family.

        The values come from the ``ModelSpec`` the family registered (``input_kind``, ``expects``, ``predicts``); what
        this accessor adds is that an **unregistered** model says so instead of silently having no signature, which is
        how eleven families came to have three and a half conventions between them."""
        sp = type(self).spec()
        if sp is None:
            return {"kind": "undeclared", "expects": [], "predicts": [], "supports_physics_loss": False,
                    "registered_as": None, "family": getattr(type(self), "family", ""),
                    "name": getattr(type(self), "name", type(self).__name__)}
        return {"kind": sp.input_kind, "expects": list(sp.expects or []), "predicts": list(sp.predicts or []),
                "supports_physics_loss": bool(sp.supports_physics_loss), "registered_as": sp.name,
                "family": sp.family, "name": sp.name}

    # ------------------------------------------------------------------
    # Checkpoint I/O — available to all model families
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str, metadata: dict[str, Any] | None = None) -> str:
        """Save model weights + metadata as a pinneapple checkpoint.

        The checkpoint dict contains:
          - ``"state_dict"``: model weights
          - ``"class_name"``: fully qualified class name
          - ``"metadata"``: user-provided dict
          - ``"registry_name"``: the model's key in ``ModelRegistry`` (``None`` if it is not registered)
          - ``"model_kwargs"``: the constructor arguments, so :func:`load_checkpoint` can rebuild the model

        Returns the path where the file was saved.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        ckpt = {
            "state_dict": self.state_dict(),
            "class_name": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "metadata": metadata or {},
            # enough to rebuild the model with pinneapple.load_checkpoint(path) (#941)
            "registry_name": _registry_name(type(self)),
            "model_kwargs": self.__dict__.get("_pp_init_args"),
            # a fitted estimator's flag is not a tensor, so the file has to say it: see recover_fitted_state
            "fitted": bool(getattr(self, "_fitted", False)),
        }
        torch.save(ckpt, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: str, **init_kwargs) -> BaseModel:
        """Load a model from a pinneapple checkpoint.

        Usage::
            model = VanillaPINN.load_checkpoint("model.pt", in_dim=2, out_dim=1, hidden=[64,64,64])
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**init_kwargs)
        try:
            model.load_state_dict(ckpt["state_dict"])
            recover_fitted_state(model, [], ckpt.get("fitted"))
        except RuntimeError:
            # a fitted estimator grew its tensors after the build; see restore_state
            unplaced = restore_state(model, ckpt["state_dict"], fitted=ckpt.get("fitted"))
            if unplaced:
                raise ValueError(
                    f"{path} carries tensors {type(model).__name__} has nowhere to put: {unplaced[:5]}"
                ) from None
        return model


def recover_fitted_state(model: nn.Module, grown: list[str], fitted: bool | None = None) -> None:
    """Recover what a rebuild loses: whether the tensors a checkpoint just handed over are the fitted ones.

    A fitted estimator's state is not only tensors. POD keeps its effective rank, and every estimator here keeps a
    ``_fitted`` flag; both are plain attributes, so ``load_state_dict`` leaves them at the values a *fresh* model has.

    ``fitted`` is what the checkpoint recorded. When it is ``None`` — a file written before the flag was recorded — the
    evidence is ``grown``: the tensors whose shape changed on restore. Either way the flag reaches every module of the
    tree, because a model whose corrector was fitted was fitted as a whole.
    """
    if not fitted and not grown:
        return
    marked = False
    for module in model.modules():
        if hasattr(module, "_fitted"):
            module._fitted = True
            marked = True
    if not marked:
        return
    basis = getattr(model, "basis_", None)
    if hasattr(model, "_r_eff") and isinstance(basis, torch.Tensor) and basis.dim() >= 2:
        model._r_eff = int(basis.shape[-1])


def restore_state(model: nn.Module, state: Any, *, fitted: bool | None = None) -> list[str]:
    """Put ``state``'s tensors into ``model`` by assignment, whatever shape the model currently holds.

    A fitted estimator — POD, DMD, a SINDy library — registers its tensors as *placeholders* and replaces them when it
    is fitted, so ``load_state_dict`` refuses its own checkpoint: the file records the shape the fit produced, and a
    freshly built model holds ``(1,)`` or ``(0,)``. This assigns each tensor to the parameter or buffer of that name,
    which is what reloading a fitted model means.

    Returns the names the model has nowhere to put, instead of raising: a caller that ignores them would be dropping
    weights silently, and a caller that gets the list cannot.
    """
    import torch

    unplaced: list[str] = []
    grown: list[str] = []
    with torch.no_grad():
        for key, value in dict(state).items():
            parts = key.split(".")
            target: Any = model
            for part in parts[:-1]:
                target = getattr(target, part, None)
                if target is None:
                    break
            if target is None:
                unplaced.append(key)
                continue
            name = parts[-1]
            parameters = getattr(target, "_parameters", {})
            buffers = getattr(target, "_buffers", {})
            if name in parameters:
                existing = parameters[name]
                if existing is not None and tuple(existing.shape) != tuple(value.shape):
                    grown.append(key)
                parameters[name] = nn.Parameter(
                    value, requires_grad=existing.requires_grad if existing is not None else True
                )
            elif name in buffers:
                if tuple(buffers[name].shape) != tuple(value.shape):
                    grown.append(key)
                buffers[name] = value
            else:
                unplaced.append(key)
    if fitted is not None:
        recover_fitted_state(model, grown, fitted)
        return unplaced
    hook = getattr(model, "_after_state_restore", None)
    if callable(hook):
        # a fitted model's state is not only tensors: POD keeps its effective rank and every fitted estimator keeps a
        # flag, and both are lost by a rebuild. The family says how to recover them from the tensors it just received.
        hook(grown)
    else:
        # a family that predates the hook (the reservoir and classical time-series bases) still gets the flag back:
        # the tensors that grew are the evidence that the file was written by a fitted instance
        recover_fitted_state(model, grown)
    return unplaced


def _registry_name(cls) -> str | None:
    try:
        from .registry import ModelRegistry
        return next((k for k, sp in ModelRegistry._REGISTRY.items() if sp.cls is cls), None)
    except Exception:                                         # the registry is optional here
        return None


def load_checkpoint(path: str, *, map_location: str = "cpu", **override_kwargs) -> nn.Module:
    """Rebuild a model from a checkpoint written by :meth:`BaseModel.save_checkpoint` and load its weights.

    The class comes from ``class_name`` and the constructor arguments from ``model_kwargs`` (checkpoints written
    since #941); ``override_kwargs`` replace or supply arguments, which older checkpoints need. The checkpoint's
    ``metadata`` is attached to the model as ``model.checkpoint_metadata``."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    mod, _, name = ckpt["class_name"].rpartition(".")
    cls = getattr(importlib.import_module(mod), name)
    kwargs = {**(ckpt.get("model_kwargs") or {}), **override_kwargs}
    if ckpt.get("model_kwargs") is None and not override_kwargs:
        raise ValueError(f"{path} was written without the constructor arguments (before #941): pass them, e.g. "
                         f"load_checkpoint(path, in_dim=2, out_dim=1, ...), or rebuild the {name} and use "
                         "load_state_dict")
    model = cls(**kwargs)
    try:
        model.load_state_dict(ckpt["state_dict"])
        recover_fitted_state(model, [], ckpt.get("fitted"))
    except RuntimeError:
        unplaced = restore_state(model, ckpt["state_dict"], fitted=ckpt.get("fitted"))
        if unplaced:
            raise ValueError(f"{path} carries tensors {name} has nowhere to put: {unplaced[:5]}") from None
    model.checkpoint_metadata = ckpt.get("metadata", {})
    return model

