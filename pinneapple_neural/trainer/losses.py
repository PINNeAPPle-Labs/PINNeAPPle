"""Loss functions for supervised and physics-aware training."""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import warnings
from typing import Any

import torch
import torch.nn as nn


def _unwrap_pred(y_hat: Any) -> torch.Tensor:
    """
    Accepts either:
      - torch.Tensor
      - objects with common prediction attributes: y, pred, out, recon, x_hat
    Returns a torch.Tensor prediction.
    """
    if isinstance(y_hat, torch.Tensor):
        return y_hat

    for attr in ("y", "pred", "out", "recon", "x_hat", "y_hat"):
        if hasattr(y_hat, attr):
            v = getattr(y_hat, attr)
            if isinstance(v, torch.Tensor):
                return v

    raise TypeError(
        f"Expected y_hat to be a Tensor or have a Tensor attribute among "
        f"[y, pred, out, recon, x_hat, y_hat]. Got: {type(y_hat).__name__}"
    )


@dataclass
class SupervisedLoss:
    kind: str = "mse"  # "mse" | "mae"

    def __call__(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.kind == "mae":
            return torch.mean(torch.abs(y_hat - y))
        return torch.mean((y_hat - y) ** 2)


@dataclass
class PhysicsLossHook:
    physics_loss_fn: Any
    signature: str | None = None
    _resolved_signature: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.signature is not None:
            if self.signature not in ("model_batch", "pred_batch"):
                raise ValueError("signature must be model_batch or pred_batch")
            self._resolved_signature = self.signature
            return
        target = self.physics_loss_fn
        if isinstance(target, nn.Module):
            target = target.forward
        try:
            params = list(inspect.signature(target).parameters.values())
        except (TypeError, ValueError):
            params = []
        first = next((p.name.lower() for p in params if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )), "")
        if first in ("pred", "prediction", "predictions", "y_hat", "y_pred", "output", "outputs"):
            self._resolved_signature = "pred_batch"
        else:
            self._resolved_signature = "model_batch"
            if first not in ("model", "net", "network", "module"):
                warnings.warn(
                    "Ambiguous physics loss signature; assuming model_batch. "
                    "Set signature explicitly.",
                    DeprecationWarning, stacklevel=2,
                )

    def __call__(self, model: nn.Module, y_hat: Any, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        arg = model if self._resolved_signature == "model_batch" else _unwrap_pred(y_hat)
        result = self.physics_loss_fn(arg, batch)
        loss, comps = result if isinstance(result, tuple) else (result, {})
        out = {"physics": loss}
        for k, v in (comps or {}).items():
            if isinstance(v, (float, int)):
                out[f"physics_{k}"] = torch.tensor(float(v), device=loss.device)
        return out


@dataclass
class CombinedLoss:
    supervised: SupervisedLoss = field(default_factory=lambda: SupervisedLoss("mse"))  # <-- Python 3.13 safe
    physics: PhysicsLossHook | None = None
    w_supervised: float = 1.0
    w_physics: float = 1.0

    def __call__(self, model: nn.Module, y_hat: Any, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        pred = _unwrap_pred(y_hat)
        y = batch.get("y")

        losses: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        if y is not None:
            l_sup = self.supervised(pred, y)
            losses["supervised"] = l_sup
            total = total + self.w_supervised * l_sup

        if self.physics is not None:
            phy = self.physics(model, y_hat, batch)
            if "physics" in phy:
                losses.update(phy)
                total = total + self.w_physics * phy["physics"]

        losses["total"] = total
        return losses


def build_loss(
    *,
    problem_spec: Any | None,
    model_capabilities: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
    supervised_kind: str = "mse",
    physics_loss_fn: Any | None = None,
    physics_loss_signature: str | None = None,
) -> CombinedLoss:
    """Helper to build a CombinedLoss for Arena.

    Parameters
    ----------
    problem_spec:
        If provided and indicates PDE/BC/IC, physics loss can be enabled.
        The Arena typically provides a ProblemSpec from pinneapple_environment.
    model_capabilities:
        Dict containing at least supports_physics_loss: bool.
    weights:
        Dict with keys like {'supervised': 1.0, 'physics': 1.0}.
    supervised_kind:
        'mse' or 'mae'.
    physics_loss_fn:
        Physics loss callable, usually created via pinneapple_pinn.compiler.compile_problem.

    Returns
    -------
    CombinedLoss
    """

    weights = dict(weights or {})
    caps = dict(model_capabilities or {})

    w_sup = float(weights.get("supervised", weights.get("data", 1.0)))
    w_phy = float(weights.get("physics", weights.get("pde", 1.0)))

    sup = SupervisedLoss(kind=supervised_kind)

    supports_phy = bool(caps.get("supports_physics_loss", False))

    # Heuristic: if problem_spec has PDE/BC/IC sections and user provided physics_loss_fn.
    has_physics = False
    if problem_spec is not None:
        for key in ("pde", "PDE", "equations"):
            if getattr(problem_spec, key, None) is not None:
                has_physics = True
                break
        # some specs store dict-like
        if isinstance(problem_spec, dict) and any(k in problem_spec for k in ("pde", "equations", "bc", "ic")):
            has_physics = True

    physics_hook = None
    if supports_phy and has_physics and physics_loss_fn is not None:
        physics_hook = PhysicsLossHook(physics_loss_fn=physics_loss_fn, signature=physics_loss_signature)

    return CombinedLoss(supervised=sup, physics=physics_hook, w_supervised=w_sup, w_physics=w_phy)
