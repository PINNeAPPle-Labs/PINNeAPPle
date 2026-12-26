"""Explicit physical-unit conditioning for the native PINN solve path.

Inspired by DimensionLab Frontier's scaling workflow. The compiler continues
to differentiate physical coordinates and evaluate the original equations;
only the network parameterization and squared residual weighting change.
No network or optimizer monkeypatching, and no implicit scale inference
from the trained model, which could make a trivial solution look good.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
import math
from typing import Any

import torch


def _positive(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0 or not math.isfinite(value * value) or value * value == 0:
        raise ValueError("characteristic scales must be positive, finite and square-representable")
    return value


@dataclass(frozen=True)
class PhysicalScaling:
    """Fields and PDE/condition residual magnitudes in their physical units.

    Coordinates map from the spec's bounds to [-1,1]. Every field requires
    an explicit nonzero physical range. PDE scales correspond to residual
    *columns* in compiler order (not the constituent terms of an equation).
    Each condition requires a specified characteristic residual magnitude
    in its own units; multicomponent conditions must share those units.
    """
    fields: Mapping[str, tuple[float, float]]
    pde: tuple[float, ...]
    conditions: Mapping[str, float] = field(default_factory=dict)

    def resolve(self, spec):
        from pinneapple_analysis.condition import condition_report

        def ranges(mapping, names):
            if set(mapping) != set(names):
                raise ValueError(f"scale names must match {list(names)}")
            checked = {}
            for name in names:
                lo, hi = map(float, mapping[name])
                if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                    raise ValueError(f"invalid physical range for {name}: {(lo, hi)}")
                _positive((hi - lo) / 2)
                checked[name] = (lo, hi)
            return checked

        if not self.pde:
            raise ValueError("at least one PDE residual scale is required")
        names = [c.name for c in spec.conditions]
        if len(set(names)) != len(names) or set(self.conditions) != set(names):
            raise ValueError(f"condition scales must match all unique names: {names}")
        report = condition_report(
            coordinates=ranges(spec.domain_bounds, spec.coords),
            fields=ranges(self.fields, spec.fields),
        )
        return report, tuple(map(_positive, self.pde)), {k: _positive(v) for k, v in self.conditions.items()}


class PhysicalModel(torch.nn.Module):
    """Wrap a dimensionless tensor-output NN with a physical-unit interface."""

    def __init__(self, model, report, coords, fields):
        super().__init__()
        self.network = model
        param = next(model.parameters())
        for label, values in (("x_centre", [report.coordinates[k].centre for k in coords]),
                              ("x_scale", [report.coordinates[k].scale for k in coords]),
                              ("y_centre", [report.fields[k].centre for k in fields]),
                              ("y_scale", [report.fields[k].scale for k in fields])):
            buf = torch.tensor(values, dtype=param.dtype, device=param.device)
            if not torch.isfinite(buf).all() or (label.endswith("scale") and (buf <= 0).any()):
                raise ValueError(f"{label} is not representable in model dtype")
            self.register_buffer(label, buf)

    def forward(self, x):
        y = self.network((x - self.x_centre) / self.x_scale)
        return getattr(y, "y", y) * self.y_scale + self.y_centre


@dataclass(frozen=True)
class PlateauPolicy:
    """Optional training-loss LR reduction, not a validation or acceptance gate."""
    patience: int = 100
    factor: float = 0.5
    threshold: float = 1e-4
    min_lr: float = 1e-6

    def __post_init__(self):
        if not isinstance(self.patience, int) or self.patience < 1:
            raise ValueError("patience must be a positive integer")
        if not (math.isfinite(self.factor) and 0 < self.factor < 1):
            raise ValueError("factor must be in (0,1)")
        if not (math.isfinite(self.threshold) and 0 <= self.threshold < 1):
            raise ValueError("threshold must be in [0,1)")
        _positive(self.min_lr)

    def scheduler(self, optimizer):
        if self.min_lr > min(group["lr"] for group in optimizer.param_groups):
            raise ValueError("min_lr must not exceed the initial learning rate")
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=self.patience, factor=self.factor,
            threshold=self.threshold, min_lr=self.min_lr
        )


def training_event(epoch: int, out: Mapping[str, torch.Tensor], lr: float, next_lr: float) -> dict[str, Any]:
    """Detached JSON-native metrics for this optimizer step, before its update."""
    return {"epoch": epoch, "lr": lr, "next_lr": next_lr,
            "loss": float(out["total"].detach().item()),
            "physical_mse": {str(k): float(v.detach().item()) for k, v in out.items() if k != "total"}}
