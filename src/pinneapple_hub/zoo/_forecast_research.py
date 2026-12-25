"""Exact archived scalar mathematical double-well forecasting checkpoint.

The predicted observations and empirical intervals are dimensionless. Four
independent development paths calibrated the intervals; overlapping windows
do not establish a formal conformal guarantee.
"""
from __future__ import annotations

import numpy as np

from ._external_research import ExternalResearch

HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)
INPUTS = tuple(f"obs_{i:02d}" for i in range(32))
OUTPUTS = tuple(f"future_h{h}" for h in HORIZONS)


class DoubleWellForecast(ExternalResearch):
    adapter = "external_double_well_forecast"
    reference_outputs = list(OUTPUTS)
    eval_splits = ("locked",)

    def _build(self, config):
        import torch
        from torch import nn

        class Forecast(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("mean", torch.zeros(32, dtype=torch.float32))
                self.register_buffer("std", torch.ones(32, dtype=torch.float32))
                self.net = nn.Sequential(
                    nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64),
                    nn.Tanh(), nn.Linear(64, 8),
                )

            def forward(self, x):
                return self.net((x - self.mean) / self.std)

        radius = np.asarray(config["validation_radius"], dtype=float)
        if radius.shape != (8,) or not np.isfinite(radius).all() or np.any(radius < 0):
            raise ValueError("invalid archived interval calibration")
        return Forecast()

    def _load_state(self, state):
        import torch

        expected = self.module.state_dict()
        if set(state) != set(expected):
            raise ValueError("unexpected original forecast checkpoint keys")
        for key, tensor in state.items():
            if (tensor.shape != expected[key].shape
                    or tensor.dtype != expected[key].dtype
                    or not torch.isfinite(tensor).all()):
                raise ValueError("unexpected original forecast checkpoint layout")
        if not torch.all(state["std"] > 0):
            raise ValueError("invalid training-only scale")
        self.module.load_state_dict(state, strict=True)

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite causal history required")
        with torch.no_grad():
            pred = self.module(torch.as_tensor(X, dtype=torch.float32)).cpu().numpy()
        return {key: pred[:, j] for j, key in enumerate(OUTPUTS)}

    def interval(self, inputs):
        """Archived development-calibrated empirical intervals, not guarantees."""
        p = self.predict(inputs)
        return {key: np.column_stack((p[key] - radius, p[key] + radius))
                for key, radius in zip(OUTPUTS, self.config["validation_radius"], strict=True)}

    def metrics(self, pred, target):
        err = np.column_stack([pred[key] for key in OUTPUTS]) - np.asarray(target, dtype=float)
        rmse = np.sqrt(np.mean(err**2, axis=0))
        coverage = np.mean(np.abs(err) <= self.config["validation_radius"], axis=0)
        return {**{f"rmse_h{h}": float(v) for h, v in zip(HORIZONS, rmse, strict=True)},
                **{f"coverage_h{h}": float(v) for h, v in zip(HORIZONS, coverage, strict=True)}}

    def save(self, directory):
        raise NotImplementedError("exact original checkpoint is available as a checksummed artifact")
