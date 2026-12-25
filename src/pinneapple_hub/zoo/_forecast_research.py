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
    horizons = HORIZONS
    n_inputs = 32
    eval_splits = ("locked",)

    def _build(self, config):
        import torch
        from torch import nn

        n_inputs, n_outputs = self.n_inputs, len(self.horizons)

        class Forecast(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("mean", torch.zeros(n_inputs, dtype=torch.float32))
                self.register_buffer("std", torch.ones(n_inputs, dtype=torch.float32))
                self.net = nn.Sequential(
                    nn.Linear(n_inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                    nn.Tanh(), nn.Linear(64, n_outputs),
                )

            def forward(self, x):
                return self.net((x - self.mean) / self.std)

        radius = np.asarray(config["validation_radius"], dtype=float)
        if radius.shape != (n_outputs,) or not np.isfinite(radius).all() or np.any(radius < 0):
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
        return {key: pred[:, j] for j, key in enumerate(self.reference_outputs)}

    def interval(self, inputs):
        """Archived development-calibrated empirical intervals, not guarantees."""
        p = self.predict(inputs)
        return {key: np.column_stack((p[key] - radius, p[key] + radius))
                for key, radius in zip(self.reference_outputs, self.config["validation_radius"], strict=True)}

    def metrics(self, pred, target):
        err = np.column_stack([pred[key] for key in self.reference_outputs]) - np.asarray(target, dtype=float)
        rmse = np.sqrt(np.mean(err**2, axis=0))
        coverage = np.mean(np.abs(err) <= self.config["validation_radius"], axis=0)
        return {**{f"rmse_h{h}": float(v) for h, v in zip(self.horizons, rmse, strict=True)},
                **{f"coverage_h{h}": float(v) for h, v in zip(self.horizons, coverage, strict=True)}}

    def save(self, directory):
        raise NotImplementedError("exact original checkpoint is available as a checksummed artifact")


class Lorenz96Forecast(DoubleWellForecast):
    adapter = "external_lorenz96_forecast"
    horizons = (1, 2, 4, 8, 16, 32, 64)
    n_inputs = 320
    reference_outputs = [f"future_h{h}" for h in horizons]


class Lorenz63Forecast(ExternalResearch):
    """Exact original normalized GELU MLP with noise-specific empirical intervals."""

    adapter = "external_lorenz63_forecast"
    horizons = (1, 4, 10, 20, 40)
    noise_levels = (0.01, 0.1, 0.3)
    n_inputs = 25
    state_names = ("x", "y", "z")
    reference_outputs = [f"future_h{h}_{c}" for h in horizons for c in ("x", "y", "z")]

    def _build(self, config):
        from torch import nn

        self.norm = {k: np.asarray(config["normalizers"][k], dtype=float)
                     for k in ("xm", "xs", "ym", "ys", "interval_halfwidth")}
        n_out = len(self.reference_outputs)
        for key, shape in (("xm", (self.n_inputs,)), ("xs", (self.n_inputs,)), ("ym", (n_out,)),
                           ("ys", (n_out,)), ("interval_halfwidth", (len(self.noise_levels), n_out))):
            if self.norm[key].shape != shape or not np.isfinite(self.norm[key]).all():
                raise ValueError("invalid original normalizer")
        if np.any(self.norm["xs"] <= 0) or np.any(self.norm["ys"] <= 0) or np.any(self.norm["interval_halfwidth"] < 0):
            raise ValueError("invalid original normalizer scale")
        return nn.Sequential(nn.Linear(self.n_inputs, 64), nn.GELU(), nn.Linear(64, 64),
                             nn.GELU(), nn.Linear(64, n_out))

    def _load_state(self, state):
        import torch

        if set(state) != {"state_dict", "epochs", "seed"} or state["epochs"] != 80 or state["seed"] != 9231:
            raise ValueError("unexpected original training checkpoint")
        tensors = state["state_dict"]
        expected = self.module.state_dict()
        if set(tensors) != set(expected):
            raise ValueError("unexpected original forecast checkpoint keys")
        for key, tensor in tensors.items():
            if tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype or not torch.isfinite(tensor).all():
                raise ValueError("unexpected original forecast checkpoint layout")
        self.module.load_state_dict(tensors, strict=True)

    def extra_range_mask(self, X):
        return np.isin(X[:, -1], self.noise_levels)

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite causal history required")
        with torch.no_grad():
            pred = self.module(torch.as_tensor((X - self.norm["xm"]) / self.norm["xs"], dtype=torch.float32)).numpy()
        pred = pred * self.norm["ys"] + self.norm["ym"]
        return {k: pred[:, i] for i, k in enumerate(self.reference_outputs)}

    def interval(self, inputs):
        X = self.as_array(inputs)
        if not self.extra_range_mask(X).all():
            raise ValueError("no original interval calibration for requested noise level")
        idx = np.searchsorted(self.noise_levels, X[:, -1])
        p = self.predict(X)
        width = self.norm["interval_halfwidth"][idx]
        return {k: np.column_stack((p[k] - width[:, i], p[k] + width[:, i]))
                for i, k in enumerate(self.reference_outputs)}

    def evaluate_xy(self, X, Y):
        X = self.as_array(X)
        Y = np.asarray(Y, dtype=float)
        pred = self._forward(X)
        p = np.column_stack([pred[k] for k in self.reference_outputs])
        metrics = {}
        for j, noise in enumerate(self.noise_levels):
            use = X[:, -1] == noise
            if not np.any(use):
                continue
            for i, h in enumerate(self.horizons):
                width = len(self.state_names)
                sl = slice(width*i, width*(i+1))
                truth = Y[use, sl]
                err = p[use, sl] - truth
                tag = f"noise{noise}_h{h}"
                metrics[f"{tag}_relative_l2"] = float(np.linalg.norm(err)/np.linalg.norm(truth))
                metrics[f"{tag}_coverage"] = float(np.mean(np.abs(err) <= self.norm["interval_halfwidth"][j, sl]))
                for c, val in zip(self.state_names, np.sqrt(np.mean(err**2, axis=0)), strict=True):
                    metrics[f"{tag}_rmse_{c}"] = float(val)
        return metrics

    def save(self, directory):
        raise NotImplementedError("exact original checkpoint is available as a checksummed artifact")

class MackeyGlassForecast(Lorenz63Forecast):
    adapter = "external_mackey_glass_forecast"
    horizons = (1, 2, 4, 8, 16)
    n_inputs = 13
    state_names = ("x",)
    reference_outputs = [f"future_h{h}" for h in horizons]


class OUForecast(DoubleWellForecast):
    adapter = "external_ou_forecast"
    horizons = (1, 2, 4, 8, 16, 32)
    reference_outputs = [f"future_h{h}" for h in horizons]

    def known_law(self, inputs):
        """Original dimensionless finite-history conditional expectation."""
        X = self.as_array(inputs)
        phi = np.exp(-0.1)
        q = -np.expm1(-0.2) / 2
        noise = self.config["observation_scale"]
        mu = np.zeros(len(X))
        var = 0.5
        for value in X.T:
            gain = var / (var + noise**2)
            mu += gain * (value - mu)
            var = (1 - gain) * var
            mu = phi * mu
            var = phi**2 * var + q
        return mu[:, None] * phi**(np.asarray(self.horizons)-1)

    def evaluate_xy(self, X, Y):
        X = self.as_array(X)
        result = super().evaluate_xy(X, Y)
        rmse = np.sqrt(np.mean((self.known_law(X) - Y)**2, axis=0))
        result.update({f"known_law_rmse_h{h}": float(v) for h,v in zip(self.horizons,rmse,strict=True)})
        return result


class RandomWalkForecast(Lorenz63Forecast):
    adapter = "external_random_walk_forecast"
    horizons = (1,4,10,20,40)
    n_inputs = 8
    noise_levels = (0.0,)
    reference_outputs = [f"increment_h{h}" for h in horizons]

    def extra_range_mask(self, X):
        return np.isfinite(X).all(axis=1)

    def interval(self, inputs):
        p = self.predict(inputs)
        width = self.norm["interval_halfwidth"][0]
        return {k:np.column_stack((p[k] - width[i],p[k] + width[i]))
                for i,k in enumerate(self.reference_outputs)}

    def known_law_interval(self, inputs):
        X = self.as_array(inputs)
        width = np.asarray(self.config["exact_width"], dtype=float)
        return {k:np.tile([-width[i],width[i]],(len(X),1))
                for i,k in enumerate(self.reference_outputs)}

    def evaluate_xy(self, X, Y):
        X = self.as_array(X)
        Y = np.asarray(Y,dtype=float)
        pred = self._forward(X)
        p = np.column_stack([pred[k] for k in self.reference_outputs])
        err = p-Y
        width = self.norm["interval_halfwidth"][0]
        exact = self.config["exact_width"]
        result = {}
        for i,h in enumerate(self.horizons):
            result[f"rmse_h{h}"] = float(np.sqrt(np.mean(err[:,i]**2)))
            result[f"conditional_mean_rmse_h{h}"] = float(np.sqrt(np.mean(Y[:,i]**2)))
            result[f"coverage_h{h}"] = float(np.mean(np.abs(err[:,i])<=width[i]))
            result[f"known_law_coverage_h{h}"] = float(np.mean(np.abs(Y[:,i])<=exact[i]))
        return result
