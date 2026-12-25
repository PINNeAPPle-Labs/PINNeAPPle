"""Original standalone analytic Poisson research examples; inference only.

The JAX MLP is evaluated with equivalent NumPy float64 operations directly
from its original numeric NPZ file. It needs no JAX dependency at inference.
Torch models use the original state dictionaries (safe weights_only loading).
"""
from __future__ import annotations

import math

import numpy as np

from ._models import ZooModel


class ExternalResearch(ZooModel):
    """Scalar synthetic models; numerical predictions, not production qualification."""

    reference_outputs = ["u"]
    eval_splits = ("locked",)

    def metrics(self, pred, target):
        y = np.asarray(target, dtype=float).ravel()
        e = np.asarray(pred["u"], dtype=float).ravel() - y
        return {"relative_l2": float(np.linalg.norm(e) / np.linalg.norm(y)),
                "rmse": float(np.sqrt(np.mean(e**2)))}

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_booleana
        source = self.config["original_verification"]
        rejected = source["research_verdict"] == "REJECT"
        return [
            checagem_booleana("recorded synthetic VeriPhysics result: " + source["research_verdict"],
                             not rejected, fonte="original external experiment report", critica=rejected),
            checagem_booleana("independent experimental qualification", None, fonte="not performed"),
            checagem_booleana("industrial regime qualification", None, fonte="not performed"),
            checagem_booleana("out-of-distribution qualification", None, fonte="not performed"),
        ]

    def train_targets(self, Y):
        raise NotImplementedError("inference-only archived research checkpoint")

    def train_inputs(self, X):
        raise NotImplementedError("inference-only archived research checkpoint")

    def train_outputs(self, Xn):
        raise NotImplementedError("inference-only archived research checkpoint")


class TorchPINN(ExternalResearch):
    adapter = "external_torch_poisson_pinn"

    def _build(self, config):
        import torch
        nn = torch.nn
        return nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32),
                             nn.Tanh(), nn.Linear(32, 1)).double()

    def _load_state(self, state):
        if state.get("architecture") != [1, 32, 32, 1]:
            raise ValueError("unexpected original architecture")
        self.module.load_state_dict(state["state_dict"], strict=True)

    def _forward(self, X):
        import torch
        with torch.no_grad():
            return {"u": self.module(torch.as_tensor(X, dtype=torch.float64)).cpu().numpy().ravel()}

    def save(self, directory):
        raise NotImplementedError("original checkpoint is available as a checksummed artifact")


class _ArrayMLP:
    """NumPy inference kernel for the unchanged original JAX arrays."""

    def eval(self):
        return self

    def __call__(self, X):
        y = 2 * X - 1
        for w, b in self.layers[:-1]:
            y = np.tanh(y @ w + b)
        w, b = self.layers[-1]
        return y @ w + b

    def state_dict(self):
        return {f"{k}{i}": v.copy() for i, pair in enumerate(self.layers)
                for k, v in zip(("w", "b"), pair, strict=True)}


class JAXPINN(ExternalResearch):
    adapter = "external_jax_poisson_pinn"

    def _build(self, config):
        return _ArrayMLP()

    def _load_state(self, state):
        dims = (1, 32, 32, 1)
        if set(state) != {f"{k}{i}" for i in range(3) for k in ("w", "b")}:
            raise ValueError("unexpected JAX checkpoint keys")
        layers = []
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            w, bias = state[f"w{i}"], state[f"b{i}"]
            if w.shape != (a, b) or bias.shape != (b,) or w.dtype != np.float64 or bias.dtype != np.float64:
                raise ValueError("unexpected JAX checkpoint layout")
            layers.append((w.copy(), bias.copy()))
        self.module.layers = tuple(layers)

    def _forward(self, X):
        return {"u": self.module(np.asarray(X, dtype=np.float64)).ravel()}

    def save(self, directory):
        raise NotImplementedError("original numeric NPZ is available as a checksummed artifact")


class TorchDeepONet(ExternalResearch):
    adapter = "external_torch_poisson_deeponet"

    def _build(self, config):
        import torch
        nn = torch.nn

        class DeepONet(nn.Module):
            def __init__(self):
                super().__init__()
                self.branch = nn.Sequential(nn.Linear(9, 48), nn.Tanh(), nn.Linear(48, 48),
                                            nn.Tanh(), nn.Linear(48, 24))
                self.trunk = nn.Sequential(nn.Linear(1, 48), nn.Tanh(), nn.Linear(48, 48),
                                           nn.Tanh(), nn.Linear(48, 24))
                self.bias = nn.Parameter(torch.zeros(1))

            def forward(self, features):
                sensors, x = features[:, :-1], features[:, -1:]
                b, t = self.branch(sensors / 3), self.trunk(2 * x - 1)
                return ((b * t).sum(-1, keepdim=True) + self.bias) * (4*x*(1-x)) / math.pi**2

            def grid(self, sensors, x):
                b, t = self.branch(sensors / 3), self.trunk(2*x[:, None] - 1)
                return (b @ t.T + self.bias) * (4*x*(1-x))[None, :] / math.pi**2

        return DeepONet().double()

    def _forward(self, X):
        import torch
        with torch.no_grad():
            return {"u": self.module(torch.as_tensor(X, dtype=torch.float64)).cpu().numpy().ravel()}

    def reference(self, split="locked", *, offline=None):
        from . import datasets
        d = datasets.load(self.card.data_lineage["dataset"], split, offline=offline)
        x = d["x_eval"]
        return np.concatenate((np.repeat(d["sensors"], x.shape[1], axis=0), x.reshape(-1, 1)), axis=1), d["u_eval"].reshape(-1, 1)

    def predict_grid(self, sensors, x):
        import torch
        with torch.no_grad():
            return self.module.grid(torch.as_tensor(sensors, dtype=torch.float64),
                                    torch.as_tensor(x, dtype=torch.float64)).cpu().numpy()

    def extra_range_mask(self, X):
        # Actual forcing family comprises 3 sine modes, not all 9-sensor vectors within a box.
        sensor_basis = np.sin(np.pi * np.arange(1, 10)[:, None] / 10 * np.arange(1, 4)[None, :])
        coeff = np.linalg.lstsq(sensor_basis, X[:, :-1].T, rcond=None)[0].T
        reconstruction = coeff @ sensor_basis.T
        return (np.max(np.abs(reconstruction-X[:, :-1]), axis=1) < 1e-10) & (np.max(np.abs(coeff), axis=1) <= 1 + 1e-10)
