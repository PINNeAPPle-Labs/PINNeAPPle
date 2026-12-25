"""Exact archived numeric PINN / random-feature operator from the CAD channel study.

Original float64 NPZ tensors, pure NumPy inference; no retraining or pickle loading.
"""

from __future__ import annotations

import numpy as np

from ._external_research import ExternalResearch


def source_forcing(x):
    x = np.asarray(x, dtype=np.float64)
    return np.column_stack((np.ones_like(x), np.sin(np.pi * x), np.sin(2 * np.pi * x)))


def trunk(x, w, b):
    x = np.asarray(x, dtype=np.float64)[:, None]
    t = np.tanh(x * w + b)
    dt = w * (1 - t * t)
    return x * (1 - x) * t, 2 * t - 2 * (1 - 2 * x) * dt + 2 * x * (1 - x) * w * t * dt


class NumericState:
    def eval(self):
        return self

    def state_dict(self):
        return {k: v.copy() for k, v in self.arrays.items()}


class CADChannelResearch(ExternalResearch):
    def _build(self, config):
        return NumericState()

    def _load_state(self, state):
        if set(state) != set(self.layout):
            raise ValueError("unexpected original numeric checkpoint keys")
        for k, shape in self.layout.items():
            if (
                state[k].shape != shape
                or state[k].dtype != np.float64
                or not np.isfinite(state[k]).all()
            ):
                raise ValueError("unexpected original numeric checkpoint layout")
        self.module.arrays = {k: v.copy() for k, v in state.items()}

    def metrics(self, pred, target):
        out = super().metrics(pred, target)
        out["max_abs_error"] = float(
            np.max(np.abs(np.asarray(pred["u"]).ravel() - np.asarray(target).ravel()))
        )
        out["max_pde_residual"] = float(np.max(np.abs(pred["residual_error"])))
        return out

    def save(self, directory):
        raise NotImplementedError("original numeric NPZ available as checksummed artifact")


class CADChannelPINN(CADChannelResearch):
    adapter = "external_cad_channel_pinn"
    layout = {"theta": (24,)}

    def _forward(self, X):
        w, b, c = np.split(self.module.arrays["theta"], 3)
        v, r = trunk(X[:, 0], w, b)
        return {"u": v @ c, "residual_error": r @ c - 1}


class CADChannelOperator(CADChannelResearch):
    adapter = "external_cad_channel_operator"
    layout = {"weights": (9, 48), "w": (48,), "b": (48,), "sensors": (9,)}

    def _forward(self, X):
        a = self.module.arrays
        sensors = np.asarray(X[:, :9], dtype=np.float64)
        v, r = trunk(X[:, 9], a["w"], a["b"])
        pred = sensors @ a["weights"]
        coeff = np.linalg.lstsq(source_forcing(a["sensors"]), sensors.T, rcond=None)[0].T
        f = np.sum(coeff * source_forcing(X[:, 9]), axis=1)
        return {"u": np.sum(pred * v, axis=1), "residual_error": np.sum(pred * r, axis=1) - f}

    def extra_range_mask(self, X):
        a = self.module.arrays
        f = source_forcing(a["sensors"])
        coeff = np.linalg.lstsq(f, X[:, :9].T, rcond=None)[0]
        return np.max(np.abs((f @ coeff).T - X[:, :9]), axis=1) < 1e-10
