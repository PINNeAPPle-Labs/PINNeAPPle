"""Original archived civil pointwise surrogate checkpoints.

The native reference fields, geometry and training group identity remain separate;
metrics and empirical intervals are reproduced without refitting the checkpoint.
"""

import numpy as np

from ._external_research import ExternalResearch


class PointwiseResearch(ExternalResearch):
    adapter = "external_civil_pointwise_research"
    eval_splits = ("train", "dev", "locked")

    @property
    def reference_outputs(self):
        return self.output_names

    def _build(self, config):
        import torch
        from torch import nn

        n_in, n_out = len(self.input_names), len(self.output_names)

        class Surrogate(nn.Module):
            def __init__(self):
                super().__init__()
                for key, n in (("xm", n_in), ("xs", n_in), ("ym", n_out), ("ys", n_out)):
                    self.register_buffer(key, torch.zeros(n, dtype=torch.float32))
                self.net = nn.Sequential(
                    nn.Linear(n_in, 64),
                    nn.GELU(),
                    nn.Linear(64, 64),
                    nn.GELU(),
                    nn.Linear(64, n_out),
                )

            def forward(self, x):
                return self.net((x - self.xm) / self.xs) * self.ys + self.ym

        return Surrogate()

    def _load_state(self, state):
        import torch

        expected = self.module.state_dict()
        if set(state) != set(expected) or any(
            v.shape != expected[k].shape
            or v.dtype != expected[k].dtype
            or not torch.isfinite(v).all()
            for k, v in state.items()
        ):
            raise ValueError("unexpected original checkpoint layout")
        if not torch.all(state["xs"] > 0) or not torch.all(state["ys"] > 0):
            raise ValueError("invalid original normalizer")
        self.module.load_state_dict(state, strict=True)

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite pointwise inputs required")
        with torch.no_grad():
            p = self.module(torch.as_tensor(X, dtype=torch.float32)).numpy()
        return {k: p[:, i] for i, k in enumerate(self.output_names)}

    def interval(self, inputs):
        p = self.predict(inputs)
        return {
            k: np.column_stack([p[k] - rad, p[k] + rad])
            for k, rad in zip(self.output_names, self.config["validation_radius"], strict=True)
        }

    def evaluate_splits(self, splits=("train", "dev", "locked"), *, offline=None):
        from . import datasets

        name = self.card.data_lineage["dataset"]
        stride = self.config["stride"]
        train = datasets.load(name, "train", offline=offline)
        x, y = train.xy(self.input_names, self.output_names)
        g = train["configuration_id"]
        indices = np.concatenate([np.flatnonzero(g == i)[::stride] for i in np.unique(g)])
        tx, ty = x[indices], y[indices]
        xm, xs, ym, ys = (
            tx.mean(0),
            np.maximum(tx.std(0), 1e-10),
            ty.mean(0),
            np.maximum(ty.std(0), 1e-10),
        )
        z = (tx - xm) / xs
        ridge = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ ((ty - ym) / ys))
        allp = {}
        result = {}
        roles = set(splits) | ({"dev"} if "locked" in splits else set())
        for role in roles:
            d = datasets.load(name, role, offline=offline)
            x, y = d.xy(self.input_names, self.output_names)
            g = d["configuration_id"]
            ps, ys_, rs = [], [], []
            for i in np.unique(g):
                use = g == i
                p = self._forward(x[use])
                ps.append(np.column_stack([p[k] for k in self.output_names]))
                ys_.append(y[use])
                rs.append(((x[use] - xm) / xs @ ridge) * ys + ym)
            p, t, r = map(np.concatenate, (ps, ys_, rs))
            allp[role] = (p, t)
            vals = {
                "model_scaled_rmse": np.sqrt(np.mean(((p - t) / ys) ** 2, axis=0)),
                "ridge_scaled_rmse": np.sqrt(np.mean(((r - t) / ys) ** 2, axis=0)),
                "model_rmse": np.sqrt(np.mean((p - t) ** 2, axis=0)),
            }
            if role in splits:
                for k, v in vals.items():
                    result.update(
                        {
                            f"{role}/{k}_{o}": float(n)
                            for o, n in zip(self.output_names, v, strict=True)
                        }
                    )
        if "locked" in splits:
            p, t = allp["dev"]
            radius = np.quantile(np.abs(p - t), 0.9, axis=0)
            p, t = allp["locked"]
            result.update(
                {
                    f"locked/coverage_{k}": float(v)
                    for k, v in zip(
                        self.output_names, np.mean(np.abs(p - t) <= radius, axis=0), strict=True
                    )
                }
            )
            if self.config.get("energy_indices"):
                stored, heat_in, heat_out = self.config["energy_indices"]
                er = np.abs(p[:, stored] - p[:, heat_in] + p[:, heat_out]) / np.maximum(
                    np.abs(p[:, heat_in]) + np.abs(p[:, heat_out]), 1
                )
                result["locked/surrogate_max_energy_residual"] = float(er.max())
        return result

    def save(self, directory):
        raise NotImplementedError("exact checksummed original checkpoint available")
