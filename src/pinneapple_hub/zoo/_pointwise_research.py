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


class CoupledLiningResearch(ExternalResearch):
    """Original 15-48-48-6 MLP with float64 external scaling and lateral ledger."""

    adapter = "external_civil_coupled_lining_research"

    @property
    def reference_outputs(self):
        return self.output_names

    def _build(self, config):
        from torch import nn

        self.norm = {k: np.asarray(v, float) for k, v in config["normalizers"].items()}
        n_in, n_out = len(self.input_names), len(self.output_names)
        shapes = {
            "xm": (n_in,),
            "xs": (n_in,),
            "ym": (n_out,),
            "ys": (n_out,),
            "ridge": (n_in, n_out),
            "width": (n_out,),
        }
        if (
            any(
                self.norm[k].shape != s or not np.isfinite(self.norm[k]).all()
                for k, s in shapes.items()
            )
            or np.any(self.norm["xs"] <= 0)
            or np.any(self.norm["ys"] <= 0)
            or np.any(self.norm["width"] < 0)
        ):
            raise ValueError("invalid original normalizers")
        return nn.Sequential(
            nn.Linear(n_in, 48), nn.GELU(), nn.Linear(48, 48), nn.GELU(), nn.Linear(48, n_out)
        )

    def _load_state(self, state):
        import torch

        if (
            set(state) != {"state_dict", "seed", "epochs", "targets"}
            or state["epochs"] != 80
            or state["seed"] != self.config["seed"]
            or list(state["targets"]) != self.output_names
        ):
            raise ValueError("unexpected original checkpoint metadata")
        ts = state["state_dict"]
        expected = self.module.state_dict()
        if set(ts) != set(expected) or any(
            v.shape != expected[k].shape
            or v.dtype != expected[k].dtype
            or not torch.isfinite(v).all()
            for k, v in ts.items()
        ):
            raise ValueError("unexpected original checkpoint layout")
        self.module.load_state_dict(ts, strict=True)

    def _predict(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite pointwise inputs required")
        q = (X - self.norm["xm"]) / self.norm["xs"]
        with torch.no_grad():
            p = (
                self.module(torch.as_tensor(q, dtype=torch.float32)).numpy() * self.norm["ys"]
                + self.norm["ym"]
            )
        return p, q @ self.norm["ridge"] * self.norm["ys"] + self.norm["ym"]

    def _forward(self, X):
        p, _ = self._predict(X)
        return {k: p[:, i] for i, k in enumerate(self.output_names)}

    def interval(self, inputs):
        p = self.predict(inputs)
        return {
            k: np.column_stack([p[k] - w, p[k] + w])
            for k, w in zip(self.output_names, self.norm["width"], strict=True)
        }

    def evaluate_splits(self, splits=("locked",), *, offline=None):
        from . import datasets

        result = {}
        for role in splits:
            d = datasets.load(self.card.data_lineage["dataset"], role, offline=offline)
            x, y = d.xy(self.input_names, self.output_names)
            p, b = self._predict(x)
            values = {
                "scaled_rmse": np.sqrt(np.mean(((p - y) / self.norm["ys"]) ** 2, axis=0)),
                "ridge_scaled_rmse": np.sqrt(np.mean(((b - y) / self.norm["ys"]) ** 2, axis=0)),
                "coverage": np.mean(np.abs(p - y) <= self.norm["width"], axis=0),
            }
            for k, v in values.items():
                result.update(
                    {f"{role}/{k}_{o}": float(w) for o, w in zip(self.output_names, v, strict=True)}
                )
            numerator = p[:, 2] - p[:, 3] + p[:, 4] - p[:, 5]
            result[f"{role}/local_energy"] = float(
                np.linalg.norm(numerator)
                / max(
                    np.linalg.norm(p[:, 3]) + np.linalg.norm(p[:, 4]) + np.linalg.norm(p[:, 5]), 1.0
                )
            )
            for i in np.unique(d["configuration_id"]):
                choose = d["configuration_id"] == i
                area = d["area_m2"][choose]
                result[f"{role}/global_energy_{int(i)}"] = float(
                    abs(np.sum((p[choose, 2] - p[choose, 3] + p[choose, 4]) * area))
                    / max(np.sum((abs(p[choose, 3]) + abs(p[choose, 4])) * area), 1.0)
                )
        return result

    def save(self, directory):
        raise NotImplementedError("exact original archived checkpoint available")
