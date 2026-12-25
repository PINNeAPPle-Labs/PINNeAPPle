"""Exact abstract variational inequality model, dimensionless and not a device."""

import numpy as np

from ._external_research import ExternalResearch


class UnilateralMathResearch(ExternalResearch):
    adapter = "external_unilateral_math_research"

    def _build(self, config):
        from torch import nn

        return nn.Sequential(
            nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def _load_state(self, state):
        import torch

        if set(state) != {"state_dict", "xm", "xs", "ym", "ys"}:
            raise ValueError("unexpected original checkpoint layout")
        self.norm = {k: np.asarray(state[k], float) for k in ("xm", "xs", "ym", "ys")}
        if (
            any(
                self.norm[k].shape
                != (len(self.input_names) if k.startswith("x") else len(self.output_names),)
                or not np.isfinite(self.norm[k]).all()
                for k in self.norm
            )
            or np.any(self.norm["xs"] <= 0)
            or np.any(self.norm["ys"] <= 0)
        ):
            raise ValueError("invalid original scaler")
        ts = state["state_dict"]
        expected = self.module.state_dict()
        if set(ts) != set(expected) or any(
            v.shape != expected[k].shape
            or v.dtype != expected[k].dtype
            or not torch.isfinite(v).all()
            for k, v in ts.items()
        ):
            raise ValueError("invalid original weights")
        self.module.load_state_dict(ts, strict=True)

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite inputs required")
        with torch.no_grad():
            p = (
                self.module(
                    torch.as_tensor((X - self.norm["xm"]) / self.norm["xs"], dtype=torch.float32)
                ).numpy()
                * self.norm["ys"]
                + self.norm["ym"]
            )
        return {"u": p.ravel()}

    def interval(self, inputs):
        p = self.predict(inputs)["u"]
        radius = self.config["validation_radius"]
        return {"u": np.column_stack([p - radius, p + radius])}

    def evaluate_splits(self, splits=("locked",), *, offline=None):
        from . import datasets

        name = self.card.data_lineage["dataset"]
        train = datasets.load(name, "train", offline=offline)
        tx, ty = train.xy(self.input_names, self.output_names)
        xm, xs, ym, ys = self.norm["xm"], self.norm["xs"], self.norm["ym"], self.norm["ys"]
        z = (tx - xm) / xs
        ridge = np.linalg.solve(z.T @ z + np.eye(7), z.T @ ((ty - ym) / ys))
        dev = datasets.load(name, "dev", offline=offline)
        dx, dy = dev.xy(self.input_names, self.output_names)
        radius = float(np.quantile(abs(self._forward(dx)["u"] - dy.ravel()), 0.9))
        result = {}
        for role in splits:
            d = datasets.load(name, role, offline=offline)
            x, y = d.xy(self.input_names, self.output_names)
            y = y.ravel()
            p = self._forward(x)["u"]
            r = (((x - xm) / xs @ ridge) * ys + ym).ravel()
            slack = []
            for i in np.unique(d["configuration_id"]):
                take = d["configuration_id"] == i
                field = p[take].reshape(2, 129)
                slack.append(field[1, -1] - field[0, -1] - x[take][0, -1])
            vals = {
                "model_rmse": np.sqrt(np.mean((p - y) ** 2)),
                "ridge_rmse": np.sqrt(np.mean((r - y) ** 2)),
                "independent_analytic_rmse": np.sqrt(np.mean((d["analytic_u"] - y) ** 2)),
                "coverage": np.mean(abs(p - y) <= radius),
                "radius": radius,
                "minimum_slack": min(slack),
                "fixed_boundary_max": abs(p[x[:, 0] == 0]).max(),
            }
            result.update({f"{role}/{k}": float(v) for k, v in vals.items()})
        return result

    def save(self, directory):
        raise NotImplementedError("exact original checkpoint available")


class PassiveDyeResearch(UnilateralMathResearch):
    """Original dimensionless reduced passive dye surrogate, not mixer CFD."""

    adapter = "external_passive_dye_research"

    def _build(self, config):
        from torch import nn

        return nn.Sequential(
            nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def evaluate_splits(self, splits=("locked",), *, offline=None):
        from . import datasets

        name = self.card.data_lineage["dataset"]
        d = datasets.load(name, "train", offline=offline)
        x, y = d.xy(self.input_names, self.output_names)
        groups = d["configuration_id"]
        rows = np.concatenate([np.flatnonzero(groups == i)[::4] for i in np.unique(groups)])
        tx, ty = x[rows], y[rows]
        xm, xs, ym, ys = self.norm["xm"], self.norm["xs"], self.norm["ym"], self.norm["ys"]
        z = (tx - xm) / xs
        ridge = np.linalg.solve(z.T @ z + np.eye(6), z.T @ ((ty - ym) / ys))
        dev = datasets.load(name, "dev", offline=offline)
        dx, dy = dev.xy(self.input_names, self.output_names)
        radius = float(np.quantile(abs(self._forward(dx)["u"] - dy.ravel()), 0.9))
        result = {}
        for role in splits:
            d = datasets.load(name, role, offline=offline)
            x, y = d.xy(self.input_names, self.output_names)
            y = y.ravel()
            p = self._forward(x)["u"]
            r = (((x - xm) / xs @ ridge) * ys + ym).ravel()
            v = {
                "model_rmse": np.sqrt(np.mean((p - y) ** 2)),
                "ridge_rmse": np.sqrt(np.mean((r - y) ** 2)),
                "no_stir_rmse": np.sqrt(np.mean((d["no_stir_u"] - y) ** 2)),
                "coverage": np.mean(abs(p - y) <= radius),
                "mass": np.max(abs(p.reshape(-1, 32, 32).mean((1, 2)) - 0.5)),
            }
            result.update({f"{role}/{k}": float(w) for k, w in v.items()})
        return result


class ConjugateChannelResearch(UnilateralMathResearch):
    """Original reduced 1D prescribed thermal coupling checkpoint, not CFD."""

    adapter = "external_conjugate_channel_research"

    def _build(self, config):
        from torch import nn

        return nn.Sequential(
            nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2)
        )

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite inputs required")
        with torch.no_grad():
            p = (
                self.module(
                    torch.as_tensor((X - self.norm["xm"]) / self.norm["xs"], dtype=torch.float32)
                ).numpy()
                * self.norm["ys"]
                + self.norm["ym"]
            )
        return {k: p[:, i] for i, k in enumerate(self.output_names)}

    def interval(self, inputs):
        p = self.predict(inputs)
        return {
            k: np.column_stack([p[k] - w, p[k] + w])
            for k, w in zip(self.output_names, self.config["validation_radius"], strict=True)
        }

    def evaluate_splits(self, splits=("locked",), *, offline=None):
        from . import datasets

        n = self.card.data_lineage["dataset"]
        train = datasets.load(n, "train", offline=offline)
        tx, ty = train.xy(self.input_names, self.output_names)
        xm, xs, ym, ys = (self.norm[k] for k in ("xm", "xs", "ym", "ys"))
        z = (tx - xm) / xs
        ridge = np.linalg.solve(z.T @ z + np.eye(7), z.T @ ((ty - ym) / ys))
        dev = datasets.load(n, "dev", offline=offline)
        dx, dy = dev.xy(self.input_names, self.output_names)
        p = np.column_stack(list(self._forward(dx).values()))
        rad = np.quantile(abs(p - dy), 0.9, axis=0)
        result = {}
        for role in splits:
            d = datasets.load(n, role, offline=offline)
            x, y = d.xy(self.input_names, self.output_names)
            p = np.column_stack(list(self._forward(x).values()))
            r = ((x - xm) / xs @ ridge) * ys + ym
            exact = np.column_stack([d["exact_wall"], d["exact_fluid"]])
            vals = {
                k: np.sqrt(np.mean((v - y) ** 2, axis=0))
                for k, v in (("model", p), ("ridge", r), ("independent", exact))
            }
            vals["coverage"] = np.mean(abs(p - y) <= rad, axis=0)
            for k, v in vals.items():
                for o, w in zip(self.output_names, v, strict=True):
                    result[f"{role}/{k}_{o}"] = float(w)
            idx = np.flatnonzero(np.r_[np.diff(d["configuration_id"]) != 0, True])
            heat = x[idx, 1] * x[idx, 5]
            result[f"{role}/model_max_global_balance"] = float(
                np.max(abs(p[idx, 1] * x[idx, 2] - heat) / heat)
            )
        return result
