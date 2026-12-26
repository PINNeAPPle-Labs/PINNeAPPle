"""Zoo model adapters: a ready-to-use predictor per shipped model, with its validity range, metrics against the
stored reference, physics checks (feeding a ``TrustReport``) and the hooks fine-tuning needs.

Weights are plain ``state_dict`` tensors loaded with ``torch.load(weights_only=True)`` (no pickled code), the
normalisation and architecture live in ``config.json``.
"""
from __future__ import annotations

import copy
import json
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_hub.model_card import ModelCard

from . import _artifacts as art


class OutOfRangeWarning(UserWarning):
    """Inputs outside the model's validity range (the prediction is an extrapolation)."""


ArrayLike = np.ndarray | Sequence | float


def _num6(v: float) -> float:
    return float(f"{float(v):.6g}")


def _flat_metrics(m: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    return {f"{s}/{k}": float(v) for s, d in m.items() for k, v in d.items()}


class ZooModel:
    """Base class: a loaded zoo model. Subclasses implement ``_build``, ``_encode``/``_decode`` and the metrics."""
    adapter = ""

    def __init__(self, name: str, card: ModelCard, config: dict[str, Any], state: dict[str, Any], spec: dict):
        self.name, self.card, self.config, self.spec = name, card, config, spec
        self.input_names = [d["name"] for d in card.inputs]
        self.output_names = [d["name"] for d in card.outputs]
        self.module = self._build(config)
        self._load_state(state)
        self.module.eval()
        self.finetuned_from: str | None = None

    # ------------------------------------------------------------------ hooks for subclasses
    def _build(self, config):  # pragma: no cover - abstract
        raise NotImplementedError

    def _load_state(self, state) -> None:
        """Copy a checkpoint into the built module. A family whose buffers depend on the data it was fitted on
        (an LPM's training geometry codes, sized by the number of bodies) overrides this to size them first."""
        self.module.load_state_dict(state)

    def _forward(self, X: np.ndarray) -> dict[str, np.ndarray]:  # pragma: no cover - abstract
        raise NotImplementedError

    def bounds(self) -> dict[str, tuple[float, float]]:
        """Box bounds per input column (physical units) used for the out-of-range check."""
        vr = self.card.validity_range
        return {k: tuple(vr[k]) for k in self.input_names if k in vr}

    def extra_range_mask(self, X: np.ndarray) -> np.ndarray:
        """Additional validity constraints beyond the box (derived quantities). True = inside."""
        return np.ones(len(X), bool)

    def metrics(self, Y_pred: dict[str, np.ndarray], Y_true: np.ndarray) -> dict[str, float]:  # pragma: no cover
        raise NotImplementedError

    def physics_checks(self) -> list[Any]:  # pragma: no cover
        raise NotImplementedError

    def train_targets(self, Y: np.ndarray) -> np.ndarray:  # pragma: no cover - fine-tuning hook
        raise NotImplementedError

    def train_inputs(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def train_outputs(self, Xn) -> Any:  # pragma: no cover
        """Network output for normalised inputs (torch); same layout as ``train_targets``."""
        raise NotImplementedError

    def readout(self) -> list[Any]:
        """The modules a frozen-trunk fine-tune trains: by default the last ``nn.Linear`` of a depth-first walk of
        the network, which is the output layer of a feed-forward net. A family with more than one head (an ensemble)
        overrides this to return one module per head."""
        import torch
        linear = [mod for mod in self.module.modules() if isinstance(mod, torch.nn.Linear)]
        return linear[-1:] or [self.module]

    # ------------------------------------------------------------------ inputs
    def as_array(self, inputs: Mapping[str, ArrayLike] | np.ndarray | Sequence) -> np.ndarray:
        """(n, n_inputs) float64 array from a mapping of named columns or an array in ``input_names`` order."""
        if isinstance(inputs, Mapping):
            missing = [k for k in self.input_names if k not in inputs]
            if missing:
                raise KeyError(f"{self.name} needs inputs {self.input_names}; missing {missing}")
            cols = np.broadcast_arrays(*[np.asarray(inputs[k], float) for k in self.input_names])
            return np.stack([c.ravel() for c in cols], 1)
        X = np.atleast_2d(np.asarray(inputs, float))
        if X.shape[1] != len(self.input_names):
            raise ValueError(f"{self.name} expects {len(self.input_names)} input columns {self.input_names}, "
                             f"got shape {X.shape}")
        return X

    def in_range(self, inputs) -> np.ndarray:
        """Boolean mask: True where every input is inside the validity range."""
        X = self.as_array(inputs)
        ok = np.ones(len(X), bool)
        for j, k in enumerate(self.input_names):
            if k in self.bounds():
                lo, hi = self.bounds()[k]
                tol = 1e-9 * max(abs(lo), abs(hi), 1.0)
                ok &= (X[:, j] >= lo - tol) & (X[:, j] <= hi + tol)
        return ok & self.extra_range_mask(X)

    # ------------------------------------------------------------------ prediction
    def predict(self, inputs=None, *, warn: bool = True, **named) -> dict[str, np.ndarray]:
        """Predict in physical units. ``inputs``: a mapping of named columns, an ``(n, n_inputs)`` array, or the
        columns as keyword arguments. Returns ``{output name: array}``; warns (:class:`OutOfRangeWarning`) for rows
        outside the validity range."""
        X = self.as_array(named if inputs is None else inputs)
        if warn:
            bad = ~self.in_range(X)
            if bad.any():
                warnings.warn(f"{self.name}: {int(bad.sum())} of {len(X)} inputs are outside the validity range "
                              f"(see info('{self.name}').validity_range); those predictions are extrapolations",
                              OutOfRangeWarning, stacklevel=2)
        return self._forward(X)

    __call__ = predict

    # ------------------------------------------------------------------ evaluation
    def reference(self, split: str = "test", *, offline: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(inputs, outputs) of the stored reference cases of a split of this model's dataset."""
        from . import datasets
        d = datasets.load(self.card.data_lineage["dataset"], split=split, offline=offline)
        return d.xy(self.input_names, self.reference_outputs)

    reference_outputs: list[str] = []

    def evaluate_xy(self, X: np.ndarray, Y: np.ndarray) -> dict[str, float]:
        return self.metrics(self._forward(self.as_array(X)), np.asarray(Y, float))

    def evaluate_splits(self, splits: Sequence[str] = ("test",), *, offline=None) -> dict[str, float]:
        out = {}
        for s in splits:
            X, Y = self.reference(s, offline=offline)
            out.update({f"{s}/{k}": v for k, v in self.evaluate_xy(X, Y).items()})
        return out

    eval_splits: tuple[str, ...] = ("test",)

    def replay_mask(self, train_split) -> np.ndarray:
        """Rows of the dataset's train split mixed into a fine-tuning run (``finetune(replay=True)``)."""
        return np.ones(train_split.n_rows, bool)

    # ------------------------------------------------------------------ the published example
    def example(self) -> dict[str, Any]:
        """One case for the model's README: the inputs of the first stored reference case, the model's outputs for
        exactly those inputs, the stored reference outputs and the trust decision. A family whose reference is a
        field, or is not bundled, overrides this -- a row of a table is not the only shape a physics model has."""
        import warnings

        from . import query_checks, validate
        from .checks import has_query_checks

        X, Y = self.reference(self.eval_splits[0])
        X = np.atleast_2d(np.asarray(X, float))
        Y = np.atleast_2d(np.asarray(Y, float))
        inputs = {k: _num6(v) for k, v in zip(self.input_names, X[0], strict=True)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.predict(inputs, warn=False)
            decision = validate(self).decisao
        verdict = query_checks(self, inputs)[0]["verdict"]["status"] if has_query_checks(self) else None
        return {"model": self.name, "version": self.card.version, "inputs": inputs,
                "in_range": bool(self.in_range(inputs)[0]),
                "outputs": {k: float(np.asarray(v).ravel()[0]) for k, v in out.items()},
                "reference": {k: float(y) for k, y in zip(self.reference_outputs, Y[0], strict=True)
                              if np.isfinite(y)},
                "query_verdict": verdict, "trust_decision": decision}

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict[str, Any]:
        return self.module.state_dict()

    def save(self, directory: str | Path) -> Path:
        """Write ``weights.pt`` + ``config.json`` + ``model_card.json`` (reloadable with :func:`load_dir`)."""
        import torch
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu().clone() for k, v in self.state_dict().items()}, d / "weights.pt")
        (d / "config.json").write_text(json.dumps({**self.config, "adapter": self.adapter}, indent=1))
        self.card.save(str(d / "model_card.json"))
        return d

    def __repr__(self) -> str:
        return f"<zoo model {self.name} v{self.card.version}: {', '.join(self.input_names)} -> " \
               f"{', '.join(self.output_names)}>"


# ====================================================================== airfoil
class AirfoilMLP(ZooModel):
    adapter = "airfoil_mlp"
    reference_outputs = ["Cl", "Cd", "Cm"]
    eval_splits = ("test", "naca_reference", "xfoil_naca2412")
    n_random_checks = 2000

    def _build(self, config):
        from pinneapple_design.aero.surrogate import MLPEnsemble
        return MLPEnsemble(config["k"], config["width"])

    def _enc(self, X):
        from pinneapple_design.aero.surrogate import MLPEnsemble
        return MLPEnsemble.inputs(X[:, :6], X[:, 6])

    def _forward(self, X):
        import torch
        m, s = np.asarray(self.config["y_mean"]), np.asarray(self.config["y_std"])
        with torch.no_grad():
            y = self.module(torch.from_numpy(self._enc(X))).numpy() * s + m       # (K, n, 3)
        cl, cd, cm = y[..., 0], np.exp(y[..., 1]), y[..., 2]
        ld = cl / cd                                                          # L/D per member: its spread is honest
        return {"Cl": cl.mean(0), "Cd": cd.mean(0), "Cm": cm.mean(0),
                "Cl_std": cl.std(0), "Cd_std": cd.std(0), "Cm_std": cm.std(0), "LD": ld.mean(0), "LD_std": ld.std(0)}

    def metrics(self, P, Y):
        out = {}
        for j, k in enumerate(("Cl", "Cd", "Cm")):
            t = Y[:, j]
            ok = np.isfinite(t)
            if not ok.any():
                continue
            e = P[k][ok] - t[ok]
            out[f"{k}_mae"] = float(np.abs(e).mean())
            out[f"{k}_max_abs"] = float(np.abs(e).max())
            if k == "Cd":
                rel = 100 * np.abs(e) / t[ok]
                out["Cd_mape_pct"] = float(rel.mean())
                out["Cd_p90_pct"] = float(np.percentile(rel, 90))
        out["n"] = float(len(Y))
        return out

    def replay_mask(self, train_split):
        # the campaign table records final-iteration values; unsteady runs were averaged (or dropped in deep stall)
        # for training, so only steady runs are replayed
        return np.asarray(train_split["status"]) != "unsteady"

    # fine-tuning in the standardised (Cl, log Cd, Cm) space of every ensemble member
    def train_inputs(self, X):
        return self._enc(X)

    def train_targets(self, Y):
        t = np.stack([Y[:, 0], np.log(Y[:, 1]), Y[:, 2]], 1)
        return (t - np.asarray(self.config["y_mean"])) / np.asarray(self.config["y_std"])

    def train_outputs(self, Xn):
        return self.module(Xn)                                     # (K, n, 3): every member is trained

    def readout(self):
        # one head per ensemble member: freezing the trunk of an ensemble freezes every member's trunk
        nets = getattr(self.module, "nets", None)
        return [n[-1] for n in nets] if nets is not None else super().readout()

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_booleana, checagem_erro_relativo
        X, _ = self.reference("test")
        shapes = np.unique(X[:, :6], axis=0)
        a = np.linspace(-2.0, 6.0, 9)
        grid = np.array([[*s, ai] for s in shapes for ai in a])
        cl = self._forward(grid)["Cl"].reshape(len(shapes), len(a))
        slope = np.polyfit(a, cl.T, 1)[0]                          # per degree, linear range
        thin = 2 * math.pi * math.pi / 180                         # thin-airfoil 2 pi per rad
        dev = float(np.max(np.abs(slope / thin - 1)))
        a2 = np.linspace(-2.0, 10.0, 25)
        g2 = np.array([[*s, ai] for s in shapes for ai in a2])
        mono = bool(np.all(np.diff(self._forward(g2)["Cl"].reshape(len(shapes), len(a2)), axis=1) > 0))
        naca0012 = np.array([0.168848, 0.145789, 0.130731, 0.0, 0.0, 0.0])
        sym = self._forward(np.array([[*naca0012, x] for x in (-2.0, 0.0, 2.0)]))["Cl"]
        anti = float(max(abs(sym[1]), abs(sym[0] + sym[2])))
        rng = np.random.default_rng(0)
        b = np.array([self.card.validity_range[k] for k in self.input_names[:6]])
        n = self.n_random_checks
        R = np.c_[b[:, 0] + rng.random((n, 6)) * (b[:, 1] - b[:, 0]), rng.uniform(-2, 14, n)]
        P = self._forward(R)
        positive = bool(np.all(P["Cd"] > 0) and np.all(np.isfinite(P["Cl"])) and np.all(np.isfinite(P["Cm"])))
        return [
            checagem_erro_relativo("lift slope vs thin-airfoil 2 pi/rad (alpha -2..6, held-out shapes)", dev, 0.15,
                                   fonte="thin-airfoil theory; viscous RANS slopes sit ~5-10 % below", critica=True),
            checagem_booleana("Cl increases with alpha below stall (alpha -2..10, held-out shapes)", mono,
                              fonte="attached-flow lift curve", critica=True),
            checagem_erro_relativo("symmetric airfoil: |Cl(0)| and |Cl(2)+Cl(-2)| (NACA 0012)", anti, 0.01,
                                   fonte="symmetry", critica=True),
            checagem_booleana(f"Cd > 0 and finite outputs on {n} random in-range inputs", positive,
                              fonte="second law (drag is dissipative)", critica=True),
        ]



# ====================================================================== airfoil (graph network, fields + coefficients)
class AirfoilGNN(AirfoilMLP):
    """MeshGraphNet on the near field of the campaign's O-grid: p, Ux, Uy, log(1 + nut/nu) at the graph nodes and
    Cl, Cd, Cm from a pooled wall readout. Coefficient metrics and checks are the MLP adapter's; the field metrics
    are relative L2 errors on the held-out shapes of the field dataset (steady runs)."""
    adapter = "airfoil_gnn"
    n_random_checks = 300                                         # graph evaluations are ~1000x costlier than the MLP

    def _build(self, config):
        from pinneapple_design.aero.surrogate import AeroGNN, Layout
        self._layout = Layout()
        return AeroGNN(config["node_in"], hidden=config["hidden"], mp=config["mp"])

    def _graphs(self, X):
        from pinneapple_design.aero.surrogate import edge_features, node_features
        lay = self._layout
        F, E, P = [], [], []
        for row in X:
            pos = lay.positions(row[:6])
            F.append(node_features(lay, row[:6], float(row[6]), pos))
            E.append(edge_features(lay, pos))
            P.append(pos)
        return np.stack(F), np.stack(E), np.stack(P)

    def _run(self, X):
        import torch
        c = self.config
        F, E, P = self._graphs(np.atleast_2d(X))
        ei = torch.from_numpy(self._layout.edge_index)
        wall = torch.arange(len(self._layout.i_sel))
        ys, cs = [], []
        with torch.no_grad():
            for b in range(0, len(F), 16):
                y, cc = self.module(torch.from_numpy(F[b:b + 16]), ei, torch.from_numpy(E[b:b + 16]), wall)
                ys.append(y.numpy())
                cs.append(cc.numpy())
        fields = np.concatenate(ys) * np.asarray(c["field_std"]) + np.asarray(c["field_mean"])
        coef = np.concatenate(cs) * np.asarray(c["coef_std"]) + np.asarray(c["coef_mean"])
        return fields, coef, P

    def _forward(self, X):
        _, coef, _ = self._run(X)
        cl, cd, cm = coef[:, 0], np.exp(coef[:, 1]), coef[:, 2]
        return {"Cl": cl, "Cd": cd, "Cm": cm, "LD": cl / cd}

    def predict_fields(self, inputs=None, **named) -> dict[str, np.ndarray]:
        """Fields at the graph nodes: ``x``, ``y`` (node positions), ``p``, ``Ux``, ``Uy``, ``nut`` (n, N) for each
        input row (6 CST weights and the angle of attack)."""
        X = self.as_array(named if inputs is None else inputs)
        f, _, P = self._run(X)
        nu = 1.0 / float(self.config["reynolds"])
        return {"x": P[..., 0], "y": P[..., 1], "p": f[..., 0], "Ux": f[..., 1], "Uy": f[..., 2],
                "nut": np.expm1(f[..., 3]) * nu}

    def field_errors(self, split: str = "test", *, offline=None) -> dict[str, float]:
        """Relative L2 error per field and run (against the field's variation over the graph nodes), mean over the
        steady runs of ``split`` of the field dataset."""
        from . import datasets
        d = datasets.load(self.config["field_dataset"], split=split, offline=offline)
        steady = np.asarray(d["status"]) != "unsteady"
        X = np.stack([np.asarray(d[k], float) for k in self.input_names], 1)[steady]
        f, _, _ = self._run(X)
        idx = self._layout.cell_index
        nu = 1.0 / float(self.config["reynolds"])
        true = np.stack([d["p"][steady][:, idx], d["Ux"][steady][:, idx], d["Uy"][steady][:, idx],
                         np.log1p(d["nut"][steady][:, idx] / nu)], -1)
        out = {}
        for k, name in enumerate(("p", "Ux", "Uy", "nut_log")):
            e = f[..., k] - true[..., k]
            ref = true[..., k] - true[..., k].mean(1, keepdims=True)
            rel = np.sqrt((e ** 2).sum(1) / (ref ** 2).sum(1))
            out[f"{name}_rel_l2"] = float(rel.mean())
            out[f"{name}_rel_l2_p90"] = float(np.percentile(rel, 90))
        out["fields_n"] = float(steady.sum())
        return out

    def evaluate_splits(self, splits=("test",), *, offline=None):
        out = super().evaluate_splits(splits, offline=offline)
        if "test" in splits:
            out.update({f"test/{k}": v for k, v in self.field_errors("test", offline=offline).items()})
        return out

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_booleana
        checks = super().physics_checks()
        X, _ = self.reference("test")
        f, _, _ = self._run(np.unique(X, axis=0))
        cp_max = float(2 * f[..., 0].max())                         # Cp = p / (U^2 / 2), U = 1
        nw = len(self._layout.i_sel)                                # first graph level = wall-adjacent cells
        u_wall = float(np.percentile(np.hypot(f[:, :nw, 1], f[:, :nw, 2]), 99))
        checks += [
            checagem_booleana(f"stagnation bound: max Cp {cp_max:.3f} <= 1.05 on the held-out runs", cp_max <= 1.05,
                              fonte="Bernoulli (total pressure is not exceeded in the free stream)", critica=True),
            checagem_booleana(f"no-slip: 99th percentile |U| at the wall-adjacent nodes {u_wall:.3f} <= 0.1",
                              u_wall <= 0.1, fonte="no-slip wall, first cell at y+ ~ 1", critica=True),
        ]
        return checks

# ====================================================================== heat sink (forced)
class HeatsinkForced(ZooModel):
    adapter = "heatsink_forced"
    reference_outputs = ["r_base_k_w", "pressure_drop_pa"]

    def _build(self, config):
        import pinneapple_neural.architectures  # noqa: F401  (registers the architectures)
        from pinneapple_neural.architectures.registry import ModelRegistry
        a = config["arch"]
        return ModelRegistry.build(a["name"], in_dim=config["in_dim"], out_dim=config["out_dim"], width=a["width"],
                                   depth=a["depth"], act=a["act"])

    @staticmethod
    def _features(X):
        from pinneapple_design.thermal.heatsink.surrogate import features
        W, D, tb, N, t, H, k, sw, sd, Ta, V, Q = X.T
        return features("forced", W, D, tb, N, t, H, k, sw, sd, Ta, Q, V)

    def extra_range_mask(self, X):
        vr = self.card.validity_range
        W, D, N, t = X[:, 0], X[:, 1], X[:, 3], X[:, 4]
        gap = (W - N * t) / np.maximum(N - 1, 1)
        fw, fd = X[:, 7] / W, X[:, 8] / D
        inside = lambda v, k: (v >= vr[k][0] - 1e-9) & (v <= vr[k][1] + 1e-9)  # noqa: E731
        return inside(gap, "fin_gap_mm") & inside(fw, "source_frac_w") & inside(fd, "source_frac_d") & (N >= 2)

    def _log(self, X):
        import torch
        c = self.config
        with torch.no_grad():
            z = torch.as_tensor((self._features(X) - np.asarray(c["x_mean"])) / np.asarray(c["x_std"]),
                                dtype=torch.float32)
            y = self.module(z)
            y = (y.y if hasattr(y, "y") else y).numpy()
        return y * np.asarray(c["y_std"]) + np.asarray(c["y_mean"])

    def _forward(self, X):
        y = self._log(X)
        r = np.exp(y[:, 0])
        return {"r_base_k_w": r, "pressure_drop_pa": np.exp(y[:, 1]),
                "r_base_upper95_k_w": r * math.exp(self.config["conformal_log_q"]["95"])}

    def metrics(self, P, Y):
        out = {}
        for j, (k, lab) in enumerate((("r_base_k_w", "R"), ("pressure_drop_pa", "dP"))):
            e = 100 * np.abs(P[k] / Y[:, j] - 1)
            out.update({f"{lab}_mean_abs_pct": float(e.mean()), f"{lab}_p95_abs_pct": float(np.percentile(e, 95)),
                        f"{lab}_max_abs_pct": float(e.max())})
        out["R_upper95_coverage_pct"] = float(100 * np.mean(Y[:, 0] <= P["r_base_upper95_k_w"]))
        out["n"] = float(len(Y))
        return out

    def train_inputs(self, X):
        c = self.config
        return ((self._features(X) - np.asarray(c["x_mean"])) / np.asarray(c["x_std"])).astype(np.float32)

    def train_targets(self, Y):
        t = np.log(np.stack([Y[:, 0], np.maximum(Y[:, 1], 1e-6)], 1))
        return (t - np.asarray(self.config["y_mean"])) / np.asarray(self.config["y_std"])

    def train_outputs(self, Xn):
        y = self.module(Xn)
        return y.y if hasattr(y, "y") else y

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_booleana, checagem_erro_relativo
        X, _ = self.reference("test")
        X = X[self.in_range(X)]

        def frac_sign(col, factor, out, sign):
            X2 = X.copy()
            X2[:, col] *= factor
            ok = self.in_range(X2)
            d = np.log(self._forward(X2[ok])[out]) - np.log(self._forward(X[ok])[out])
            return float(np.mean(np.sign(d) == sign)) if ok.any() else None

        iv, ik, isw = (self.input_names.index(n) for n in ("air_velocity_m_s", "k_w_mk", "source_width_mm"))
        checks = [
            ("more airflow never raises the resistance", frac_sign(iv, 1.05, "r_base_k_w", -1)),
            ("a more conductive material never raises the resistance", frac_sign(ik, 1.05, "r_base_k_w", -1)),
            ("a wider heat source spreads less (lower resistance)", frac_sign(isw, 1.05, "r_base_k_w", -1)),
            ("pressure drop grows with air velocity", frac_sign(iv, 1.05, "pressure_drop_pa", 1)),
        ]
        out = [checagem_erro_relativo(f"monotonic: {n} (share of held-out designs violating, +5 % step)",
                                      None if v is None else 1 - v, 0.01, fonte="physics of convection/conduction",
                                      critica=True)
               for n, v in checks]
        P = self._forward(X)
        out.append(checagem_booleana("R > 0 and dP > 0 on the held-out designs",
                                     bool(np.all(P["r_base_k_w"] > 0) and np.all(P["pressure_drop_pa"] > 0)),
                                     fonte="second law", critica=True))
        return out



# ====================================================================== heat sink (natural)
class HeatsinkNatural(HeatsinkForced):
    """Natural convection: no air velocity input and no pressure drop; trained with monotonicity constraints in
    conductivity and source width (``pinneapple_design.thermal.heatsink.monotone``)."""
    adapter = "heatsink_natural"
    reference_outputs = ["r_base_k_w"]

    @staticmethod
    def _features(X):
        from pinneapple_design.thermal.heatsink.surrogate import features
        W, D, tb, N, t, H, k, sw, sd, Ta, Q = X.T
        return features("natural", W, D, tb, N, t, H, k, sw, sd, Ta, Q)

    def _forward(self, X):
        r = np.exp(self._log(X)[:, 0])
        return {"r_base_k_w": r, "r_base_upper95_k_w": r * math.exp(self.config["conformal_log_q"]["95"])}

    def metrics(self, P, Y):
        e = 100 * np.abs(P["r_base_k_w"] / Y[:, 0] - 1)
        return {"R_mean_abs_pct": float(e.mean()), "R_p95_abs_pct": float(np.percentile(e, 95)),
                "R_max_abs_pct": float(e.max()),
                "R_upper95_coverage_pct": float(100 * np.mean(Y[:, 0] <= P["r_base_upper95_k_w"])),
                "n": float(len(Y))}

    def train_targets(self, Y):
        return (np.log(Y[:, :1]) - np.asarray(self.config["y_mean"])) / np.asarray(self.config["y_std"])

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_booleana, checagem_erro_relativo
        X, _ = self.reference("test")
        X = X[self.in_range(X)]

        def frac_sign(col, factor, sign):
            X2 = X.copy()
            X2[:, col] *= factor
            ok = self.in_range(X2)
            d = np.log(self._forward(X2[ok])["r_base_k_w"]) - np.log(self._forward(X[ok])["r_base_k_w"])
            return float(np.mean(np.sign(d) == sign)) if ok.any() else None

        ik, isw, iq = (self.input_names.index(n) for n in ("k_w_mk", "source_width_mm", "power_w"))
        checks = [
            ("a more conductive material never raises the resistance", frac_sign(ik, 1.05, -1), "conduction"),
            ("a wider heat source spreads less (lower resistance)", frac_sign(isw, 1.05, -1), "conduction"),
            ("more power drives more buoyant flow (lower resistance)", frac_sign(iq, 1.05, -1),
             "natural convection, h ~ dT^(1/4); the engine itself violates it on 0.5 % of designs"),
        ]
        out = [checagem_erro_relativo(f"monotonic: {n} (share of held-out designs violating, +5 % step)",
                                      None if v is None else 1 - v, 0.01, fonte=f, critica=True)
               for n, v, f in checks]
        P = self._forward(X)
        out.append(checagem_booleana("R > 0 on the held-out designs", bool(np.all(P["r_base_k_w"] > 0)),
                                     fonte="second law", critica=True))
        return out

# ====================================================================== rover contact
class RoverContact(ZooModel):
    adapter = "rover_contact"
    reference_outputs = ["Fx_N", "Fz_N", "My_Nm"]

    def _build(self, config):
        from pinneapple_simulation.terramechanics.surrogate import contact_net
        a = config["arch"]
        return contact_net(a["hidden"], a["depth"], a["n_fourier"], a["scale"], a["seed"])

    def _norm(self, X):
        lo, hi = np.asarray(self.config["x_lo"]), np.asarray(self.config["x_hi"])
        return (2.0 * (X - lo) / np.maximum(hi - lo, 1e-12) - 1.0).astype(np.float32)

    def _forward(self, X):
        import torch
        lo, hi = np.asarray(self.config["y_lo"]), np.asarray(self.config["y_hi"])
        with torch.no_grad():
            yn = self.module(torch.from_numpy(self._norm(X))).double().numpy()
        y = (yn + 1.0) * (hi - lo) / 2.0 + lo
        return {"Fx_N": y[:, 0], "Fz_N": y[:, 1], "My_Nm": y[:, 2]}

    def metrics(self, P, Y):
        out = {}
        for j, (k, u) in enumerate((("Fx", "N"), ("Fz", "N"), ("My", "Nm"))):
            e = P[f"{k}_{u}"] - Y[:, j]
            out[f"{k}_rmse_{u}"] = float(np.sqrt(np.mean(e ** 2)))
            out[f"{k}_max_abs_{u}"] = float(np.max(np.abs(e)))
            out[f"{k}_r2"] = float(1 - np.sum(e ** 2) / max(np.sum((Y[:, j] - Y[:, j].mean()) ** 2), 1e-30))
        out["n"] = float(len(Y))
        return out

    def train_inputs(self, X):
        return self._norm(X)

    def train_targets(self, Y):
        lo, hi = np.asarray(self.config["y_lo"]), np.asarray(self.config["y_hi"])
        return 2 * (Y - lo) / np.maximum(hi - lo, 1e-12) - 1

    def train_outputs(self, Xn):
        return self.module(Xn)

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_erro_relativo
        c = self.config["physics"]
        s, z = np.meshgrid(np.linspace(-0.4, 0.9, 66), np.linspace(0.002, 0.06, 59))
        P = self._forward(np.c_[s.ravel(), z.ravel()])
        Fx, Fz, My = (P[k].reshape(s.shape) for k in ("Fx_N", "Fz_N", "My_Nm"))
        span = lambda a: float(np.ptp(a)) or 1.0  # noqa: E731
        noise = 2e-3                                               # 0.2 % of the output range: model noise level
        dfz = np.diff(Fz, axis=0) / span(Fz)
        mfx = s[0] <= 0.3
        dfx = np.diff(Fx[:, mfx], axis=1) / span(Fx)
        if "soil" in c:
            # the physics the model was trained on is recorded: with slip-sinkage the soil softens as the slip
            # grows, so at a fixed sinkage the drawbar pull need not grow with slip -- the model must follow the
            # sign of dFx/ds of its own reference instead of a blanket dFx/ds >= 0
            from pinneapple_simulation.terramechanics import WongReeceModel
            ref = WongReeceModel.from_physics_config(c).forces(s.ravel(), z.ravel()).Fx.reshape(s.shape)
            dref = np.diff(ref[:, mfx], axis=1) / span(ref)
            bad = ((dfx < -noise) & (dref > noise)) | ((dfx > noise) & (dref < -noise))
            fx_check = checagem_erro_relativo("dFx/ds for slip <= 0.3 has the sign of the Wong-Reece reference "
                                              "(share disagreeing)", float(np.mean(bad)), 0.01,
                                              fonte="shear mobilisation and slip-sinkage", critica=True)
        else:
            fx_check = checagem_erro_relativo("dFx/ds >= 0 for slip <= 0.3 (share violating)",
                                              float(np.mean(dfx < -noise)), 0.01, fonte="shear mobilisation",
                                              critica=True)
        theta = np.arccos(np.clip(1 - z / c["R_m"], -1, 1))
        mc = (Fx - (c["c_Pa"] * c["b_m"] * c["R_m"] * theta + Fz * math.tan(math.radians(c["phi_deg"])))) / span(Fx)
        tq = (c["R_m"] * Fx - My) / span(My)
        return [
            checagem_erro_relativo("dFz/dz >= 0 (share of grid steps violating beyond 0.2 % of range)",
                                   float(np.mean(dfz < -noise)), 0.01, fonte="pressure-sinkage", critica=True),
            fx_check,
            checagem_erro_relativo("Mohr-Coulomb limit Fx <= c A + Fz tan(phi) (share violating)",
                                   float(np.mean(mc > noise)), 0.01, fonte="Mohr-Coulomb", critica=True),
            checagem_erro_relativo("torque coupling My >= R Fx (share violating)", float(np.mean(tq > noise)), 0.01,
                                   fonte="moment balance", critica=True),
        ]


ADAPTERS = {c.adapter: c for c in (AirfoilMLP, AirfoilGNN, HeatsinkForced, HeatsinkNatural, RoverContact)}
#: Adapters that live in their own module (a field model over the design spaces is a page of code on its own) and are
#: resolved on demand, so importing the tabular adapters never drags the LPM pipeline in.
_LAZY_ADAPTERS = {
    "civil_heated_pipe_npz": ("pinneapple_hub.zoo._dec25_research", "HeatedPipeMLP"),
    "civil_structural_pod_ridge_npz": ("pinneapple_hub.zoo._dec25_research", "StructuralPOD"),
    "hst_empirical_continuum_npz": ("pinneapple_hub.zoo._dec25_research", "HSTContinuum"),
    "external_civil_coupled_lining_research": ("pinneapple_hub.zoo._pointwise_research", "CoupledLiningResearch"),
    "external_civil_elbow_section_research": ("pinneapple_hub.zoo._pointwise_research", "CivilElbowSectionResearch"),
    "external_civil_bonded_thermal_research": ("pinneapple_hub.zoo._pointwise_research", "CivilBondedThermalResearch"),
    "external_civil_elastic_plate_research": ("pinneapple_hub.zoo._pointwise_research", "CivilElasticPlateResearch"),
    "external_civil_planar_coupon_research": ("pinneapple_hub.zoo._pointwise_research", "CivilPlanarCouponResearch"),
    "external_civil_pointwise_research": ("pinneapple_hub.zoo._pointwise_research", "PointwiseResearch"),
    "external_conjugate_channel_research": ("pinneapple_hub.zoo._unilateral_math_research", "ConjugateChannelResearch"),
    "external_passive_dye_research": ("pinneapple_hub.zoo._unilateral_math_research", "PassiveDyeResearch"),
    "external_unilateral_math_research": ("pinneapple_hub.zoo._unilateral_math_research", "UnilateralMathResearch"),
    "external_symbolic_heat_grouped": ("pinneapple_hub.zoo._symbolic_heat_research", "SymbolicHeatResearch"),
    "external_mackey_glass_forecast": ("pinneapple_hub.zoo._forecast_research", "MackeyGlassForecast"),
    "external_ou_forecast": ("pinneapple_hub.zoo._forecast_research", "OUForecast"),
    "external_random_walk_forecast": ("pinneapple_hub.zoo._forecast_research", "RandomWalkForecast"),
    "external_stochastic_oscillator_forecast": ("pinneapple_hub.zoo._forecast_research", "StochasticOscillatorForecast"),
    "external_historical_fx_forecast": ("pinneapple_hub.zoo._forecast_research", "HistoricalFXForecast"),
    "external_historical_log_views_forecast": ("pinneapple_hub.zoo._forecast_research", "HistoricalLogViewsForecast"),
    "external_historical_sunspots_forecast": ("pinneapple_hub.zoo._forecast_research", "HistoricalSunspotsForecast"),
    "external_white_noise_forecast": ("pinneapple_hub.zoo._forecast_research", "WhiteNoiseForecast"),
    "external_historical_aggregate_count_forecast": ("pinneapple_hub.zoo._forecast_research", "HistoricalAggregateCountForecast"),
    "external_lorenz63_forecast": ("pinneapple_hub.zoo._forecast_research", "Lorenz63Forecast"),
    "external_lorenz96_forecast": ("pinneapple_hub.zoo._forecast_research", "Lorenz96Forecast"),
    "external_double_well_forecast": ("pinneapple_hub.zoo._forecast_research", "DoubleWellForecast"),
    "external_cad_channel_pinn": ("pinneapple_hub.zoo._cad_channel_research", "CADChannelPINN"),
    "external_cad_channel_operator": ("pinneapple_hub.zoo._cad_channel_research", "CADChannelOperator"),
    "external_torch_poisson_pinn": ("pinneapple_hub.zoo._external_research", "TorchPINN"),
    "external_jax_poisson_pinn": ("pinneapple_hub.zoo._external_research", "JAXPINN"),
    "external_torch_poisson_deeponet": ("pinneapple_hub.zoo._external_research", "TorchDeepONet"),

    "lpm_campaign": ("pinneapple_hub.zoo._campaign", "CampaignModel"),
    "lpm_family": ("pinneapple_hub.zoo._lpm", "LPMFamilyModel"),
    "solidification_1d": ("pinneapple_hub.zoo._industrial", "Solidification1D"),
    "coldplate_pod_nn": ("pinneapple_hub.zoo._industrial", "ColdPlatePODNN"),
    "windfarm_fno": ("pinneapple_hub.zoo._industrial", "WindFarmFNO"),
}


def adapter_class(name: str) -> type:
    """The adapter class registered under ``name`` (``config.json``'s ``adapter``)."""
    if name in ADAPTERS:
        return ADAPTERS[name]
    if name in _LAZY_ADAPTERS:
        module, attr = _LAZY_ADAPTERS[name]
        import importlib
        return getattr(importlib.import_module(module), attr)
    raise KeyError(f"no zoo adapter named {name!r}; available: {sorted([*ADAPTERS, *_LAZY_ADAPTERS])}")


def load_dir(directory: str | Path) -> ZooModel:
    """Load a model saved with :meth:`ZooModel.save` (e.g. a fine-tuned copy)."""
    import torch
    d = Path(directory)
    config = json.loads((d / "config.json").read_text())
    card = ModelCard.load(str(d / "model_card.json"))
    state = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
    cls = adapter_class(config["adapter"])
    m = cls(card.name, card, config, state, {})
    # a fine-tuned copy records the base it came from in its lineage ("<name> v<version>"), which is the only place
    # that survives a save: reload it so the copy still says what it is a fine-tune of
    m.finetuned_from = str((card.data_lineage or {}).get("finetuned_from", "")).partition(" v")[0] or None
    return m


class SupersededModelWarning(UserWarning):
    """A superseded release of a zoo model was loaded."""


def load_model(name: str, *, offline: bool | None = None, version: str | None = None) -> ZooModel:
    spec = art.entry("models", name, version)
    if version is not None and spec.get("superseded_by"):
        warnings.warn(f"{name} v{version} is superseded by v{spec['superseded_by']}: {spec.get('superseded_reason', '')}",
                      SupersededModelWarning, stacklevel=3)
    card = ModelCard.load(str(art.fetch("models", name, "model_card.json", offline=offline, version=version)))
    config = json.loads(art.fetch("models", name, "config.json", offline=offline, version=version).read_text())
    if spec.get("weights_format") == "npz":
        with np.load(art.fetch("models", name, "weights.npz", offline=offline, version=version),
                     allow_pickle=False) as checkpoint:
            state = {key: checkpoint[key] for key in checkpoint.files}
    else:
        import torch
        state = torch.load(art.fetch("models", name, "weights.pt", offline=offline, version=version), map_location="cpu",
                           weights_only=True)
    return adapter_class(spec["adapter"])(name, card, config, state, spec)


def copy_model(m: ZooModel) -> ZooModel:
    new = copy.copy(m)
    new.module = copy.deepcopy(m.module)
    new.card = ModelCard(**copy.deepcopy(m.card.to_dict()))
    new.config = copy.deepcopy(m.config)
    return new


def fit(m: ZooModel, X: np.ndarray, Y: np.ndarray, *, epochs: int = 300, lr: float = 1e-4, batch: int = 256,
        weight_decay: float = 0.0, seed: int = 0, progress: Callable[[int, float], None] | None = None) -> list[float]:
    """Adam on the model's own normalised targets (NaN targets are masked); returns the loss per epoch."""
    return fit_early_stopping(m, X, Y, epochs=epochs, lr=lr, batch=batch, weight_decay=weight_decay, seed=seed,
                              progress=progress).train


@dataclass
class FitHistory:
    """What a training run did: the loss per epoch, the best validation epoch, and whether it stopped early."""

    train: list[float] = field(default_factory=list)          # mean training loss per epoch
    val: list[float] = field(default_factory=list)            # validation loss per epoch (empty without a validation)
    best_epoch: int = -1                                      # 0-based epoch of the best validation loss, -1 if none
    best_val: float = float("nan")
    epochs_run: int = 0
    stopped_early: bool = False
    restored_best: bool = False                               # the weights of the best epoch were put back

    def to_dict(self) -> dict[str, Any]:
        """Summary (not the whole curve) -- what a model card records about the run."""
        return {"epochs": self.epochs_run, "best_epoch": self.best_epoch, "best_val": _opt(self.best_val),
                "loss_first": _opt(self.train[0] if self.train else None),
                "loss_last": _opt(self.train[-1] if self.train else None),
                "stopped_early": self.stopped_early, "restored_best": self.restored_best}


def _opt(v: float | None) -> float | None:
    return None if v is None else float(v)


def _batch_loss(m: ZooModel, Xn, T, mask, idx):
    """Masked MSE of one batch. A 3-D output is an ensemble's ``(K, n, out)`` stack, so the sum is divided by the
    number of members as well: an ensemble's mean-over-members loss and a single net's loss are then the same kind
    of number, which is what makes a fine-tune and a from-scratch run comparable on it."""
    out = m.train_outputs(Xn[idx])
    err = (out - T[idx]) ** 2 * mask[idx]
    return err.sum() / (mask[idx].sum() * (out.shape[0] if out.dim() == 3 else 1)).clamp(min=1)


def _full_loss(m: ZooModel, Xn, T, mask) -> float:
    """The loss over a whole set, in eval mode (no dropout or batchnorm statistics move)."""
    import torch
    was_training = m.module.training
    m.module.eval()
    with torch.no_grad():
        v = float(_batch_loss(m, Xn, T, mask, torch.arange(len(Xn))))
    m.module.train(was_training)
    return v


def fit_early_stopping(m: ZooModel, X: np.ndarray, Y: np.ndarray, *, val=None, epochs: int = 300, lr: float = 1e-4,
                       batch: int = 256, weight_decay: float = 0.0, seed: int = 0, patience: int = 0,
                       min_delta: float = 0.0, params: Sequence[Any] | None = None,
                       progress: Callable[[int, float], None] | None = None) -> FitHistory:
    """Adam on the model's own normalised targets (NaN targets are masked), with optional early stopping.

    ``val``: an ``(inputs, outputs)`` pair whose loss is measured after every epoch; with ``patience > 0`` the run
    stops once it has not improved by more than ``min_delta`` for that many epochs, and the weights of the best epoch
    are restored. ``params``: the parameters to optimise (default: all of them), which is how a frozen-trunk fine-tune
    trains only its readout. The loss is the same masked MSE :func:`fit` minimises, in the model's normalised target
    space, so a validation loss and a training loss are the same number of the same kind."""
    import torch
    torch.manual_seed(seed)
    Xn = torch.as_tensor(m.train_inputs(np.asarray(X, float)), dtype=torch.float32)
    T = torch.as_tensor(m.train_targets(np.asarray(Y, float)), dtype=torch.float32)
    mask = torch.isfinite(T)
    T = torch.nan_to_num(T)
    opt = torch.optim.Adam(list(m.module.parameters()) if params is None else list(params), lr=lr,
                           weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    hist = FitHistory()
    use_val = val is not None and patience > 0
    if use_val:
        Xv = torch.as_tensor(m.train_inputs(np.asarray(val[0], float)), dtype=torch.float32)
        Tv = torch.as_tensor(m.train_targets(np.asarray(val[1], float)), dtype=torch.float32)
        val_mask = torch.isfinite(Tv)
        Tv = torch.nan_to_num(Tv)
    best, stale = float("inf"), 0
    best_state = None
    m.module.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Xn), generator=g)
        tot = 0.0
        for i in range(0, len(Xn), batch):
            idx = perm[i:i + batch]
            loss = _batch_loss(m, Xn, T, mask, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        hist.train.append(tot / len(Xn))
        hist.epochs_run = ep + 1
        if progress:
            progress(ep, hist.train[-1])
        if not use_val:
            continue
        v = _full_loss(m, Xv, Tv, val_mask)
        hist.val.append(v)
        if v < best - min_delta:
            best, hist.best_epoch, hist.best_val, stale = v, ep, v, 0
            best_state = copy.deepcopy(m.module.state_dict())
        else:
            stale += 1
            if stale >= patience:
                hist.stopped_early = True
                break
    if best_state is not None:
        m.module.load_state_dict(best_state)
        hist.restored_best = True
    m.module.eval()
    return hist
