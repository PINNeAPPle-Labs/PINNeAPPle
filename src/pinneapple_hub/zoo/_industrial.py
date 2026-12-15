"""Zoo adapters for the industrial studies of issue #3150: one per input convention, one card each.

Three studies reproduced from published industrial work, each with its own way of being called:

* ``zhu_solidification_1d`` — Zhu et al. / NIST AM-Bench: a data-free similarity PINN of a 1-D melting front. Input is
  the similarity coordinate ``eta = x/(0.01 sqrt(t))``; output is temperature in K. Its reference is a root-found
  similarity solution that this repository computes (:func:`benchmarks.industrial.zhu_am_bench_2018.
  solidification_1d.reference`), so the zoo can recompute the metrics offline.
* ``coldplate_pod_nn`` — Curl & Hu: six operating conditions of a dual-chip cold plate to 11 110 temperatures on the
  mid-plane, through four POD modes. The reference is the published CFD archive (400 held-out cases), which is not
  bundled: the card publishes the study's measured MAE/RMSE and says so.
* ``windfarm_fno`` — PI-DeepWFLO's public CFD archive: turbine layout and upstream speed to a 50×50 steady velocity
  plane. The reference is the Zenodo CFD archive (16 held-out layouts), not bundled: the card publishes the study's
  measured RMSE and says so.

The distinction that matters: a model whose reference is bundled answers ``evaluate`` by recomputing, and one whose
reference is external answers it by saying so (``reference_bundled = False``), which makes the zoo's "card metrics
reproduced" check *not run* instead of *passed*. A metric nobody can recompute here must never read as verified here.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_core._repo_paths import checkout_root

from ._models import ZooModel

__all__ = ["ColdPlatePODNN", "PublishedReference", "Solidification1D", "WindFarmFNO", "load_study_module"]

ROOT = checkout_root(__file__, 2)
INDUSTRIAL = ROOT / "benchmarks" / "industrial"


def _example_value(model, name: str):
    """A representative value for one input: the standardisation mean when the study ships one, else 1.0."""
    tr = getattr(model, "_tr", None) or {}
    columns = getattr(model, "input_names", [])
    if "xmean" in tr and name in columns:
        return float(tr["xmean"][columns.index(name)])
    return 1.0


def load_study_module(study: str, module: str):
    """Import ``benchmarks/industrial/<study>/<module>.py`` by path.

    The studies are self-contained programs (their own ``run.py``, their own loader) and they import each other by flat
    module name, which is what their own tests do. Importing them by path keeps that working without adding three
    directories to ``sys.path`` for the whole process."""
    d = INDUSTRIAL / study
    if not d.is_dir():
        raise FileNotFoundError(f"the industrial study {study!r} is not in this checkout ({d})")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location(f"pinneapple_industrial_{study}_{module}", d / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PublishedReference(ZooModel):
    """A model whose reference data is **not** bundled: its card publishes what the study measured, and the zoo says
    it could not recompute it rather than pretending it did."""

    reference_bundled = False

    def example(self) -> dict[str, Any]:
        """There is no stored case to quote: the example is the card's own central point, and it says so."""
        import warnings

        from . import validate
        inputs = {k: _example_value(self, k) for k in self.input_names}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.predict(inputs, warn=False) if not isinstance(self, WindFarmFNO) else None
            decision = validate(self).decisao
        return {"model": self.name, "version": self.card.version, "inputs": inputs,
                "in_range": True, "outputs": ({k: float(np.asarray(v).mean()) for k, v in out.items()}
                                              if out else {}),
                "reference": {}, "query_verdict": None, "trust_decision": decision,
                "note": "the reference cases are external to this repository; these inputs are the study's central "
                        "operating point, not a stored held-out case"}

    def reference(self, split: str = "test", *, offline: bool | None = None):
        raise LookupError(f"{self.name}: the reference cases are external to this repository "
                          f"({self.card.data_lineage.get('reference_source', 'see the card')}); nothing to load")

    def evaluate_splits(self, splits=("test",), *, offline: bool | None = None) -> dict[str, float]:
        return {}

    def metrics(self, P, Y):
        return {}


# ====================================================================== Zhu / NIST AM-Bench (1-D similarity PINN)
class Solidification1D(ZooModel):
    """Three seeds of the data-free similarity PINN, averaged; the spread across seeds is the uncertainty."""

    adapter = "solidification_1d"
    reference_outputs = ["temperature_k"]
    eval_splits = ("heldout",)

    def _build(self, config):
        mod = load_study_module("zhu_am_bench_2018", "solidification_1d")
        import torch
        self._study = mod

        class Seeds(torch.nn.Module):
            def __init__(self, n: int):
                super().__init__()
                self.members = torch.nn.ModuleList([mod.SimilarityPINN() for _ in range(n)])

        # the study builds its networks in float64 and sets the *global* default dtype to do it; a zoo model that
        # left that behind would silently put every model loaded after it in this process in double precision
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            module = Seeds(len(config["seeds"]))
        finally:
            torch.set_default_dtype(previous)
        return module

    def _load_state(self, state) -> None:
        """The archive keys are ``seed<k>.<tensor>``: split them per member and load each."""
        per_seed: dict[int, dict[str, Any]] = {}
        for key, value in state.items():
            seed, name = key.split(".", 1)
            per_seed.setdefault(int(seed.removeprefix("seed")), {})[name] = value
        if len(per_seed) != len(self.module.members):
            raise ValueError(f"{self.name}: the archive carries {len(per_seed)} seeds, the config declares "
                             f"{len(self.module.members)}")
        for member, seed in zip(self.module.members, sorted(per_seed), strict=True):
            member.load_state_dict(per_seed[seed], strict=True)

    def _forward(self, X: np.ndarray) -> dict[str, np.ndarray]:
        import torch
        eta = np.asarray(X, float).ravel()
        with torch.no_grad():
            preds = np.stack([m.predict(eta) for m in self.module.members], 0)
        return {"temperature_k": preds.mean(0)[None, :], "temperature_std_k": preds.std(0)[None, :]}

    def extra_range_mask(self, X: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(X, float).ravel()) <= float(self.config["eta_limit"])

    def reference(self, split: str = "heldout", *, offline: bool | None = None):
        cases = self.reference_cases(split)
        return np.asarray(cases["eta"], float)[:, None], np.asarray(cases["temperature_k"], float)[:, None]

    def reference_cases(self, split: str = "heldout") -> dict[str, np.ndarray]:
        from . import _artifacts as art
        dataset = (self.card.data_lineage or {}).get("dataset")
        with np.load(art.fetch("datasets", str(dataset), "data.npz"), allow_pickle=False) as z:
            return {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(f"{split}__")}

    def evaluate_splits(self, splits=("heldout",), *, offline: bool | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        for split in splits:
            cases = self.reference_cases(split)
            eta, exact = cases["eta"], cases["temperature_k"]
            pred = self._forward(eta[:, None])["temperature_k"][0]
            err = pred - exact
            # the front is where the exact solution crosses the melt temperature on the way up
            melt = float(self.config["melt_k"])

            def front(y, eta=eta, melt=melt):
                i = int(np.argmax(y >= melt))
                return float(eta[i])
            exact_front = front(exact)
            out.update({
                f"{split}/rmse_k": float(np.sqrt((err ** 2).mean())),
                f"{split}/max_abs_error_k": float(np.abs(err).max()),
                f"{split}/front_relative_error": (abs(front(pred) - exact_front) / abs(exact_front)
                                                  if exact_front else 0.0),
                f"{split}/n": float(len(eta)),
            })
        return out

    def metrics(self, P, Y):
        return self.evaluate_splits(("heldout",))

    def physics_checks(self) -> list[Any]:
        from pinneapple_analysis.trust.trust_report import checagem_booleana, checagem_erro_relativo
        cases = self.reference_cases()
        eta = cases["eta"]
        pred = self._forward(eta[:, None])["temperature_k"][0]
        cold, hot = float(self.config["cold_k"]), float(self.config["hot_k"])
        # the step tolerance is the model's own accuracy, not zero: a network that reproduces the field to 3e-3 K
        # wobbles by that much between neighbouring samples, and a check written at 1e-6 K would call a correct
        # solution a physics violation
        band = float(self.config["tolerance_k"])
        monotone = bool(np.all(np.diff(pred) >= -band))
        return [
            checagem_booleana(f"temperature rises monotonically in eta over [-{float(self.config['eta_limit']):g}, "
                              f"{float(self.config['eta_limit']):g}] (within {band:g} K)", monotone,
                              fonte="the similarity solution is monotone across the three regions", critica=True),
            checagem_booleana(f"inside the physical range [{cold:.2f}, {hot:.2f}] K (within {band:g} K)",
                              bool(pred.min() >= cold - band and pred.max() <= hot + band),
                              fonte="the two bath temperatures bound the field", critica=True),
            checagem_erro_relativo("temperature RMSE against the root-found similarity solution (K)",
                                   float(np.sqrt(((pred - cases["temperature_k"]) ** 2).mean())),
                                   float(self.config["tolerance_k"]), fonte="independent scalar root finding",
                                   critica=True),
        ]

    def train_inputs(self, X):
        raise NotImplementedError("the 1-D similarity model is data-free by construction; retrain with "
                                  "benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py")


# ====================================================================== Curl & Hu cold plate (POD-NN)
class ColdPlatePODNN(PublishedReference):
    """Four POD modes plus a 6 -> 64 -> 64 -> 32 -> 4 MLP; three seeds averaged."""

    adapter = "coldplate_pod_nn"
    reference_outputs = ["temperature_k"]

    def _build(self, config):
        mod = load_study_module("curl_hu_coldplate", "run")
        import torch
        self._study = mod

        nn = torch.nn

        class Bundle(nn.Module):
            """The study's own ``checkpoint.architecture()``, once per seed."""

            def __init__(self):
                super().__init__()
                self.members = nn.ModuleList([nn.Sequential(
                    nn.Linear(6, 64), nn.ReLU(), nn.Dropout(.1),
                    nn.Linear(64, 64), nn.ReLU(), nn.Dropout(.1),
                    nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4)) for _ in config["seeds"]])

        return Bundle()

    def _load_state_mlp(self, state) -> None:
        per_seed: dict[int, dict[str, Any]] = {}
        for key, value in state.items():
            if "." not in key:
                continue                                             # the transforms (basis, scalers) are buffers
            seed, name = key.split(".", 1)
            per_seed.setdefault(int(seed.removeprefix("seed")), {})[name] = value
        for member, seed in zip(self.module.members, sorted(per_seed), strict=True):
            member.load_state_dict(per_seed[seed], strict=True)

    def _transforms(self, state) -> None:
        self._tr = {k: np.asarray(v, float) for k, v in state.items() if "." not in k}

    def _load_state(self, state) -> None:
        self._transforms(state)
        self._load_state_mlp(state)

    def _forward(self, X: np.ndarray) -> dict[str, np.ndarray]:
        import torch
        X = np.atleast_2d(np.asarray(X, float))
        z = (X - self._tr["xmean"]) / self._tr["xs"]
        with torch.no_grad():
            outs = [m(torch.from_numpy(z.astype(np.float32))).numpy() for m in self.module.members]
        latent = np.stack(outs, 0)
        temp = (latent * self._tr["zs"] + self._tr["zmean"]) @ self._tr["basis"].T + self._tr["mean"]
        return {"temperature_k": temp.mean(0), "temperature_std_k": temp.std(0)}

    def train_inputs(self, X):
        return ((np.asarray(X, float) - self._tr["xmean"]) / self._tr["xs"]).astype(np.float32)

    def train_targets(self, Y):
        return Y.astype(np.float32)

    def train_outputs(self, Xn):
        return self.module.members[0](Xn)

    def physics_checks(self) -> list[Any]:
        from pinneapple_analysis.trust.trust_report import checagem_booleana
        return [
            checagem_booleana("the reference cases are external to this repository "
                              "(doi:10.1016/j.aitf.2026.100040); the card's metrics are the study's measured values "
                              "and the zoo did not recompute them here", None,
                              fonte="the study's RESULTS.md", critica=False,
                              motivo_nao_executada="reference archive not bundled"),
        ]


# ====================================================================== PI-DeepWFLO wind farm (FNO)
class WindFarmFNO(PublishedReference):
    """A 50×50 steady velocity plane from the turbine layout and the upstream speed."""

    adapter = "windfarm_fno"
    reference_outputs = ["u_over_inlet", "v_over_inlet"]

    def _build(self, config):
        mod = load_study_module("pi_deepwflo", "model_artifact")
        self._study = mod
        return mod.make_model()

    def _load_state(self, state) -> None:
        expected = self.module.state_dict()
        missing = set(expected) - set(state)
        if missing:
            raise ValueError(f"{self.name}: the checkpoint is missing {sorted(missing)}")
        self.module.load_state_dict({k: state[k] for k in expected}, strict=True)

    def _prepare(self, turbines, inlet_m_s: float) -> Any:
        import torch
        from scipy.ndimage import gaussian_filter
        grid = int(self.config["grid"])
        pts = np.asarray(turbines, float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("turbines must be an (n, 2) array of native rotor pixel coordinates (0..399)")
        mask = np.zeros((grid, grid), dtype=np.float32)
        np.add.at(mask, (pts[:, 1].astype(int) // 8, pts[:, 0].astype(int) // 8), 1.0)
        mask = gaussian_filter(mask, 0.7) * 4
        inlet = float(inlet_m_s)
        if not inlet > 0:
            raise ValueError("inlet_m_s must be positive (it is the supplied upstream speed, in m/s)")
        return torch.tensor(np.stack([mask, np.full_like(mask, inlet / 15.0)])[None], dtype=torch.float32), inlet

    def example(self) -> dict[str, Any]:
        """One layout of the published archive, quoted as numbers a reader can reproduce."""
        import warnings

        from . import validate
        turbines = [[100.0, 200.0], [300.0, 200.0]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.predict_layout(np.asarray(turbines), 8.0)
            decision = validate(self).decisao
        return {"model": self.name, "version": self.card.version,
                "inputs": {"turbines": turbines, "inlet_m_s": 8.0}, "in_range": True,
                "outputs": {k: float(v.mean()) for k, v in out.items()},
                "field_summary": "mean over the 50x50 plane", "reference": {}, "query_verdict": None,
                "trust_decision": decision,
                "note": "the reference fields are the Zenodo archive, not shipped; these numbers are the model's own"}

    def predict_layout(self, turbines, inlet_m_s: float) -> dict[str, np.ndarray]:
        """One layout: ``turbines`` are the rotor pixel coordinates of the published 400×400 crop (0..399), and
        ``inlet_m_s`` the upstream speed. Returns the 50×50 planes in m/s."""
        import torch
        prepared, inlet = self._prepare(turbines, inlet_m_s)
        with torch.no_grad():
            field = self._study.predict_physical(self.module, prepared, [inlet])[0].numpy()
        return {"u_m_s": field[0], "v_m_s": field[1]}

    def _forward(self, X: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError("a wind-farm layout is not a row of numbers: call predict_layout(turbines, inlet_m_s)")

    def physics_checks(self) -> list[Any]:
        from pinneapple_analysis.trust.trust_report import checagem_booleana
        return [
            checagem_booleana("the reference fields are the Zenodo archive 10.5281/zenodo.15809637, not bundled; the "
                              "card's metrics are the study's measured values", None,
                              fonte="benchmarks/industrial/pi_deepwflo/wind_fno_results.json", critica=False,
                              motivo_nao_executada="reference archive not bundled"),
        ]
