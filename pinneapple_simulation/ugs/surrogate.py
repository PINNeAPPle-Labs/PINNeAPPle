"""The UGS surrogate: the dense FNO-3D of the library trained on the scenario dataset (#1082, dense path).

The programme replaces a reservoir simulator with a neural operator (Sirota et al., arXiv 2509.21485). The harness
that this module plugs into -- the scenario dataset, the tank baseline and the ruler -- is in
:mod:`pinneapple_simulation.ugs.benchmark`; the operator is the library's :class:`~pinneapple_neural.architectures.
neural_operators.fno.FNO3d`, unchanged.

**This is the dense path on purpose.** The factorised spectral weights of #1084 (CP, Tucker, tensor-train) and the
Sobolev H1 loss are a *memory* optimisation for grids too large for the dense operator. They change what fits, not
what the benchmark measures, so the benchmark runs first on the operator that already exists and the factorised
weights are justified afterwards by the size at which the dense one stops fitting.

What the surrogate maps
-----------------------
One scenario is four season parameters -- the injection bottom-hole pressure, the withdrawal bottom-hole pressure,
the spatial gradient of the withdrawal pressure and the number of wells shut in -- and the reference answer is the
pressure field over the whole season, ``(n_t, n_y, n_x)``. The operator therefore sees a field with the four
parameters broadcast as channels and the time axis as its first spatial axis::

    (batch, 4, n_t, n_y, n_x) -> (batch, 1, n_t, n_y, n_x)

The period durations are fixed in the dataset (:data:`~pinneapple_simulation.ugs.benchmark.DAYS_INJECTION` and
friends) exactly so that every scenario shares one time axis; a surrogate cannot learn a season whose length changes
per sample.

The wells
---------
The operator predicts the **field**. The bottom-hole pressure of a well is that field read at the well's own cell,
and its rate follows from the same Peaceman inflow the tank baseline uses, with the reservoir pressure taken at the
well instead of the field average. That is a hybrid, and it is stated rather than hidden: the surrogate is compared
on the field it actually predicts, and its well errors inherit the Peaceman model's shape.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from pinneapple_neural.architectures.neural_operators.fno import FNO3d

__all__ = [
    "FEATURES",
    "UGSSurrogate",
    "build_arrays",
    "predict_surrogate",
    "scenario_features",
    "train_surrogate",
]

#: The four season parameters the operator reads, in the order of the channel axis.
FEATURES = ("withdrawal_bhp", "injection_bhp", "gradient", "wells_shut")


def scenario_features(dataset: Any) -> np.ndarray:
    """The four season parameters of every scenario, ``(n_scenarios, 4)``, recovered from the schedules.

    They are read back from the schedule rather than stored on :class:`Scenario` so the dataset format does not grow
    a second copy of what the schedule already says. The withdrawal pressure varies across the field by
    ``gradient * x`` with ``x`` in ``[-1, 1]``, so the lowest control is ``withdrawal_bhp - gradient`` and the
    gradient is half the spread; a scenario that shuts every well has no withdrawal control and reports the
    injection pressure instead, with zero spread.
    """
    model = dataset.model
    rows = []
    for scenario in dataset.scenarios:
        injection = next((p for p in scenario.schedule.periods if p.label == "injection"), None)
        withdrawal = next((p for p in scenario.schedule.periods if p.label == "withdrawal"), None)
        inject_values = [c.value for c in (injection.controls.values() if injection else [])]
        withdraw_values = [c.value for c in (withdrawal.controls.values() if withdrawal else [])]
        injection_bhp = float(np.mean(inject_values)) if inject_values else float(model.p0)
        if withdraw_values:
            withdrawal_bhp = float(np.min(withdraw_values))
            gradient = float((np.max(withdraw_values) - np.min(withdraw_values)) / 2.0)
            shut = len(model.wells) - len(withdraw_values)
        else:
            withdrawal_bhp, gradient, shut = injection_bhp, 0.0, len(model.wells)
        rows.append([withdrawal_bhp, injection_bhp, gradient, float(shut)])
    return np.asarray(rows, dtype=np.float32)


@dataclass(frozen=True)
class _Arrays:
    """The tensors the operator trains on, plus the scales that make them learnable."""

    features: np.ndarray          # (n_scen, 4)
    fields: np.ndarray            # (n_scen, n_t, n_y, n_x) [Pa]
    feature_mean: np.ndarray      # (4,)
    feature_scale: np.ndarray     # (4,)
    field_mean: float
    field_scale: float
    shape: tuple[int, ...]        # the areal grid (n_y, n_x)


def build_arrays(dataset: Any) -> _Arrays:
    """Turn a :class:`~pinneapple_simulation.ugs.benchmark.ScenarioDataset` into training tensors.

    The field is reshaped from the flat cell axis to the grid's ``(n_y, n_x)``; the grid flattens in C order, which
    is the order ``CartesianGrid`` builds. Each feature is centred and scaled by its own standard deviation (a
    feature that never varies keeps a scale of 1 rather than dividing by zero), and the pressure by its own.
    """
    spatial = tuple(int(s) for s in dataset.model.grid.shape if int(s) > 1)
    if len(spatial) != 2:
        raise ValueError(f"this surrogate is for an areal model; the grid is {dataset.model.grid.shape}")
    pressure = np.asarray(dataset.pressure, dtype=np.float32)
    fields = pressure.reshape(pressure.shape[0], pressure.shape[1], *spatial)
    features = scenario_features(dataset)
    feature_mean = features.mean(axis=0)
    feature_scale = features.std(axis=0)
    feature_scale[feature_scale == 0.0] = 1.0
    field_mean = float(fields.mean())
    field_scale = float(fields.std()) or 1.0
    return _Arrays(features=features, fields=fields, feature_mean=feature_mean, feature_scale=feature_scale,
                   field_mean=field_mean, field_scale=field_scale, shape=spatial)


class _ScenarioDataset:
    """``{"x": (4, n_t, n_y, n_x), "y": (1, n_t, n_y, n_x)}`` per scenario, the shape the trainers expect."""

    def __init__(self, arrays: _Arrays, index: np.ndarray) -> None:
        import torch

        x = (arrays.features[index] - arrays.feature_mean) / arrays.feature_scale          # (n, 4)
        y = (arrays.fields[index] - arrays.field_mean) / arrays.field_scale                # (n, n_t, n_y, n_x)
        n, n_t, n_y, n_x = y.shape
        self.x = torch.tensor(x, dtype=torch.float32).reshape(n, 4, 1, 1, 1).expand(n, 4, n_t, n_y, n_x).contiguous()
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.n = int(n)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"x": self.x[index], "y": self.y[index]}


@dataclass
class UGSSurrogate:
    """A trained operator plus what it needs to answer in the field's own units."""

    model: Any
    arrays: _Arrays
    config: dict[str, Any]
    train_seconds: float = 0.0
    n_train: int = 0

    def fields(self, dataset: Any) -> np.ndarray:
        """The predicted pressure field, ``(n_scen, n_t, n_cells)`` [Pa], on the dataset's own cell order.

        The *training* scales are used to normalise the inputs and to bring the output back to pascals, never the
        scales of the dataset being predicted: a mean and a standard deviation taken over the test scenarios would let
        the answer see the set it is being scored on, which is the one thing a held-out score may not do.
        """
        import torch

        arrays = build_arrays(dataset)
        scaled = _Arrays(features=arrays.features, fields=arrays.fields,
                         feature_mean=self.arrays.feature_mean, feature_scale=self.arrays.feature_scale,
                         field_mean=self.arrays.field_mean, field_scale=self.arrays.field_scale, shape=arrays.shape)
        batch = _ScenarioDataset(scaled, np.arange(dataset.n_scenarios))
        self.model.eval()
        with torch.no_grad():
            prediction = self.model(batch.x).y.cpu().numpy()[:, 0]
        pressure = prediction * self.arrays.field_scale + self.arrays.field_mean
        return pressure.reshape(dataset.n_scenarios, pressure.shape[1], -1)


def train_surrogate(
    dataset: Any,
    *,
    epochs: int = 400,
    modes: int = 6,
    width: int = 16,
    layers: int = 2,
    batch_size: int = 4,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "cpu",
    split: str = "train",
) -> UGSSurrogate:
    """Train the dense FNO-3D on one split of the dataset and return it with its scales.

    The trainer is the library's :class:`~pinneapple_neural.trainer.Trainer`, not a loop written here: it already
    carries the checkpointing, the early stopping and the metrics this package standardises on.
    """
    import torch
    from torch.utils.data import DataLoader

    from pinneapple_neural.trainer import TrainConfig, Trainer

    torch.manual_seed(int(seed))
    arrays = build_arrays(dataset)
    index = np.asarray(dataset.indices(split) or list(range(dataset.n_scenarios)), dtype=int)
    if index.size < 2:
        raise ValueError(f"the split {split!r} has {index.size} scenarios; a surrogate needs at least 2")
    train = _ScenarioDataset(arrays, index)

    n_t, n_y, n_x = arrays.fields.shape[1], arrays.fields.shape[2], arrays.fields.shape[3]
    model = FNO3d(in_channels=len(FEATURES), out_channels=1, width=int(width), modes1=int(modes),
                  modes2=int(modes), modes3=int(modes), layers=int(layers), use_grid=True)

    def loss_fn(_model, y_hat, batch):
        return torch.mean((y_hat - batch["y"]) ** 2)

    loader = DataLoader(train, batch_size=int(batch_size), shuffle=True)
    trainer = Trainer(model, loss_fn=loss_fn)
    started = time.perf_counter()
    trainer.fit(loader, None, TrainConfig(epochs=int(epochs), lr=float(lr), device=device))
    seconds = time.perf_counter() - started

    surrogate = UGSSurrogate(model=model, arrays=arrays, train_seconds=seconds, n_train=int(index.size),
                             config={"epochs": int(epochs), "modes": int(modes), "width": int(width),
                                     "layers": int(layers), "batch_size": int(batch_size), "lr": float(lr),
                                     "seed": int(seed), "split": split, "device": device,
                                     "grid": [n_t, n_y, n_x]})
    return surrogate


def predict_surrogate(surrogate: UGSSurrogate, dataset: Any) -> dict[str, Any]:
    """The surrogate's answer in the shape :func:`~pinneapple_simulation.ugs.benchmark.metrics` reads.

    The field comes from the operator. A well's bottom-hole pressure is that field at the well's cell, and its rate
    follows the same Peaceman inflow the tank baseline uses, with the reservoir pressure now taken at the well
    rather than at the field average -- so the well numbers are as good as the predicted field where it matters.
    """
    from .wells import operating_point

    model = dataset.model
    sim = model.simulator()
    spatial = tuple(int(s) for s in model.grid.shape if int(s) > 1)
    pressure = surrogate.fields(dataset)
    grid_pressure = pressure.reshape(dataset.n_scenarios, pressure.shape[1], *spatial)

    rates = {w.name: np.zeros((dataset.n_scenarios, len(dataset.times_days))) for w in model.wells}
    bhps = {w.name: np.zeros((dataset.n_scenarios, len(dataset.times_days))) for w in model.wells}
    for w in model.wells:
        i, j = np.unravel_index(w.cell, spatial)
        at_well = grid_pressure[:, :, i, j]
        bhps[w.name][:] = at_well
        for s, scenario in enumerate(dataset.scenarios):
            for step in range(1, len(dataset.times_days)):
                p = float(at_well[s, step])
                controls = scenario.schedule.controls_at(dataset.times_days[step] - 1e-9)
                mobility = float(model.fluid.index(p) / model.fluid.mu(p))
                q, bhp, _ = operating_point(w, controls.get(w.name), p, mobility, 0.0, sim.wi[w.name])
                rates[w.name][s, step] = q * 86400.0
                if controls.get(w.name) is not None and controls[w.name].mode != "bhp":
                    bhps[w.name][s, step] = bhp
    return {"pressure": pressure, "well_rate": rates, "well_bhp": bhps, "mass_balance_error": float("nan")}
