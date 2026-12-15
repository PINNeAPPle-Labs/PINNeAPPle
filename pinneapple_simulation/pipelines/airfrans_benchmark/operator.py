"""A learned panel method: the airfoil's boundary carries the field, and the network learns the strengths.

Every entry at the top of the FluidsBench AirfRANS board shares one structural choice: the prediction is assembled from
the body's boundary — a panel method, a boundary-element neural operator, or an operator fed the inviscid panel solution
(see ``docs/guides/fluidsbench_leaderboard_map.md``). Our coordinate network does not have that structure, and the cost
is measured: 3.94 % velocity and 36.95 % wall shear against 0.12 % and 0.41 % of the split leader.

This module gives the campaign that structure without giving up the cheap evaluation the laptop can afford. The field at
any point is

    u(x) = u_pot(x) + Σ_j σ_j · k_source(x, panel_j) + Σ_j γ_j · k_vortex(x, panel_j) + δ(x)

with ``u_pot`` the case's own inviscid panel solution (:func:`~.panel.panel_prior`), the two Green's-function kernels of
the Hess–Smith method (:func:`~.panel.panel_influence`, re-derived in torch so the strengths are differentiable), the
per-panel strengths ``σ``, ``γ`` produced by a small transformer over the contour's own segments, and ``δ`` a point-wise
correction that carries the viscous part the inviscid kernel cannot know.

Two properties set what this can and cannot fix. The kernel is linear in the strengths, so a case is described by
``2·panels`` numbers — 320 of them at the default 160 panels — and what the transformer learns across cases is the map
from a geometry to those numbers. And an inviscid field cannot carry a boundary layer: the wall shear and the drag still
come from ``δ``, which is why the wall-aware readout of :mod:`.model` stays in the loop rather than being replaced here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .features import FEATURE_NAMES, chord, point_features, sample_indices, scaled_targets
from .model import flat_plate_slope, wall_layer_profile
from .panel import PANEL_COUNT, airfoil_contour, panel_prior
from .train import pick_device

__all__ = ["OperatorSpec", "BoundaryOperator", "contour_segments", "segment_tokens", "source_vortex_velocity",
           "case_tensors", "train_operator", "predict_operator", "write_priors", "prior_sidecar",
           "TOKEN_FEATURES", "OPERATOR_ARCHITECTURE"]

#: the per-segment channels the boundary encoder reads, in order
TOKEN_FEATURES = ("x_over_chord", "y_over_chord", "tangent_x", "tangent_y", "normal_x", "normal_y",
                  "length_over_chord", "cos_angle", "sin_angle", "freestream_x", "freestream_y", "log_inlet_velocity")

#: what ``model.pt`` records, so :func:`predict_operator` can rebuild the network
OPERATOR_ARCHITECTURE = "boundary_panel_operator"


@dataclass(frozen=True)
class OperatorSpec:
    """The operator, its budget, and what it is fitted against."""

    panels: int = PANEL_COUNT
    hidden: int = 128
    heads: int = 4
    boundary_layers: int = 2
    width: int = 256
    depth: int = 3
    points_per_case: int = 8192
    pool_points: int = 0
    cases_per_step: int = 2
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    wall_fraction: float = 0.25
    wall_weight: float = 4.0
    band: float = 0.02
    wall_clearance: float = 1e-6
    wall_layer: float = 5e-5
    slope_prior: bool = True
    slope_weight: float = 0.0
    wall_store: str = ""
    grad_clip: float = 1.0
    seed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


def contour_segments(contour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ``(first, second)`` endpoints of every panel of a closed, counter-clockwise contour."""
    contour = np.asarray(contour, float)
    return contour, np.roll(contour, -1, axis=0)


def segment_tokens(contour: np.ndarray, freestream: np.ndarray, inlet_velocity: float,
                   chord_length: float) -> np.ndarray:
    """The encoder's view of one case: what each panel is, where it is, and where the flow comes from.

    The freestream enters as a unit vector plus ``log U∞`` — the case's Reynolds number travels through the inlet speed,
    since the release normalises the chord to one and every case uses the same fluid.
    """
    first, second = contour_segments(contour)
    length = np.linalg.norm(second - first, axis=1)
    length = np.where(length > 0.0, length, 1e-12)
    direction = (second - first) / length[:, None]
    normal = np.stack([direction[:, 1], -direction[:, 0]], axis=1)        # outward on a counter-clockwise contour
    midpoint = 0.5 * (first + second)
    c = max(float(chord_length), 1e-12)
    inlet = max(float(inlet_velocity), 1e-6)
    unit = np.asarray(freestream, float).reshape(2) / inlet
    count = len(first)
    return np.stack([
        midpoint[:, 0] / c, midpoint[:, 1] / c,
        direction[:, 0], direction[:, 1],
        normal[:, 0], normal[:, 1],
        length / c,
        np.full(count, unit[0]), np.full(count, unit[1]),
        np.full(count, unit[0]), np.full(count, unit[1]),
        np.full(count, math.log(inlet)),
    ], axis=1).astype(np.float32)


def source_vortex_velocity(points: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
                           sigma: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """The velocity one piecewise-constant source/vortex sheet induces at ``points``, ``(Q, 2)``.

    The closed forms of :func:`~.panel.panel_influence` written for tensors, so ``sigma`` and ``gamma`` receive
    gradients: ``u = (σ/2π)·ln(r₁/r₂)`` along the panel and ``(σ/2π)·θ`` across it, and the vortex is that pair with the
    components exchanged and one sign flipped. ``points`` is ``(Q, 2)``, the panels ``(M, 2)``, the strengths ``(M,)``.
    """
    length = torch.linalg.vector_norm(second - first, dim=1).clamp_min(1e-12)
    direction = (second - first) / length[:, None]
    normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=1)      # the frame of ``panel_influence``
    offset = points[:, None, :] - first[None, :, :]
    along = torch.einsum("qmj,mj->qm", offset, direction)
    across = torch.einsum("qmj,mj->qm", offset, normal)
    # a point on its own panel has a rounding residue across it whose *sign* decides whether the self-term is +½ or −½;
    # pinning it to −0 is what :func:`~.panel.panel_influence` does, and the two must not disagree on the wall
    across = torch.where(across.abs() < 1e-12, torch.zeros_like(across) - 0.0, across)
    radius1 = torch.sqrt(along ** 2 + across ** 2).clamp_min(1e-30)
    radius2 = torch.sqrt((along - length[None, :]) ** 2 + across ** 2).clamp_min(1e-30)
    logarithm = torch.log(radius1 / radius2)
    theta = torch.atan2(across * length[None, :],
                        along * along + across * across - along * length[None, :])
    two_pi = 2.0 * math.pi
    source_along, source_across = logarithm / two_pi, theta / two_pi
    vortex_along, vortex_across = theta / two_pi, -logarithm / two_pi
    source = torch.stack([direction[None, :, 0] * source_along + normal[None, :, 0] * source_across,
                          direction[None, :, 1] * source_along + normal[None, :, 1] * source_across], dim=-1)
    vortex = torch.stack([direction[None, :, 0] * vortex_along + normal[None, :, 0] * vortex_across,
                          direction[None, :, 1] * vortex_along + normal[None, :, 1] * vortex_across], dim=-1)
    return (source * sigma[None, :, None]).sum(dim=1) + (vortex * gamma[None, :, None]).sum(dim=1)


ENCODER_MODULES = ("embed", "encoder", "strength")
TRUNK_MODULES = ("trunk", "head", "head_slope", "correction_scale")


def component_parameter_counts(model: BoundaryOperator) -> dict[str, int]:
    """The parameter count of each learned component of the operator, split as the methodology record needs it.

    The submission schema wants an integer per component, and splitting only at record time would be a guess: the
    encoder (embedding, transformer layers, strength head) and the correction trunk (MLP, field head, slope head,
    and the correction scale) are counted here from the live model, and an unaccounted module is an error rather
    than a silent contribution to the total."""
    counts = {"boundary-encoder": 0, "correction-trunk": 0}
    for name, tensor in model.named_parameters():
        root = name.split(".")[0]
        if root in ENCODER_MODULES:
            counts["boundary-encoder"] += int(tensor.numel())
        elif root in TRUNK_MODULES:
            counts["correction-trunk"] += int(tensor.numel())
        else:
            raise ValueError(f"the boundary operator has an unaccounted parameter {name!r}")
    return counts


class BoundaryOperator(nn.Module):
    """Contour in, per-panel strengths out, and the field assembled by the two kernels.

    ``forward`` takes the boundary tokens ``(M, F)``, the query features ``(Q, len(FEATURE_NAMES))``, the case's own
    inviscid field ``(Q, 3)``, the panel endpoints ``(M, 2)`` and the unit freestream ``(2,)``, and returns ``(Q, 3)``
    in the network's units: ``u/U∞``, ``v/U∞`` and ``p/U∞²``.

    The strengths start at zero, so an untrained operator returns the case's panel solution and then adds a sheet to it;
    the correction head starts at scale ``exp(−4)``, so the first epochs move the field by percent-level amounts.
    """

    def __init__(self, spec: OperatorSpec | None = None, query_features: int | None = None):
        super().__init__()
        self.spec = spec or OperatorSpec()
        settings = self.spec
        self.query_features = int(query_features or len(FEATURE_NAMES))
        self.embed = nn.Sequential(nn.Linear(len(TOKEN_FEATURES), settings.hidden), nn.SiLU(),
                                   nn.Linear(settings.hidden, settings.hidden))
        layer = nn.TransformerEncoderLayer(settings.hidden, settings.heads,
                                           dim_feedforward=2 * settings.hidden, batch_first=True,
                                           norm_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, settings.boundary_layers, enable_nested_tensor=False)
        self.strength = nn.Linear(settings.hidden, 2)
        nn.init.zeros_(self.strength.weight)
        nn.init.zeros_(self.strength.bias)
        trunk = [nn.Linear(self.query_features + 3, settings.width), nn.SiLU()]
        for _ in range(settings.depth):
            trunk += [nn.Linear(settings.width, settings.width), nn.SiLU()]
        self.trunk = nn.Sequential(*trunk)
        self.head = nn.Linear(settings.width, 3)
        self.head_slope = nn.Linear(settings.width, 2)
        self.correction_scale = nn.Parameter(torch.tensor(-4.0))

    def forward(self, tokens: torch.Tensor, query: torch.Tensor, prior: torch.Tensor, first: torch.Tensor,
                second: torch.Tensor, freestream: torch.Tensor, points: torch.Tensor | None = None,
                heads: bool = False):
        hidden = self.encoder(self.embed(tokens)[None, :, :])[0]
        strengths = self.strength(hidden)
        where = query[:, :2] if points is None else points
        induced = source_vortex_velocity(where, first, second, strengths[:, 0], strengths[:, 1])
        inviscid = prior[:, :2] + induced
        pressure = 0.5 * (torch.sum(freestream ** 2) - torch.sum(inviscid ** 2, dim=1, keepdim=True))
        context = self.trunk(torch.cat([query, inviscid, pressure], dim=1))
        residual = self.head(context) * torch.exp(self.correction_scale)
        outer = inviscid + residual[:, :2]
        # the wall layer: ``U = A(d)·U_outer + (1 − A(d))·s·d`` is exactly no-slip at d = 0 and its first derivative
        # there *is* s, the slope the evaluator reconstructs from the submitted velocity — the same construction the
        # coordinate network uses, now with a slope readout that reads a field the airfoil's own boundary produced
        raw = self.head_slope(context).clamp(-6.0, 6.0)
        if self.spec.slope_prior:
            edge = outer
            law = flat_plate_slope(edge, query[:, 0], torch.exp(query[:, 9]))
            direction = edge / torch.linalg.vector_norm(edge, dim=1, keepdim=True).clamp_min(1e-6)
            slope = law[:, None] * torch.exp(raw) * direction
        else:
            slope = raw
        distance = query[:, 2]
        weight = wall_layer_profile(distance, float(self.spec.wall_layer))[:, None]
        velocity = weight * outer + (1.0 - weight) * slope * distance[:, None]
        prediction = torch.cat([velocity, pressure + residual[:, 2:3]], dim=1)
        return {"prediction": prediction, "slope": slope} if heads else prediction


def prior_sidecar(store: str, case_id: str) -> str:
    """Where a case's inviscid field is cached, once, so training does not recompute it every epoch."""
    return os.path.join(store, f"{case_id}_prior.npy")


def _prior_for(args: tuple[str, str, int, float, bool]) -> tuple[str, str | None]:
    """Write one case's :func:`~.panel.panel_prior` over every native node, and report a failure instead of hiding it."""
    store, case_id, panels, clearance, pressure = args
    target = prior_sidecar(store, case_id)
    if os.path.exists(target):
        return case_id, None
    try:
        with np.load(os.path.join(store, f"{case_id}.npz")) as data:
            features = np.asarray(data["features"], float)
            airfoil = np.asarray(data["airfoil_points"], float)
        values = panel_prior(features, airfoil, panels=panels, pressure=pressure, wall_clearance=clearance)
        np.save(target, np.ascontiguousarray(values, np.float32))
    except Exception as error:                                  # reported per case, never swallowed
        return case_id, f"{type(error).__name__}: {error}"
    return case_id, None


def write_priors(store: str, case_ids: Sequence[str], spec: OperatorSpec | None = None, *, parallel: int = 1,
                 progress=None) -> dict[str, Any]:
    """Cache the inviscid field of every case in the store, one ``<case>_prior.npy`` each.

    The prior is a function of the case's geometry and its freestream alone, so it does not change between epochs and
    it is the most expensive piece of a training step (0.15 s of every 0.46 s, measured on the release). Written once,
    the sample reads rows out of a memory map instead."""
    from concurrent.futures import ProcessPoolExecutor

    spec = spec or OperatorSpec()
    os.makedirs(store, exist_ok=True)
    work = [(store, case_id, spec.panels, spec.wall_clearance, True) for case_id in case_ids]
    started, failures = time.time(), []
    if parallel > 1:
        with ProcessPoolExecutor(max_workers=int(parallel)) as pool:
            for done, (case_id, error) in enumerate(pool.map(_prior_for, work), 1):
                if error:
                    failures.append({"case_id": case_id, "error": error})
                if progress and done % 25 == 0:
                    progress(done, len(work))
    else:
        for done, item in enumerate(work, 1):
            case_id, error = _prior_for(item)
            if error:
                failures.append({"case_id": case_id, "error": error})
            if progress and done % 25 == 0:
                progress(done, len(work))
    return {"cases": len(case_ids), "written": len(case_ids) - len(failures), "failures": failures,
            "seconds": round(time.time() - started, 1)}


#: what a training or inference batch carries, in the order :func:`case_tensors` moves it to the device
BATCH_KEYS = ("tokens", "query", "prior", "points", "first", "second", "freestream", "target", "weight", "slope",
              "wall", "has_slope")

#: the keys that are per *node* (everything else in :data:`BATCH_KEYS` is per case or per panel and is never sampled)
NODE_KEYS = ("query", "prior", "points", "target", "weight", "slope", "wall")

#: the keys that describe the case itself: its boundary, its freestream, its panel endpoints
CASE_KEYS = ("tokens", "first", "second", "freestream", "has_slope")


def _case_inputs(store: str, case_id: str, spec: OperatorSpec,
                 indices: np.ndarray | None = None) -> dict[str, Any]:
    """One case's tokens, query features, inviscid field and targets, for training or inference."""
    with np.load(os.path.join(store, f"{case_id}.npz")) as data:
        features = np.asarray(data["features"], float)
        targets = np.asarray(data["targets"], float)
        airfoil = np.asarray(data["airfoil_points"], float)
        inlet = float(data["inlet_velocity"][0])
    indices = np.arange(len(features)) if indices is None else indices
    take = features[indices]
    contour = airfoil_contour(airfoil, panels=spec.panels)
    first, second = contour_segments(contour)
    tokens = segment_tokens(contour, take[0, 6:8], inlet, chord(airfoil))
    sidecar = prior_sidecar(store, case_id)
    if os.path.exists(sidecar):
        prior = np.asarray(np.load(sidecar, mmap_mode="r")[indices], np.float32)
    else:
        prior = panel_prior(take, airfoil, panels=spec.panels, pressure=True,
                            wall_clearance=spec.wall_clearance).astype(np.float32)
    weight = np.where(np.abs(take[:, 2]) <= spec.band, spec.wall_weight, 1.0).astype(np.float32)
    # the induced velocity of a sheet is two-valued on the sheet itself, so the wall nodes are queried from the fluid
    # side: a wall node sits exactly on the contour, where rounding alone decides between the +σ/2 and −σ/2 limits
    where = np.asarray(take[:, :2], float).copy()
    on_wall = take[:, 5] > 0.5
    if on_wall.any():
        where[on_wall] += spec.wall_clearance * chord(airfoil) * take[on_wall, 3:5]
    wall = take[:, 5] > 0.5
    slope_truth = np.zeros((len(take), 2), np.float32)
    has_slope = 0.0
    if spec.wall_store and os.path.exists(os.path.join(spec.wall_store, f"{case_id}.npz")):
        with np.load(os.path.join(spec.wall_store, f"{case_id}.npz")) as wall_data:
            stored = np.asarray(wall_data["slope"], float)
        if len(stored) == len(features):
            slope_truth = stored[indices].astype(np.float32)
            has_slope = 1.0
    return {"tokens": tokens, "query": point_features(take, airfoil).astype(np.float32), "prior": prior,
            "slope": slope_truth, "wall": wall.astype(np.float32),
            "has_slope": np.array([has_slope], np.float32),
            "points": where.astype(np.float32),
            "first": first.astype(np.float32), "second": second.astype(np.float32),
            "freestream": (take[0, 6:8] / max(inlet, 1e-6)).astype(np.float32),
            "target": scaled_targets(targets[indices], take), "weight": weight, "inlet": inlet, "airfoil": airfoil}


def _to_device(item: dict[str, Any], device: str) -> dict[str, Any]:
    return {key: torch.from_numpy(np.ascontiguousarray(item[key])).to(device) for key in BATCH_KEYS}


def case_tensors(store: str, case_id: str, spec: OperatorSpec, *, indices: np.ndarray | None = None,
                 device: str = "cpu") -> dict[str, Any]:
    """The ``torch`` view of :func:`_case_inputs`, on ``device``."""
    return _to_device(_case_inputs(store, case_id, spec, indices=indices), device)


def _case_size(store: str, case_id: str) -> int:
    with np.load(os.path.join(store, f"{case_id}.npz")) as data:
        return int(len(data["features"]))


def _even_indices(store: str, case_id: str, count: int) -> np.ndarray:
    size = _case_size(store, case_id)
    return np.unique(np.linspace(0, size - 1, num=min(count, size)).astype(int))


def _loss(model: BoundaryOperator, batch: dict[str, Any], parts: dict[str, float] | None = None) -> torch.Tensor:
    heads = model(batch["tokens"], batch["query"], batch["prior"], batch["first"], batch["second"],
                  batch["freestream"], batch["points"], heads=True)
    error = ((heads["prediction"] - batch["target"]) ** 2).mean(dim=1) * batch["weight"]
    total = error.sum() / batch["weight"].sum()
    weight = float(getattr(model.spec, "slope_weight", 0.0))
    on_wall = batch["wall"] > 0.5
    if weight and bool(on_wall.any()):
        # the slope has rms 26 500 and median 6 500 on the release, so a floor on the rms turns this into a
        # tail-weighted MSE; the per-case median is the only floor of the five measured that keeps improving
        truth = batch["slope"][on_wall]
        predicted = heads["slope"][on_wall]
        magnitude = torch.linalg.vector_norm(truth, dim=1)
        # the floor is the middle of the case's own slope distribution, not the smallest value in the sample: a sample
        # that happens to land on the stagnation region has a median near zero, and dividing by it turns one node into
        # 10^24. Half the median plus half the mean is stable on both, and the ratio is clipped so no single node can
        # own the term.
        floor = (0.5 * magnitude.median() + 0.5 * magnitude.mean()).clamp_min(1e-6)
        ratio = ((predicted - truth) / floor).clamp(-1e3, 1e3)
        term = (ratio ** 2).sum(dim=1).mean()
        total = total + weight * term
        if parts is not None:
            parts["slope"] = float(term.detach())
    if parts is not None:
        parts["data"] = float((error.sum() / batch["weight"].sum()).detach())
    return total


def train_operator(store: str, train_ids: Sequence[str], val_ids: Sequence[str], out_dir: str,
                   spec: OperatorSpec | None = None, device: str | None = None, progress=None) -> dict[str, Any]:
    """Fit the operator on whole cases, writing ``model.pt`` and ``training.json``.

    A step is a *set of cases*, not a set of rows: the strengths are per case, so a batch that mixed two cases would
    average two different boundaries into one sheet. ``cases_per_step`` cases are drawn per optimizer step, each at
    ``points_per_case`` nodes, and their per-case losses are averaged.
    """
    spec = spec or OperatorSpec()
    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    device = pick_device(device)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(spec.seed)
    model = BoundaryOperator(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(spec.epochs, 1),
                                                          eta_min=spec.learning_rate / 50)
    validation = [_to_device(_case_inputs(store, case_id, spec, indices=_even_indices(store, case_id, 2048)), device)
                  for case_id in list(val_ids)[:4]]
    # the store is compressed, and re-inflating every case on every epoch is most of a step: a fixed pool per case,
    # built once, turns the epoch into a sampling from memory (``pool_points`` rows a case, resampled each step)
    pools = {}
    if spec.pool_points:
        for case_id in train_ids:
            with np.load(os.path.join(store, f"{case_id}.npz")) as data:
                features = data["features"]
            take = sample_indices(features, spec.pool_points, rng, spec.wall_fraction)
            item = _case_inputs(store, case_id, spec, indices=take)
            pools[case_id] = {"nodes": {key: item[key] for key in NODE_KEYS},
                              "case": {key: item[key] for key in CASE_KEYS}}

    started, history = time.time(), []
    for epoch in range(1, spec.epochs + 1):
        model.train()
        order = rng.permutation(len(train_ids))
        running, stepped, parts_totals = 0.0, 0, {}
        optimizer.zero_grad(set_to_none=True)
        for position, index in enumerate(order, 1):
            case_id = train_ids[index]
            if pools:
                pool = pools[case_id]
                rows = np.sort(rng.choice(len(pool["nodes"]["query"]),
                                          size=min(spec.points_per_case, len(pool["nodes"]["query"])),
                                          replace=False))
                batch = _to_device({**pool["case"], **{key: value[rows] for key, value in pool["nodes"].items()}},
                                   device)
            else:
                with np.load(os.path.join(store, f"{case_id}.npz")) as data:
                    features = data["features"]
                take = sample_indices(features, spec.points_per_case, rng, spec.wall_fraction)
                batch = case_tensors(store, case_id, spec, indices=take, device=device)
            running_parts: dict[str, float] = {}
            loss = _loss(model, batch, running_parts) / spec.cases_per_step
            loss.backward()
            running += float(loss.detach()) * spec.cases_per_step
            for key, value in running_parts.items():
                parts_totals[key] = parts_totals.get(key, 0.0) + value
            if position % spec.cases_per_step == 0 or position == len(order):
                if spec.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                stepped += 1
        schedule.step()
        model.eval()
        with torch.no_grad():
            values = [float(_loss(model, batch)) for batch in validation]
        record = {"epoch": epoch, "train": running / max(len(order), 1),
                  "val": float(np.mean(values)) if values else float("nan"), "steps": stepped,
                  **{f"train_{key}": value / max(len(order), 1) for key, value in parts_totals.items()}}
        history.append(record)
        if progress:
            progress(epoch, spec.epochs, record["train"], record["val"])

    weights = os.path.join(out_dir, "model.pt")
    torch.save({"architecture": OPERATOR_ARCHITECTURE, "spec": spec.as_dict(),
                "state_dict": model.state_dict(), "query_features": model.query_features,
                "token_features": list(TOKEN_FEATURES), "features": list(FEATURE_NAMES),
                "targets": ["u/Uinf", "v/Uinf", "p/Uinf2"]}, weights)
    summary = {**spec.as_dict(), "architecture": OPERATOR_ARCHITECTURE, "device": device,
               "parameters": int(sum(p.numel() for p in model.parameters())),
               "component_parameters": component_parameter_counts(model),
               "train_cases": len(train_ids), "validation_cases": len(val_ids),
               "final_val_mse": history[-1]["val"] if history else float("nan"), "history": history,
               "weights_sha256": hashlib.sha256(open(weights, "rb").read()).hexdigest(),
               "seconds": round(time.time() - started, 1)}
    with open(os.path.join(out_dir, "training.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    return summary


def predict_operator(store: str, weights: str, case_ids: Sequence[str], entry_dir: str, *,
                     chunk: int = 65536, device: str | None = None, progress=None) -> dict[str, Any]:
    """Write ``<entry>/predictions/<case_id>.npz`` — the same four native arrays :mod:`.predict` writes."""
    device = pick_device(device)
    payload = torch.load(weights, map_location="cpu", weights_only=False)
    if payload.get("architecture") != OPERATOR_ARCHITECTURE:
        raise ValueError(f"{weights} is not a {OPERATOR_ARCHITECTURE} checkpoint")
    settings = payload["spec"]
    spec = OperatorSpec(**{item.name: settings[item.name] for item in fields(OperatorSpec) if item.name in settings})
    model = BoundaryOperator(spec, query_features=payload.get("query_features"))
    model.load_state_dict(payload["state_dict"])
    model.eval().to(device)
    out_dir = os.path.join(entry_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    started, written = time.time(), []
    for done, case_id in enumerate(case_ids, 1):
        with np.load(os.path.join(store, f"{case_id}.npz")) as data:
            size = int(len(data["features"]))
            airfoil = np.asarray(data["airfoil_points"], float)
            inlet = float(data["inlet_velocity"][0])
            points = np.asarray(data["features"][:, :2], float)
        pieces = []
        with torch.no_grad():
            for start in range(0, size, chunk):
                indices = np.arange(start, min(start + chunk, size))
                batch = case_tensors(store, case_id, spec, indices=indices, device=device)
                pieces.append(model(batch["tokens"], batch["query"], batch["prior"], batch["first"], batch["second"],
                                    batch["freestream"], batch["points"]).cpu().numpy())
        scaled = np.concatenate(pieces, axis=0).astype(np.float64)
        np.savez_compressed(os.path.join(out_dir, f"{case_id}.npz"),
                            velocity=scaled[:, :2] * inlet, pressure=scaled[:, 2] * inlet ** 2,
                            internal_points=points, airfoil_points=np.asarray(airfoil, np.float64))
        written.append(case_id)
        if progress:
            progress(done, len(case_ids))
    record = {"weights": os.path.abspath(weights), "cases": len(written), "device": device,
              "seconds": round(time.time() - started, 1)}
    with open(os.path.join(entry_dir, "predict.json"), "w") as handle:
        json.dump(record, handle, indent=1)
    return record
