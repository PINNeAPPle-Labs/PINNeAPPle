"""Three physics families whose ground truth is an exact solution, generated here so a run can be repeated bit for bit.

A surrogate benchmark is only as good as the reference it scores against. Using a solver makes the reference a second
model; using a published corpus makes the run depend on a download and on somebody else's split. These three families
avoid both: each one is a closed-form solution of a PDE that this module evaluates, so the field is exact to double
precision, the cost of a case is milliseconds, and the split is declared here instead of inherited.

===========================  ==========================  ====================================================
family                       physics                     exact solution
===========================  ==========================  ====================================================
``wing``                     potential flow past a      Joukowski conformal map ``z = zeta + a^2/zeta``, with
                             parametric airfoil          the Kutta condition fixing the circulation
``slab``                     steady conduction in a      separation of variables, one boundary mode
                             rectangular plate
``sources``                  conduction from three       superposition of logarithms, plus a linear background
                             line heat sources
===========================  ==========================  ====================================================

What each family is asked to test, which is why these three and not three of the same thing:

* **geometry generalisation** — every family varies the *shape* between cases, and the split holds whole geometries
  out (two operating conditions of one body never land on opposite sides), so a held-out number is a statement about
  a shape the model never saw.
* **condition generalisation** — every family also varies an operating condition, and the split keeps one condition
  value out of training, so interpolation (seen condition, unseen shape) and extrapolation (unseen condition, unseen
  shape) are scored apart instead of averaged together.
* **mesh independence** — the samples are point clouds, and each family can be re-sampled at a different density from
  the same closed form, so a model can be scored on a query set it never trained on.

The fields are the ones a VeriPhysics bundle can carry: ``velocity_x``/``velocity_y``/``pressure`` for the flow and
``temperature``/``heat_flux_x``/``heat_flux_y`` for the conduction cases, with units declared per family.

The **design vector** a case carries is everything about it that is not its shape: the operating conditions, the
material constants, and the parameters that set the magnitude of the field. The shape itself is never handed over — it
is only in the point cloud, which is the whole point of the exercise. A parameter that scales the field and is *not*
readable anywhere would make the reference ambiguous and every model equally wrong, for a reason that has nothing to do
with the models being compared; so speed, conductivity, amplitude, the plate's boundary mode and the source strengths
are design channels, and the geometry is the cloud.

That rule is why the ``sources`` family's samples carry a collar of points around every source: the interior of a plate
looks the same whatever the sources are doing, so without the collar the layout would be in neither the cloud nor the
design vector, and the case would be unanswerable. It is also the rule to check a family against before believing its
numbers — the first draft of this module broke it for two of the three, and every architecture scored a relative L2
above 1, which is worse than predicting the mean.

    >>> from pinneapple_arena.fieldbench.physics_corpus import build_family
    >>> data = build_family("wing", n_geometries=8, n_conditions=4)      # doctest: +SKIP
    >>> sorted(data.splits)                                             # doctest: +SKIP
    ['test', 'test_extrapolation', 'train', 'val']
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .protocol import FieldDataset, FieldSample

__all__ = ["FamilySpec", "FAMILIES", "family", "build_family", "evaluate_on_grid"]


@dataclass(frozen=True)
class FamilySpec:
    """One family: what it solves, what a case carries, and the error a surrogate is asked to reach on it."""

    name: str
    description: str
    fields: tuple[str, ...]
    units: dict[str, str]
    coordinates: dict[str, str]
    design: tuple[str, ...]             #: the operating conditions and material constants a model may read
    shape: tuple[str, ...]              #: the geometric parameters — recorded, never handed to the model
    tolerance: float                    #: relative L2 a surrogate is asked to reach on this family
    draw: Callable[[np.random.Generator], dict[str, Any]]
    conditions: Callable[[dict[str, Any], int], dict[str, Any]]
    points: Callable[[dict[str, Any], np.random.Generator, str], np.ndarray]
    solve: Callable[[dict[str, Any], dict[str, Any], np.ndarray], np.ndarray]


# ================================================================================================ family 1: wing
def _wing_draw(rng: np.random.Generator) -> dict[str, Any]:
    """A Joukowski airfoil: camber from the circle's offset along the chord, thickness from its offset across."""
    return {"camber": float(rng.uniform(0.0, 0.10)),
            "thickness": float(rng.uniform(0.03, 0.11)),
            "speed": float(rng.uniform(20.0, 60.0))}


def _wing_conditions(geometry: dict[str, Any], index: int) -> dict[str, Any]:
    """Four angles of attack over -4..12 degrees; the last one is the condition held out for extrapolation."""
    angles = (-4.0, 2.0, 6.0, 12.0)
    return {"aoa": angles[index % len(angles)], "speed": geometry["speed"]}


def _joukowski(geometry: dict[str, Any]) -> tuple[complex, float, float]:
    """Centre and radius of the circle whose image is the airfoil, and the Kutta angle ``beta``."""
    a = 1.0
    centre = complex(-geometry["camber"] * a, geometry["thickness"] * a)
    radius = float(np.hypot(a + geometry["camber"] * a, geometry["thickness"] * a))
    beta = float(np.arcsin(geometry["thickness"] * a / radius))
    return centre, radius, beta


def _zeta_from_z(z: np.ndarray, centre: complex, radius: float) -> np.ndarray:
    """The preimage of ``z`` under ``zeta + 1/zeta`` that lies outside the circle (the other root is inside it).

    The two roots multiply to ``a**2 = 1``, so exactly one of them can be the physical preimage of a point outside the
    profile; picking by distance from the circle's centre is exact and needs no branch cut.
    """
    a = 1.0
    root = np.sqrt((z ** 2 - 4 * a ** 2).astype(complex))
    first, second = (z + root) / 2.0, (z - root) / 2.0
    outside_first = np.abs(first - centre) >= np.abs(second - centre)
    return np.where(outside_first, first, second)


def _wing_points(geometry: dict[str, Any], rng: np.random.Generator, role: str) -> np.ndarray:
    """Points of one case, in the physical ``z`` plane.

    ``role="case"`` gives the mixed surface+volume cloud the benchmark trains and scores on; ``role="grid"`` an annular
    lattice, which is what the mesh-independence probe asks for.

    Points are drawn in the *circle* plane and mapped forward: the exterior of the circle maps injectively onto the
    exterior of the airfoil, so a log-spaced annulus around the circle becomes a body-fitted annulus around the wing and
    every point is guaranteed to be outside the wall.
    """
    a = 1.0
    centre, radius, _ = _joukowski(geometry)
    if role == "grid":
        theta = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
        levels = np.geomspace(1.06, 3.2, 16)
        zeta = (centre + (radius * levels)[:, None] * np.exp(1j * theta)[None, :]).ravel()
    else:
        n_surface, n_rings, per_ring = 128, 12, 16
        wall = centre + radius * np.exp(1j * rng.uniform(0.0, 2 * np.pi, n_surface))
        ring = np.repeat(np.geomspace(1.08, 3.0, n_rings), per_ring)
        volume = centre + radius * ring * np.exp(1j * rng.uniform(0.0, 2 * np.pi, ring.size))
        zeta = np.concatenate([wall, volume])
    z = zeta + a ** 2 / zeta
    return np.stack([z.real, z.imag, np.zeros_like(z.real)], axis=-1)


def _wing_solve(geometry: dict[str, Any], condition: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """``(u, v, cp)`` from the complex potential, with the Kutta condition fixing the circulation.

    ``cp`` is reported on every point of the cloud, not only on the wall: it is a field like any other, and a model
    asked to answer it only where it is easy would be answering an easier question than the benchmark asked.
    """
    a = 1.0
    centre, radius, beta = _joukowski(geometry)
    speed = float(condition["speed"])
    alpha = np.deg2rad(float(condition["aoa"]))
    z = points[:, 0] + 1j * points[:, 1]
    zeta = _zeta_from_z(z, centre, radius)
    dzeta = zeta - centre
    circulation = 4.0 * np.pi * speed * radius * np.sin(alpha + beta)     # trailing edge is a stagnation point
    with np.errstate(divide="ignore", invalid="ignore"):
        dw = speed * (np.exp(-1j * alpha) - (radius ** 2) * np.exp(1j * alpha) / dzeta ** 2)
        dw = dw + 1j * circulation / (2.0 * np.pi * dzeta)
        velocity = dw / (1.0 - a ** 2 / zeta ** 2)
    speed2 = velocity.real ** 2 + velocity.imag ** 2
    cp = 1.0 - speed2 / speed ** 2
    return np.stack([velocity.real, -velocity.imag, cp], axis=-1)


# ================================================================================================ family 2: slab
def _slab_draw(rng: np.random.Generator) -> dict[str, Any]:
    """A rectangular plate: aspect ratio, boundary mode, conductivity and the wall temperature scale all vary."""
    return {"aspect": float(rng.uniform(0.4, 2.2)),
            "mode": int(rng.integers(1, 4)),
            "conductivity": float(rng.uniform(5.0, 200.0)),
            "amplitude": float(rng.uniform(40.0, 160.0))}


def _slab_conditions(geometry: dict[str, Any], index: int) -> dict[str, Any]:
    """Everything about a case that is not its shape, and the top-wall scale with one value held out.

    The boundary mode is here rather than in the shape on purpose: a mode number is a property of the boundary data,
    and nothing in the plate's point cloud could tell a model which one it was looking at. A parameter that shapes the
    field and is in neither the cloud nor the design vector makes the case unanswerable, and a benchmark of
    unanswerable cases measures nothing.
    """
    return {"top_scale": (1.0, 1.6, 2.2, 3.4)[index % 4],
            "amplitude": geometry["amplitude"], "conductivity": geometry["conductivity"],
            "mode": geometry["mode"]}


def _slab_points(geometry: dict[str, Any], rng: np.random.Generator, role: str) -> np.ndarray:
    length, height = 1.0, 1.0 / geometry["aspect"]
    if role == "grid":
        gx, gy = np.linspace(0.0, length, 48), np.linspace(0.0, height, 32)
        mesh = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)
        return np.concatenate([mesh, np.zeros((len(mesh), 1))], axis=-1)
    n = 384
    xy = np.stack([rng.uniform(0.0, length, n), rng.uniform(0.0, height, n)], axis=-1)
    return np.concatenate([xy, np.zeros((n, 1))], axis=-1)


def _slab_solve(geometry: dict[str, Any], condition: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """``T = A sin(n pi x / L) sinh(n pi y / L) / sinh(n pi H / L)`` and the flux ``-k grad T``.

    This is the harmonic function that vanishes on three walls and matches one sine mode on the fourth, so it satisfies
    Laplace's equation and the boundary condition exactly — the two things a VeriPhysics boundary and residual gate ask,
    on the grid where those gates can be asked.
    """
    length, height = 1.0, 1.0 / geometry["aspect"]
    mode, k = int(condition["mode"]), float(condition["conductivity"])
    amplitude = float(condition["amplitude"]) * float(condition["top_scale"])
    x, y = points[:, 0], points[:, 1]
    kn = mode * np.pi / length
    sink = np.sinh(kn * height)
    shape = np.sin(kn * x)
    profile = np.sinh(kn * y) / sink
    temperature = amplitude * shape * profile
    d_dx = amplitude * kn * np.cos(kn * x) * profile
    d_dy = amplitude * kn * shape * np.cosh(kn * y) / sink
    return np.stack([temperature, -k * d_dx, -k * d_dy], axis=-1)


# ============================================================================================ family 3: sources
def _sources_draw(rng: np.random.Generator) -> dict[str, Any]:
    """Three line sources in a plate, kept apart so no two of them sit on top of each other."""
    while True:
        positions = rng.uniform(-0.6, 0.6, size=(3, 2))
        gaps = np.hypot(*(positions[:, None, :] - positions[None, :, :]).transpose(2, 0, 1))
        if gaps[~np.eye(3, dtype=bool)].min() > 0.3:
            break
    return {"positions": positions,
            "strengths": np.asarray([1.0, 0.7, -0.9]) * float(rng.uniform(0.6, 1.8)),
            "conductivity": float(rng.uniform(1.0, 50.0))}


def _sources_conditions(geometry: dict[str, Any], index: int) -> dict[str, Any]:
    """The far-field gradient, which tilts the whole field, and the material and the strengths that scale it.

    A strength is not a shape: nothing in a cloud of query points can say how strong a source is, so leaving it out of
    the design vector would make the magnitude of the field unanswerable and every model equally wrong.
    """
    strengths = np.asarray(geometry["strengths"], dtype=np.float64)
    return {"gradient": (0.0, 0.4, 0.8, 1.6)[index % 4], "conductivity": geometry["conductivity"],
            "strength_0": float(strengths[0]), "strength_1": float(strengths[1]),
            "strength_2": float(strengths[2])}


def _sources_points(geometry: dict[str, Any], rng: np.random.Generator, role: str) -> np.ndarray:
    """Query points of the plate, plus a collar around every source — the only place the layout is visible.

    The interior of the plate looks the same whatever the sources are doing; what tells a model where they sit is the
    steep ring of field around each one. So the sample's cloud carries three collars, and the geometry is in the point
    set rather than in a vector the architecture is not given. Points inside ``0.05`` of a source are still removed:
    the solution is logarithmic there, so a query in the core is a singularity and not a field value.
    """
    positions = np.asarray(geometry["positions"])
    if role == "grid":
        gx = np.linspace(-1.0, 1.0, 56)
        mesh = np.stack(np.meshgrid(gx, gx, indexing="ij"), axis=-1).reshape(-1, 2)
    else:
        interior = rng.uniform(-1.0, 1.0, size=(256, 2))
        collar_angle = np.linspace(0.0, 2 * np.pi, 28, endpoint=False)
        collar = np.concatenate([p + radius * np.stack([np.cos(collar_angle), np.sin(collar_angle)], axis=-1)
                                 for p in positions for radius in (0.07, 0.12, 0.22)])
        mesh = np.concatenate([interior, collar])
    # the field is logarithmic at a source: a query inside the core is a singularity, not a field value
    keep = np.all(np.hypot(mesh[:, None, 0] - positions[None, :, 0],
                           mesh[:, None, 1] - positions[None, :, 1]) > 0.05, axis=1)
    mesh = mesh[keep]
    return np.concatenate([mesh, np.zeros((len(mesh), 1))], axis=-1)


def _sources_solve(geometry: dict[str, Any], condition: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """``T = sum q_i log|x - x_i| / (2 pi k) + G . x`` and the flux ``-k grad T``, both exact."""
    positions = np.asarray(geometry["positions"])
    strengths = np.asarray([condition["strength_0"], condition["strength_1"], condition["strength_2"]])
    k = float(condition["conductivity"])
    gradient = np.asarray([float(condition["gradient"]), 0.0])
    dx = points[:, None, 0] - positions[None, :, 0]
    dy = points[:, None, 1] - positions[None, :, 1]
    radius2 = np.maximum(dx ** 2 + dy ** 2, 1e-12)
    temperature = (strengths[None, :] * 0.5 * np.log(radius2) / (2 * np.pi * k)).sum(axis=1)
    temperature = temperature + gradient[0] * points[:, 0] + gradient[1] * points[:, 1]
    d_dx = (strengths[None, :] * dx / (2 * np.pi * k * radius2)).sum(axis=1) + gradient[0]
    d_dy = (strengths[None, :] * dy / (2 * np.pi * k * radius2)).sum(axis=1) + gradient[1]
    return np.stack([temperature, -k * d_dx, -k * d_dy], axis=-1)


# ==================================================================================================== the table
FAMILIES: dict[str, FamilySpec] = {
    "wing": FamilySpec(
        name="wing", description="potential flow past a Joukowski airfoil (camber, thickness, angle of attack)",
        fields=("velocity_x", "velocity_y", "pressure"),
        units={"velocity_x": "m/s", "velocity_y": "m/s", "pressure": "Pa"},
        coordinates={"x": "m", "y": "m", "z": "m"}, design=("aoa", "speed"), shape=("camber", "thickness"),
        tolerance=0.05, draw=_wing_draw, conditions=_wing_conditions, points=_wing_points, solve=_wing_solve),
    "slab": FamilySpec(
        name="slab", description="steady conduction in a plate with a single sine mode on the hot wall",
        fields=("temperature", "heat_flux_x", "heat_flux_y"),
        units={"temperature": "K", "heat_flux_x": "W/m2", "heat_flux_y": "W/m2"},
        coordinates={"x": "m", "y": "m", "z": "m"}, design=("top_scale", "amplitude", "conductivity", "mode"),
        shape=("aspect",), tolerance=0.05, draw=_slab_draw, conditions=_slab_conditions,
        points=_slab_points, solve=_slab_solve),
    "sources": FamilySpec(
        name="sources", description="conduction from three line heat sources in a conducting plate",
        fields=("temperature", "heat_flux_x", "heat_flux_y"),
        units={"temperature": "K", "heat_flux_x": "W/m2", "heat_flux_y": "W/m2"},
        coordinates={"x": "m", "y": "m", "z": "m"},
        design=("gradient", "conductivity", "strength_0", "strength_1", "strength_2"),
        shape=("positions",), tolerance=0.05, draw=_sources_draw, conditions=_sources_conditions,
        points=_sources_points, solve=_sources_solve),
}


def family(name: str) -> FamilySpec:
    """One family by name, so that a typo raises instead of producing an empty benchmark."""
    if name not in FAMILIES:
        raise KeyError(f"unknown physics family {name!r}; known: {', '.join(sorted(FAMILIES))}")
    return FAMILIES[name]


def build_family(name: str, *, n_geometries: int = 40, n_conditions: int = 4, seed: int = 0,
                 design_channels: bool = True) -> FieldDataset:
    """Every case of one family as a ``FieldDataset``, with the split drawn by geometry and one condition held out.

    The split is by **geometry**, never by case: all operating conditions of a body fall on the same side of it, because
    two conditions of the same shape share almost everything a surrogate could memorise. On top of that, the **last**
    condition value is held out entirely — no training or validation case carries it — so a held-out geometry can be
    scored twice: under conditions the model trained on (``test``, interpolation) and under the condition it never saw
    (``test_extrapolation``, extrapolation). A model that only interpolates scores well on the first and badly on the
    second, which is the distinction a study has to make rather than average away.

    That is also why a training geometry carries ``n_conditions - 1`` cases and a test geometry carries ``n_conditions``:
    the training set is built so that the held-out condition is genuinely unseen, instead of appearing in the split
    labelled "train" and making the extrapolation number meaningless.
    """
    spec = family(name)
    rng = np.random.default_rng(seed)
    held_out_condition = max(int(n_conditions) - 1, 1)
    samples: list[FieldSample] = []
    geometry_ids: list[str] = []
    for g in range(int(n_geometries)):
        geometry = spec.draw(rng)
        geometry_id = f"{name}-g{g:03d}"
        geometry_ids.append(geometry_id)
        for c in range(int(n_conditions)):
            condition = spec.conditions(geometry, c)
            points = spec.points(geometry, np.random.default_rng(seed + 7919 * g + c), "case")
            values = spec.solve(geometry, condition, points)
            design = np.tile(np.asarray([condition[k] for k in spec.design], dtype=np.float32), (len(points), 1))
            samples.append(FieldSample(
                id=f"{geometry_id}-c{c}", points=points.astype(np.float32), values=values.astype(np.float32),
                category=f"condition-{c}",
                extra=design.astype(np.float32) if design_channels else None,
                meta={"geometry_id": geometry_id, "condition": {k: float(condition[k]) for k in spec.design},
                      "shape": {k: (np.asarray(geometry[k]).tolist() if isinstance(geometry[k], np.ndarray)
                                    else float(geometry[k])) for k in spec.shape}}))
    split_rng = np.random.default_rng(seed + 104729)
    order = split_rng.permutation(len(geometry_ids))
    n_train = max(1, int(round(0.6 * len(order))))
    n_val = max(1, int(round(0.2 * len(order))))
    train_geometries = {geometry_ids[i] for i in order[:n_train]}
    val_geometries = {geometry_ids[i] for i in order[n_train:n_train + n_val]}
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": [], "test_extrapolation": []}
    for sample in samples:
        c = int(sample.id.rsplit("-c", 1)[1])
        geometry_id = sample.meta["geometry_id"]
        held_out_case = c == held_out_condition
        if geometry_id in train_geometries:
            if not held_out_case:
                splits["train"].append(sample.id)
        elif geometry_id in val_geometries:
            if not held_out_case:
                splits["val"].append(sample.id)
        elif held_out_case:
            splits["test_extrapolation"].append(sample.id)
        else:
            splits["test"].append(sample.id)
    for key in ("test", "test_extrapolation"):
        if not splits[key]:                                   # too few geometries for every split: read the val set
            splits[key] = list(splits["val"]) or list(splits["train"])
    return FieldDataset(name=f"{name}-{len(samples)}", samples=samples, splits=splits)


def evaluate_on_grid(name: str, geometry: dict[str, Any], condition: dict[str, Any], *,
                     density: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """The exact field on a lattice the caller did not train on — how a model is scored for mesh independence.

    ``density`` scales the lattice: 0.5 is half the points of the training cloud, 2.0 is twice. The solution is
    evaluated at the new points from the same closed form, so the comparison is against the same truth at a different
    discretisation rather than against a resampling of the old one.
    """
    spec = family(name)
    points = spec.points(geometry, np.random.default_rng(0), "grid")
    if density != 1.0:
        keep = max(int(round(len(points) * density)), 16)
        points = points[np.linspace(0, len(points) - 1, keep).astype(int)]
    return points.astype(np.float32), spec.solve(geometry, condition, points).astype(np.float32)
