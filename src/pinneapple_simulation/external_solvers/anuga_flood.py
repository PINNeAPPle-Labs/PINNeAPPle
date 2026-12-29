"""ANUGA: a flood case written to disk, run in a process of its own, and the water depth read back.

ANUGA solves the shallow-water equations on a triangular mesh: rain and tide over a terrain. This module is not the
backend (that is :class:`~.backends.AnugaBackend`): it is what the backend needs. :func:`write_case` turns a
``SHALLOW_WATER`` :class:`~.contract.SolverCase` into a directory that runs on its own, :func:`read_result` reads the
answer, and the file itself is the script that runs there (``python run_case.py``), so a case can be sent to somebody
who has ANUGA and not this package.

The case, in SI units except the rain (mm/h, as rain gauges report it):

* ``geometry``: ``length`` and ``width`` of the rectangle [m];
* ``mesh``: ``nx`` and ``ny`` cells, four triangles each;
* ``material``: ``manning``, the roughness of the ground;
* ``parameters``: ``elevation`` (a number, or a grid with rows along y and columns along x that spans the rectangle),
  ``stage`` (initial level of the water surface; dry when left out), ``rain_mm_h`` (a number, or ``[[t, mm/h], ...]``
  where each value holds until the next), ``duration_s`` and ``output_every_s``;
* ``boundary_conditions``: ``{"where": side, "type": "wall"}`` or ``{"where": side, "type": "tide", "stage": level}``,
  the level being a number or ``[[t, level], ...]``. A side that is not named is a wall.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

__all__ = ["SIDES", "DECK", "TERRAIN", "SCRIPT", "RESULT", "DONE", "write_case", "run_case", "read_result"]

SIDES = ("left", "right", "bottom", "top")
DECK = "case.json"
TERRAIN = "terrain.npy"
SCRIPT = "run_case.py"
RESULT = "result.npz"
#: What the script prints after the result is on disk: the marker of a run that reached the end.
DONE = "ANUGA CASE FINISHED"


def _series(value, name: str) -> list[list[float]]:
    """A number or ``[[t, value], ...]`` as a series that starts at t = 0."""
    rows = [[0.0, float(value)]] if np.isscalar(value) else [[float(t), float(v)] for t, v in value]
    times = [t for t, _ in rows]
    if not rows or times[0] != 0.0 or any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError(f"{name} needs increasing times that start at 0")
    if not np.isfinite(rows).all():
        raise ValueError(f"{name} has a value that is not a finite number")
    return rows


def write_case(case, workdir: str | Path) -> Path:
    """Write the deck, the terrain and the script that runs them in ``workdir``; returns the script."""
    workdir = Path(workdir)
    p = case.parameters
    deck = {"length": float(case.geometry["length"]), "width": float(case.geometry["width"]),
            "nx": int(case.mesh["nx"]), "ny": int(case.mesh["ny"]),
            "manning": float(case.material.get("manning", 0.03)),
            "stage": None if p.get("stage") is None else float(p["stage"]),
            "rain_mm_h": _series(p.get("rain_mm_h", 0.0), "rain_mm_h"),
            "duration_s": float(p["duration_s"]), "output_every_s": float(p.get("output_every_s", 60.0)),
            "tide": {}}
    if min(deck[k] for k in ("length", "width", "nx", "ny", "duration_s", "output_every_s")) <= 0:
        raise ValueError("length, width, nx, ny, duration_s and output_every_s must be positive")
    if min(v for _, v in deck["rain_mm_h"]) < 0:
        raise ValueError("rain_mm_h cannot be negative")
    for bc in case.boundary_conditions:
        side, kind = bc.get("where"), bc.get("type")
        if side not in SIDES or kind not in ("wall", "tide"):
            raise ValueError(f"unknown boundary condition {bc!r}: sides are {SIDES}, types are 'wall' and 'tide'")
        if kind == "tide":
            deck["tide"][side] = _series(bc["stage"], f"the tide on {side}")

    terrain = np.asarray(p.get("elevation", 0.0), float)
    if terrain.ndim == 0:
        terrain = np.full((2, 2), float(terrain))
    if terrain.ndim != 2 or min(terrain.shape) < 2 or not np.isfinite(terrain).all():
        raise ValueError("elevation must be a number or a 2-D grid (at least 2 x 2) without missing values")

    workdir.mkdir(parents=True, exist_ok=True)
    np.save(workdir / TERRAIN, terrain)
    (workdir / DECK).write_text(json.dumps(deck, indent=1), encoding="utf-8")
    shutil.copyfile(__file__, workdir / SCRIPT)
    return workdir / SCRIPT


def run_case(workdir: str | Path) -> None:
    """Run the deck in ``workdir`` with ANUGA and write :data:`RESULT` next to it.

    ``max_depth`` is the deepest of the outputs, not of every time step: a shorter ``output_every_s`` sharpens it."""
    import anuga
    from scipy.interpolate import RegularGridInterpolator

    workdir = Path(workdir)
    deck = json.loads((workdir / DECK).read_text(encoding="utf-8"))
    terrain = np.load(workdir / TERRAIN)
    length, width = deck["length"], deck["width"]

    domain = anuga.rectangular_cross_domain(deck["nx"], deck["ny"], len1=length, len2=width)
    domain.set_name("flood")
    domain.set_store(False)
    ground = RegularGridInterpolator((np.linspace(0, width, terrain.shape[0]), np.linspace(0, length, terrain.shape[1])),
                                     terrain)
    domain.set_quantity("elevation", lambda x, y: ground(np.c_[y, x]), location="centroids")
    domain.set_quantity("friction", deck["manning"])
    z = domain.quantities["elevation"].centroid_values.copy()
    level = z if deck["stage"] is None else np.maximum(z, deck["stage"])
    domain.set_quantity("stage", level, location="centroids")

    wall = anuga.Reflective_boundary(domain)
    boundaries = dict.fromkeys(SIDES, wall)
    for side, rows in deck["tide"].items():
        t, h = np.array(rows).T
        boundaries[side] = anuga.Time_boundary(domain, function=lambda now, t=t, h=h: [np.interp(now, t, h), 0.0, 0.0])
    domain.set_boundary(boundaries)

    rain_t, rain = np.array(deck["rain_mm_h"]).T
    rain = rain / 1000.0 / 3600.0                                       # mm/h to m/s
    operator = anuga.Rate_operator(domain, rate=float(rain[0]))

    # ANUGA is stopped at every output and at every change of the rain, so no time step straddles a change
    end = deck["duration_s"]
    outputs = np.append(np.arange(0.0, end, deck["output_every_s"]), end)
    stops = np.union1d(outputs, rain_t[rain_t < end])
    volume0 = domain.get_water_volume()
    times, depths, volumes = [], [], []
    deepest = np.zeros(len(z))
    for start, stop in zip(np.r_[0.0, stops], np.r_[stops, end], strict=True):
        depth = domain.quantities["stage"].centroid_values - z
        deepest = np.maximum(deepest, depth)
        if start in outputs and start not in times:
            times.append(start)
            depths.append(depth.copy())
            volumes.append(domain.get_water_volume())
            print(f"Time = {start:g}", flush=True)
        if stop > start:
            operator.set_rate(float(rain[np.searchsorted(rain_t, start, side="right") - 1]))
            for _ in domain.evolve(yieldstep=stop - start, finaltime=stop, skip_initial_step=start > 0):
                pass
    xy = domain.get_centroid_coordinates()
    np.savez(workdir / RESULT, x=xy[:, 0], y=xy[:, 1], elevation=z, time=times, depth=depths, max_depth=deepest,
             volume=volumes, rain_volume=domain.get_fractional_step_volume_integral(),
             boundary_volume=domain.get_boundary_flux_integral(), initial_volume=volume0,
             final_discharge=max(np.abs(domain.quantities[q].centroid_values).max() for q in ("xmomentum", "ymomentum")),
             anuga_version=anuga.__version__)
    print(DONE, flush=True)


def read_result(workdir: str | Path) -> dict:
    """The result of :func:`run_case` plus ``volume_error``: the water that appeared or vanished, in m3."""
    with np.load(Path(workdir) / RESULT) as data:
        out = {k: data[k] if data[k].ndim else data[k].item() for k in data.files}
    out["volume_error"] = float(out["volume"][-1] - out["initial_volume"] - out["rain_volume"] - out["boundary_volume"])
    return out


if __name__ == "__main__":
    sys.exit(run_case(Path(__file__).resolve().parent))
