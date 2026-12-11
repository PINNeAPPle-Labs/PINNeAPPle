"""The two shape families this study measures on, and the drag the 76 car runs measured.

One family is **in distribution**: the parametric 2-D car side profile of
:mod:`pinneapple_design.geometry.gen.car2d`, whose six design parameters generated the 76 lattice-Boltzmann
runs under ``lab/runs/car_lbm/``, each with a measured ``Cd``. The other is **out of distribution**: NACA
4-digit sections of the same chord, placed on the same road and rasterised on the same lattice -- a different
class of body (a lifting section, closed at both ends, no ground clearance, a sharp trailing edge) that
nevertheless shares the car's elongated proportion, so a separator cannot win on gross aspect ratio alone.
The look-alike choice is deliberate: a different-family set made of boxes or circles would pass almost any
score, and would say nothing about whether the score works.

The airfoil ranges are the standard NACA 4-digit envelope (thickness-to-chord 6 % to 21 %, camber up to 6 %,
camber position 0.2c to 0.6c), sampled by Latin hypercube with a fixed seed, and **declared here before any
score was computed**. The airfoil's chord line is placed ``AIRFOIL_CHORD_LINE_Y`` car lengths above the road,
which is the middle of the car family's body: both families occupy the same band of the frame, so the vertical
position is not what separates them.

    from pinneapple_design.geometry.shape_code import car_lbm_dataset, airfoil_silhouettes
    data = car_lbm_dataset()                     # 76 designs, 76 measured Cd, the run ids
    odd = airfoil_silhouettes(96)                # (96, ny, nx) signed-distance fields

Nothing here invents a number: ``Cd`` and ``Cl`` are read from the runs' own ``metrics.json``, and every
geometric quantity is computed from the generator's outline.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np

from pinneapple_design.geometry.gen.car2d import DESIGN_SPACE, CarProfile

from .silhouette import DEFAULT_GRID, SilhouetteGrid

__all__ = [
    "CAR_DESIGN_KEYS",
    "AIRFOIL_RANGES",
    "AIRFOIL_CHORD_LINE_Y",
    "CarLbmDataset",
    "car_lbm_dataset",
    "car_lbm_root",
    "car_outline",
    "car_silhouettes",
    "airfoil_outline",
    "airfoil_designs",
    "airfoil_silhouettes",
    "family_silhouettes",
    "family_outlines",
    "BLUFF_BODY_RANGES",
    "bluff_body_outline",
    "bluff_body_designs",
]

#: The six design parameters, in the order the runs record them -- ``DESIGN_SPACE``'s own order.
CAR_DESIGN_KEYS: tuple[str, ...] = tuple(DESIGN_SPACE)

#: Ranges of the out-of-distribution family: a NACA 4-digit section's camber, camber position and
#: thickness-to-chord. The standard envelope of the four-digit series, not a range chosen after seeing scores.
AIRFOIL_RANGES = {"m": (0.0, 0.06), "p": (0.2, 0.6), "t_c": (0.06, 0.21)}

#: Height of the airfoil chord line above the road, in car lengths: the middle of the car family's body band
#: (clearance 0.04-0.12 plus body height 0.30).
AIRFOIL_CHORD_LINE_Y = 0.20

#: A second, harder out-of-distribution family, added **after** the airfoil set saturated both scores at an
#: AUC of 1.0 (see docs/guides/geometry_latent_codes.md): Lamé superellipse sections sitting on the road at a
#: car's own ground clearance, with the car's own overall height, and one length of chord. The exponent runs
#: from 2 (an ellipse) to 6 (a nearly rectangular block). Nothing here is unlike the car in gross terms --
#: that is the point: it can only make the separation harder, never easier.
BLUFF_BODY_RANGES = {"exponent": (2.0, 6.0), "top": (0.34, 0.42), "clearance": (0.04, 0.12)}


def car_lbm_root() -> str:
    """The repository root holding ``lab/runs/car_lbm``, found by walking up from this file.

    Resolved on first use and not at import: a wheel installed with ``pip`` has no ``lab/`` directory, and
    raising at import time would take the whole ``pinneapple_analysis`` import path down with it. The error,
    when the runs really are missing, belongs to the call that needed them.

    Raises
    ------
    FileNotFoundError
        If no ``lab/runs/car_lbm`` directory is found above this module.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    root = here
    while True:
        if os.path.isdir(os.path.join(root, "lab", "runs", "car_lbm")):
            return root
        parent = os.path.dirname(root)
        if parent == root:
            raise FileNotFoundError(
                "could not find lab/runs/car_lbm above "
                f"{here}: the car measurements live in the repository checkout, not in the installed wheel"
            )
        root = parent


# ---------------------------------------------------------------------------
# Family 1: the parametric car profile
# ---------------------------------------------------------------------------

def car_outline(design: dict | CarProfile | np.ndarray) -> np.ndarray:
    """Closed outline of one car profile, in car lengths.

    ``design`` is a mapping of the six parameters, a :class:`CarProfile`, or a length-6 row in
    :data:`CAR_DESIGN_KEYS` order.
    """
    if isinstance(design, CarProfile):
        car = design
    elif hasattr(design, "keys"):
        car = CarProfile(**{k: float(design[k]) for k in CAR_DESIGN_KEYS})
    else:
        row = np.asarray(design, dtype=np.float64).ravel()
        if row.size != len(CAR_DESIGN_KEYS):
            raise ValueError(f"a design row must have {len(CAR_DESIGN_KEYS)} parameters, got {row.size}")
        car = CarProfile(**dict(zip(CAR_DESIGN_KEYS, (float(v) for v in row), strict=True)))
    return car.outline()


def car_silhouettes(designs, grid: SilhouetteGrid = DEFAULT_GRID) -> np.ndarray:
    """Signed-distance fields of the given car designs, ``(n, ny, nx)``."""
    return np.stack([grid.sdf(car_outline(d)) for d in designs])


def design_matrix(designs) -> np.ndarray:
    """The six parameters of each design as an ``(n, 6)`` array, in :data:`CAR_DESIGN_KEYS` order."""
    if isinstance(designs, np.ndarray) and designs.ndim == 2:
        return designs.astype(np.float64)
    rows = []
    for d in designs:
        if isinstance(d, CarProfile):
            d = d.params()
        if not hasattr(d, "keys"):
            row = np.asarray(d, dtype=np.float64).ravel()
            if row.size != len(CAR_DESIGN_KEYS):
                raise ValueError(f"a design row must have {len(CAR_DESIGN_KEYS)} parameters, got {row.size}")
            rows.append(row)
            continue
        rows.append([float(d[k]) for k in CAR_DESIGN_KEYS])
    return np.array(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# Family 2: NACA 4-digit sections, declared out of distribution
# ---------------------------------------------------------------------------

def airfoil_outline(m: float, p: float, t_c: float, n_pts: int = 120) -> np.ndarray:
    """Closed outline of a NACA 4-digit section of chord 1, on the road at :data:`AIRFOIL_CHORD_LINE_Y`."""
    from pinneapple_design.geometry.gen.airfoil import naca_parametric

    xy = np.asarray(naca_parametric(float(m), float(p), float(t_c), int(n_pts)).numpy(), dtype=np.float64)
    out = xy.copy()
    out[:, 1] += AIRFOIL_CHORD_LINE_Y
    return out


def airfoil_designs(n: int = 96, seed: int = 0) -> list[dict]:
    """``n`` NACA 4-digit sections by Latin hypercube over :data:`AIRFOIL_RANGES`, fixed ``seed``."""
    from pinneapple_design.aero.geometry import latin_hypercube

    keys = list(AIRFOIL_RANGES)
    bounds = np.array([AIRFOIL_RANGES[k] for k in keys], dtype=np.float64)
    u = latin_hypercube(int(n), bounds, np.random.default_rng(int(seed)))
    return [{k: float(u[i, j]) for j, k in enumerate(keys)} for i in range(int(n))]


def airfoil_silhouettes(n: int = 96, seed: int = 0, grid: SilhouetteGrid = DEFAULT_GRID) -> np.ndarray:
    """Signed-distance fields of ``n`` NACA sections, ``(n, ny, nx)``."""
    return np.stack([grid.sdf(airfoil_outline(**d)) for d in airfoil_designs(n, seed)])


def family_silhouettes(family: str, n: int = 96, seed: int = 0,
                       grid: SilhouetteGrid = DEFAULT_GRID) -> np.ndarray:
    """Silhouettes of one named family: ``"car"`` (the measured designs), ``"airfoil"`` or ``"bluff"``."""
    if family == "car":
        return car_silhouettes(car_lbm_dataset().designs, grid)
    if family == "airfoil":
        return airfoil_silhouettes(n, seed, grid)
    if family == "bluff":
        return np.stack([grid.sdf(bluff_body_outline(**d)) for d in bluff_body_designs(n, seed)])
    raise ValueError(f"unknown family {family!r}: use 'car', 'airfoil' or 'bluff'")


def family_outlines(family: str, n: int = 96, seed: int = 0) -> list[np.ndarray]:
    """Closed outlines of one named family, for callers that need the polygons (both OOD views do)."""
    if family == "car":
        return [car_outline(d) for d in car_lbm_dataset().designs]
    if family == "airfoil":
        return [airfoil_outline(**d) for d in airfoil_designs(n, seed)]
    if family == "bluff":
        return [bluff_body_outline(**d) for d in bluff_body_designs(n, seed)]
    raise ValueError(f"unknown family {family!r}: use 'car', 'airfoil' or 'bluff'")


# ---------------------------------------------------------------------------
# Family 3: Lamé superellipse sections on the road -- the harder out-of-distribution set
# ---------------------------------------------------------------------------

def bluff_body_outline(exponent: float, top: float, clearance: float, n_pts: int = 200) -> np.ndarray:
    """Closed outline of a Lamé superellipse section: chord 1, from ``clearance`` up to ``top``.

    ``|x|^(2/n) / a^(2/n) + |y|^(2/n) / b^(2/n) = 1`` sampled through ``t`` in ``[0, 2*pi)``, where ``n`` is
    ``exponent`` (2 is an ellipse, larger is a blockier section), ``a = 0.5`` (chord 1, nose at ``x = 0``) and
    ``b = (top - clearance) / 2``. The section sits on the road at a car's ground clearance and reaches a
    car's overall height, so it cannot be separated from the car family by size or vertical position.
    """
    if not 2.0 <= float(exponent) <= 12.0:
        raise ValueError(f"exponent must be in [2, 12], got {exponent}")
    if not float(top) > float(clearance) > 0.0:
        raise ValueError(f"require top ({top}) > clearance ({clearance}) > 0")
    t = np.linspace(0.0, 2.0 * np.pi, int(n_pts), endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    e = 2.0 / float(exponent)
    x = 0.5 + 0.5 * np.sign(ct) * np.abs(ct) ** e
    y = 0.5 * (float(top) + float(clearance)) + 0.5 * (float(top) - float(clearance)) * np.sign(st) * np.abs(st) ** e
    return np.c_[x, y]


def bluff_body_designs(n: int = 96, seed: int = 0) -> list[dict]:
    """``n`` superellipse sections by Latin hypercube over :data:`BLUFF_BODY_RANGES`, fixed ``seed``."""
    from pinneapple_design.aero.geometry import latin_hypercube

    keys = list(BLUFF_BODY_RANGES)
    bounds = np.array([BLUFF_BODY_RANGES[k] for k in keys], dtype=np.float64)
    u = latin_hypercube(int(n), bounds, np.random.default_rng(int(seed)))
    return [{k: float(u[i, j]) for j, k in enumerate(keys)} for i in range(int(n))]


# ---------------------------------------------------------------------------
# The measured family: the 76 car_lbm runs
# ---------------------------------------------------------------------------

@dataclass
class CarLbmDataset:
    """The measured designs and their drag, plus everything a reader needs to audit the selection.

    Attributes
    ----------
    designs : list of dict
        One dict per usable run, the six parameters exactly as the run's ``inputs/design.json`` records them.
    cd, cl : np.ndarray
        Measured drag and lift coefficients, in :attr:`run_ids` order.
    run_ids : list of str
        The run directory names, so every number can be traced back to a file.
    dropped : list of (str, str)
        ``(run_id, reason)`` of the runs left out, and why -- empty when every run of the experiment is usable.
    root : str
        The repository root the runs were read from.
    """

    designs: list[dict] = field(default_factory=list)
    cd: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cl: np.ndarray = field(default_factory=lambda: np.zeros(0))
    run_ids: list[str] = field(default_factory=list)
    dropped: list[tuple[str, str]] = field(default_factory=list)
    root: str = ""

    def __len__(self) -> int:
        return len(self.run_ids)

    def design_matrix(self) -> np.ndarray:
        """The six parameters of every usable run, ``(n, 6)``, in :data:`CAR_DESIGN_KEYS` order."""
        return design_matrix(self.designs)

    def to_dict(self) -> dict:
        """JSON-able record of the selection: counts, ids, the parameters' ranges and what was dropped."""
        X = self.design_matrix()
        return {
            "experiment": "car_lbm",
            "root": self.root,
            "n_runs": len(self),
            "n_dropped": len(self.dropped),
            "dropped": [{"run_id": r, "reason": why} for r, why in self.dropped],
            "run_ids": list(self.run_ids),
            "design_keys": list(CAR_DESIGN_KEYS),
            "design_ranges": {k: [float(X[:, j].min()), float(X[:, j].max())]
                              for j, k in enumerate(CAR_DESIGN_KEYS)},
            "Cd": {"min": float(self.cd.min()), "max": float(self.cd.max()),
                   "mean": float(self.cd.mean())},
            "Cl": {"min": float(self.cl.min()), "max": float(self.cl.max()),
                   "mean": float(self.cl.mean())},
        }


def car_lbm_dataset(root: str | None = None) -> CarLbmDataset:
    """Read every ``car_lbm`` run under ``root``, keeping the ones whose recorded numbers are usable.

    Each run contributes ``inputs/design.json`` (the six parameters the geometry was built from) and
    ``metrics.json`` (``Cd`` and ``Cl`` measured by momentum exchange in the lattice-Boltzmann tunnel). A run is
    dropped, and the reason recorded, when either file is missing, a parameter is absent or non-finite, or
    ``Cd``/``Cl`` is absent, non-finite, or not positive -- never silently skipped, never repaired.

    Parameters
    ----------
    root : str, optional
        Repository root; defaults to what :func:`car_lbm_root` resolves from this file's location.

    Returns
    -------
    CarLbmDataset

    Raises
    ------
    FileNotFoundError
        If the experiment's run directory does not exist under ``root``.
    ValueError
        If no run is usable, or if two runs record the same design (a duplicated run would be counted twice).
    """
    root = os.path.abspath(root or car_lbm_root())
    pattern = os.path.join(root, "lab", "runs", "car_lbm", "*")
    run_dirs = sorted(d for d in glob.glob(pattern) if os.path.isdir(d))
    if not run_dirs:
        raise FileNotFoundError(f"no car_lbm runs under {pattern}")

    data = CarLbmDataset(root=root)
    seen: dict[tuple, str] = {}
    for d in run_dirs:
        run_id = os.path.basename(d)
        design_path = os.path.join(d, "inputs", "design.json")
        metrics_path = os.path.join(d, "metrics.json")
        try:
            with open(design_path) as f:
                design = json.load(f)
            with open(metrics_path) as f:
                metrics = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            data.dropped.append((run_id, f"unreadable input or metrics: {exc}"))
            continue
        missing = [k for k in CAR_DESIGN_KEYS if k not in design]
        if missing:
            data.dropped.append((run_id, f"design is missing {missing}"))
            continue
        try:
            params = {k: float(design[k]) for k in CAR_DESIGN_KEYS}
            cd, cl = float(metrics["Cd"]), float(metrics["Cl"])
        except (KeyError, TypeError, ValueError) as exc:
            data.dropped.append((run_id, f"a recorded number is missing or not a number: {exc}"))
            continue
        if not all(np.isfinite(v) for v in params.values()):
            data.dropped.append((run_id, "a design parameter is not finite"))
            continue
        if not (np.isfinite(cd) and np.isfinite(cl)) or cd <= 0.0:
            data.dropped.append((run_id, f"metrics not usable: Cd={cd!r}, Cl={cl!r}"))
            continue
        key = tuple(round(params[k], 9) for k in CAR_DESIGN_KEYS)
        if key in seen:
            data.dropped.append((run_id, f"same design as {seen[key]}"))
            continue
        seen[key] = run_id
        data.designs.append(params)
        data.run_ids.append(run_id)
        data.cd = np.append(data.cd, cd)
        data.cl = np.append(data.cl, cl)

    if not data.run_ids:
        raise ValueError(f"no usable car_lbm run under {pattern}: every run was dropped")
    return data
