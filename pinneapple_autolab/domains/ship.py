"""The hull family in OpenFOAM as a reference simulator: the design variables, the checks before a run, the fields a
surrogate is trained on, and the resistance it has to reproduce.

    sim = ShipHull(mesh="campaign")
    sim.check(params)                        # geometry, Froude number, run length, in words
    out = sim.run(params, "cases/hull001")   # interFoam: mesh + VOF free surface + k-omega SST, then the read-back
    check = qa_checks(out.meta)              # checkMesh, y+, the spread of Rt over the last third of the run

Design variables (:data:`VARIABLES`): length to beam, beam to draft, block coefficient and Froude number. Fixed
(:data:`CONDITIONS`): the model length (3 m, the towing-tank scale the ITTC lines are quoted for), fresh water at
20 C, the section family (U-shaped sections, ``fullness = 2``), a captive hull with no sinkage or trim, and the
chord ``k = 2`` of the waterline family. Outputs: total resistance ``Rt`` and ``Ct``, its pressure and friction parts,
the measured skin-friction coefficient next to the ITTC-57 line for the same Reynolds number, and the free-surface
amplitude. Fields: the pressure coefficient and the skin-friction coefficient on the fixed template of
:func:`hull_points` (the same material points for every hull) and the free-surface elevation on a fixed grid.

The Wigley hull (``L/B = 10``, ``B/T = 1.6``, ``Cb = 4/9``) is the corner of the geometry family and the validation
case (:data:`WIGLEY`): it is deliberately outside the design space, because it is the case with published numbers to
compare against, not a ship.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from pinneapple_design.design_optimizer.study import Variable
from pinneapple_simulation.naval.hull_form import NU_WATER, RHO_WATER, HullForm
from pinneapple_simulation.naval.ship_double_body import MESHES as DOUBLE_BODY_MESHES
from pinneapple_simulation.naval.ship_double_body import ShipDoubleBody
from pinneapple_simulation.naval.ship_resistance import (
    MESHES,
    ShipResistance,
    hull_template,
    qa_checks,
)

from ..simulator import SimOutcome, Simulator

__all__ = ["VARIABLES", "BASELINE", "CONDITIONS", "OUTPUTS", "DOUBLE_BODY_OUTPUTS", "UNITS", "BOUNDS", "WIGLEY",
           "HOLDOUT_CB", "ShipHull", "ShipHullDoubleBody", "design", "hull_points", "pressure_resistance_from_cp",
           "wave_grid", "qa_checks", "MESHES", "DOUBLE_BODY_MESHES", "MODEL_LENGTH", "on_template"]

MODEL_LENGTH = 3.0                    # m: the towing-tank model length every case is run at
FULLNESS = 2.0                        # U-shaped sections (Wigley's V-shaped sections are n = 1)

VARIABLES = [
    Variable("L_B", 5.5, 8.0, unit="-", description="length to beam ratio"),
    Variable("B_T", 2.6, 3.8, unit="-", description="beam to draft ratio"),
    Variable("cb", 0.48, 0.66, unit="-", description="block coefficient"),
    Variable("Fr", 0.18, 0.36, unit="-", description="Froude number on the length"),
]
BASELINE = {"L_B": 6.5, "B_T": 3.0, "cb": 0.55, "Fr": 0.27}
WIGLEY = {"L_B": 10.0, "B_T": 1.6, "cb": 4.0 / 9.0, "Fr": 0.30}
CONDITIONS = {"length_m": MODEL_LENGTH, "rho_kg_m3": RHO_WATER, "nu_m2_s": NU_WATER,
              "free_surface": "interFoam, volume of fluid, air over water, sigma 0.074 N/m",
              "turbulence": "RANS k-omega SST with wall functions", "attitude": "captive: no sinkage, no trim",
              "sections": f"one section family, fullness {FULLNESS:g}", "propeller": "none"}

OUTPUTS = ("Ct", "Cf", "Cpressure", "Rt", "R_pressure", "R_viscous", "wave_amplitude", "Cf_ittc57")
#: What the double-body route can answer: the same coefficients without the free surface, so without ``wave_amplitude``
#: and with the form factor the ITTC-78 breakdown needs.
DOUBLE_BODY_OUTPUTS = ("Ct", "Cf", "Cpressure", "Rt", "R_pressure", "R_viscous", "Cf_ittc57", "form_factor")
UNITS = {"L_B": "-", "B_T": "-", "cb": "-", "Fr": "-", "Ct": "-", "Cf": "-", "Cpressure": "-", "Rt": "N",
         "R_pressure": "N", "R_viscous": "N", "wave_amplitude": "m", "Cf_ittc57": "-", "cp": "-", "cf": "-",
         "wave": "m", "form_factor": "-"}
BOUNDS = {v.name: (v.lower, v.upper) for v in VARIABLES}
HOLDOUT_CB = 0.62                     # Cb above this is held out: fuller hulls than anything the DOE trained on

WAVE_SHAPE = (61, 31)                 # the free-surface grid every case is sampled on (x, y)


def design(params: Mapping[str, float]) -> tuple[HullForm, float]:
    """``(hull, speed)`` of a design point: the model length fixed, the ratios and the block coefficient from the
    parameters, and the speed that gives ``Fr`` on that length."""
    hull = HullForm(L=MODEL_LENGTH, L_B=float(params["L_B"]), B_T=float(params["B_T"]), cb=float(params["cb"]),
                    fullness=FULLNESS)
    return hull, hull.speed_for_froude(float(params["Fr"]))


def hull_points(params: Mapping[str, float] | None = None) -> np.ndarray:
    """The fixed set of 1394 material points on the hull every design is sampled at (two sides, 41 stations x 17
    sections), in the hull frame: x along the length, y across, z up, the waterline at z = 0."""
    hull, _ = design(params or BASELINE)
    V, _, _ = hull_template(hull)
    return V


def hull_regions(params: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
    """Masks over :func:`hull_points`: ``bottom`` (the lower part of the hull), ``bow``, ``midship`` and ``stern``."""
    hull, _ = design(params or BASELINE)
    V, labels, _ = hull_template(hull)
    out = {name: labels == name for name in ("bottom", "bow", "stern", "side")}
    out["waterline"] = np.abs(V[:, 2]) < 0.05 * hull.T
    return out


def wave_grid(params: Mapping[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The (x, y) grid the free-surface elevation is sampled on, the same for every design."""
    hull, _ = design(params or BASELINE)
    nx, ny = WAVE_SHAPE
    L = hull.L
    x = np.linspace(-0.5 * L - 1.0 * L, 0.5 * L + 3.0 * L, nx)
    y = np.linspace(-0.9 * L, 0.9 * L, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X.ravel(), Y.ravel()


def pressure_resistance_from_cp(params: Mapping[str, float], cp: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Pressure resistance (N) integrated from the pressure coefficient on the hull template: the field-scalar
    consistency check, since the surrogate's ``Ct`` model and its ``cp`` field have to agree on the same number.

    The template carries the outward normal of each point (the parametric surface is normal-consistent), so
    ``R = -sum(cp * q * n_x * dA)`` over the points, with ``dA`` the area each point stands for."""
    hull, speed = design(params)
    V, labels, s = hull_template(hull)
    q = 0.5 * RHO_WATER * speed ** 2
    n, dA = _template_geometry(hull)
    keep = np.ones(len(V), bool) if mask is None else mask
    return float(-(np.asarray(cp)[keep] * q * n[keep, 0] * dA[keep]).sum())


def _template_geometry(hull: HullForm) -> tuple[np.ndarray, np.ndarray]:
    """Outward normal and the area each template point stands for, on the same 41 x 17 grid the template is sampled on.

    The area is *lumped* from the quads around each point rather than taken from the parametric Jacobian: the section
    curve ``(1 - eta**e)**(1/n)`` has an infinite slope at the keel for ``n > 1`` (a knife edge), and a Jacobian
    evaluated there is worthless. Lumping hands the keel's vanishing quads their vanishing area, which is the weight
    the pressure integral on the surface below the waterline wants."""
    n_st, n_se = 41, 17
    si = np.linspace(-1.0, 1.0, n_st)
    ej = np.linspace(0.0, 1.0, n_se)
    S, E = np.meshgrid(si, ej, indexing="ij")
    P = hull._points(S, E)
    tri_n = np.zeros((n_st, n_se, 3))
    area = np.zeros((n_st, n_se))
    for i in range(n_st - 1):
        for j in range(n_se - 1):
            a, b, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
            for (u, v, w) in ((a, b, c), (a, c, d)):
                n = np.cross(v - u, w - u)
                ar = 0.5 * np.linalg.norm(n)
                if ar > 0:
                    n = n / (2.0 * ar)
                    for (ii, jj) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        if [ii, jj] in ([i, j], [i + 1, j], [i + 1, j + 1]):
                            tri_n[ii, jj] += n * ar
                    area[i, j] += ar / 4.0
                    area[i + 1, j] += ar / 4.0
                    area[i + 1, j + 1] += ar / 4.0
                    area[i, j + 1] += ar / 4.0
    n_out = tri_n.reshape(-1, 3)
    len_n = np.linalg.norm(n_out, axis=1)
    n_out = np.divide(n_out, np.maximum(len_n, 1e-30)[:, None])
    area = area.reshape(-1)
    return np.concatenate([n_out, n_out * np.array([1.0, -1.0, 1.0])], axis=0), np.concatenate([area, area], axis=0)


class ShipHull(Simulator):
    """interFoam resistance of one hull of the family. ``mesh``: a key of
    :data:`~pinneapple_simulation.naval.ship_resistance.MESHES`; ``end_time`` (s) of physical time solved."""
    name = "OpenFOAM interFoam (VOF free surface, k-omega SST), captive hull of the parametric family"
    fidelity = "reference"
    outputs = OUTPUTS
    field_names = ("cp", "cf", "wave")

    def __init__(self, mesh: str = "campaign", procs: int = 8, end_time: float = 8.0, sample_every: float = 0.5,
                 keep_cases: bool = True, conditions: Mapping[str, Any] | None = None):
        if mesh not in MESHES:
            raise ValueError(f"unknown mesh {mesh!r}; use one of {sorted(MESHES)}")
        self.mesh, self.procs, self.end_time, self.sample_every = mesh, procs, end_time, sample_every
        self.keep_cases = keep_cases
        self.conditions = dict(CONDITIONS if conditions is None else conditions)
        V = hull_points()
        self.n_points = len(V)
        self.regions = hull_regions()
        self.wave_shape = WAVE_SHAPE

    # ------------------------------------------------------------------ protocol
    def field_points(self, params: Mapping[str, float]) -> np.ndarray:
        V = hull_points(params)
        if len(V) != self.n_points:
            raise RuntimeError("the hull template changed its point count")
        return V

    def check(self, params: Mapping[str, float]) -> list[str]:
        issues: list[str] = []
        for v in VARIABLES:
            if v.name not in params:
                issues.append(f"missing {v.name}")
            elif not v.lower - 1e-9 <= float(params[v.name]) <= v.upper + 1e-9:
                issues.append(f"{v.name} = {params[v.name]:g} outside [{v.lower:g}, {v.upper:g}]")
        if issues:
            return issues
        try:
            hull, speed = design(params)
        except Exception as e:  # noqa: BLE001 - the geometry's own refusal is the outcome
            return [f"geometry: {type(e).__name__}: {e}"]
        issues += [f"hull: {m}" for m in hull.check()]
        sim = self._sim(hull, speed)
        issues += [m for m in sim.check() if not m.startswith("Froude")]
        fr = hull.froude(speed)
        if not 0.15 <= fr <= 0.38:
            issues.append(f"Froude {fr:.3f}: this setup is checked between 0.15 and 0.38 (below, wave resistance is "
                          f"at the level of the mesh noise; above, the bow wave breaks)")
        if self.conditions["length_m"] != MODEL_LENGTH:
            issues.append(f"length {self.conditions['length_m']} differs from the study's {MODEL_LENGTH} m")
        return issues

    def _sim(self, hull: HullForm, speed: float) -> ShipResistance:
        return ShipResistance(hull=hull, speed=speed, mesh=self.mesh, procs=self.procs, end_time=self.end_time,
                              sample_every=self.sample_every, keep_cases=self.keep_cases)

    def run(self, params: Mapping[str, float], workdir: str) -> SimOutcome:
        hull, speed = design(params)
        sim = self._sim(hull, speed)
        meta = sim.run(workdir, self.procs)
        if not meta.get("ok"):
            return SimOutcome({}, False, str(meta.get("error")), float(meta.get("seconds") or 0.0), None, meta)
        fields = {"cp": np.asarray(meta["hull_cp"], float), "cf": np.asarray(meta["hull_cf"], float),
                  "wave": np.nan_to_num(np.asarray(meta["wave"], float), nan=0.0)}
        meta["qa"] = qa_checks(meta)
        meta["params"] = {k: float(v) for k, v in params.items()}
        out = {k: float(meta[k]) for k in self.outputs if meta.get(k) is not None}
        bad = [k for k, v in out.items() if not math.isfinite(v)]
        if bad:
            return SimOutcome({}, False, f"non-finite outputs {bad}", float(meta.get("seconds") or 0.0), None, meta)
        return SimOutcome(out, True, "", float(meta.get("seconds") or 0.0), fields, meta)


def on_template(hull: HullForm, surface: Mapping[str, np.ndarray], key: str) -> np.ndarray:
    """Sample a per-face wall field (``cp`` or ``cf`` from a solved case) onto the fixed hull template.

    Inverse-distance over the six nearest faces, on ``|y|``: the template carries both sides of the hull, the
    double-body solution only the faces it meshed, and mirror symmetry is the assumption the route is built on. Points
    with no face within a cell are NaN, which the dataset records rather than inventing a value."""
    from scipy.spatial import cKDTree

    V, _, _ = hull_template(hull)
    xy = np.c_[V[:, 0], np.abs(V[:, 1]), V[:, 2]]
    F = np.c_[surface["xyz"][:, 0], np.abs(surface["xyz"][:, 1]), surface["xyz"][:, 2]]
    val = np.asarray(surface[key], float)
    ok = np.isfinite(val)
    tree = cKDTree(F[ok])
    d, i = tree.query(xy, k=6)
    w = 1.0 / (d + 1e-6) ** 2
    return (val[ok][i] * w).sum(1) / w.sum(1)


class ShipHullDoubleBody(Simulator):
    """The same hull family, resolved by the double-body (rigid lid) route: steady RANS, minutes per case, no free
    surface.

    This is the route a surrogate campaign can afford to fill -- the reference VOF case costs hours per design and is
    the thing the surrogate is *checked* against, not the thing it is trained on. What it cannot give is the wave
    pattern or the wave resistance; ``Ct`` here is the viscous resistance of the double body, which is the
    ``(1 + k) Cf`` of the ITTC-78 breakdown and not the total resistance of a ship at Froude 0.3."""
    name = "OpenFOAM simpleFoam (steady RANS, k-omega SST), double body: the hull and its mirror about the waterline"
    fidelity = "screening"
    outputs = DOUBLE_BODY_OUTPUTS
    field_names = ("cp", "cf")

    def __init__(self, mesh: str = "L1", procs: int = 8, iterations: int = 1500, keep_cases: bool = True,
                 conditions: Mapping[str, Any] | None = None):
        if mesh not in DOUBLE_BODY_MESHES:
            raise ValueError(f"unknown mesh {mesh!r}; use one of {sorted(DOUBLE_BODY_MESHES)}")
        self.mesh, self.procs, self.iterations, self.keep_cases = mesh, procs, iterations, keep_cases
        self.conditions = dict(CONDITIONS if conditions is None else conditions)
        self.n_points = len(hull_points())

    def field_points(self, params: Mapping[str, float]) -> np.ndarray:
        V = hull_points(params)
        if len(V) != self.n_points:
            raise RuntimeError("the hull template changed its point count")
        return V

    def check(self, params: Mapping[str, float]) -> list[str]:
        issues: list[str] = []
        for v in VARIABLES:
            if v.name not in params:
                issues.append(f"missing {v.name}")
            elif not v.lower - 1e-9 <= float(params[v.name]) <= v.upper + 1e-9:
                issues.append(f"{v.name} = {params[v.name]:g} outside [{v.lower:g}, {v.upper:g}]")
        if issues:
            return issues
        try:
            hull, speed = design(params)
        except Exception as e:  # noqa: BLE001 - the geometry's own refusal is the outcome
            return [f"geometry: {type(e).__name__}: {e}"]
        issues += [f"hull: {m}" for m in hull.check()]
        issues += [m for m in self._sim(hull, speed).check() if not m.startswith("Froude")]
        fr = hull.froude(speed)
        if fr > 0.36:
            issues.append(f"Froude {fr:.3f}: the double body drops the wave resistance, which is the dominant part "
                          f"above ~0.35 -- quote the VOF route there")
        return issues

    def _sim(self, hull: HullForm, speed: float) -> ShipDoubleBody:
        return ShipDoubleBody(hull, speed=speed, mesh=self.mesh, procs=self.procs, iterations=self.iterations)

    def run(self, params: Mapping[str, float], workdir: str) -> SimOutcome:
        hull, speed = design(params)
        out = self._sim(hull, speed).run(workdir, self.procs)
        r = out["resistance"]
        meta = {"resistance": r, "coefficients": out["coefficients"], "info": out["info"], "qa": out["qa"],
                "params": {k: float(v) for k, v in params.items()}, "route": "double body"}
        values = {"Ct": r["Ct"], "Cf": r["Cf_field"], "Cpressure": r["Cp"], "Rt": r["Rt_N"],
                  "R_pressure": r["Rp_N"], "R_viscous": r["Rv_N"], "Cf_ittc57": r["Cf_ittc57"],
                  "form_factor": r["form_factor"]}
        bad = [k for k, v in values.items() if not math.isfinite(v)]
        if out["qa"] or bad:
            return SimOutcome(values, False, "; ".join(out["qa"] + ([f"non-finite {bad}"] if bad else [])),
                              float(out.get("seconds") or 0.0), None, meta)
        fields = {"cp": on_template(hull, out["result"].surface, "cp"),
                  "cf": on_template(hull, out["result"].surface, "cf")}
        return SimOutcome(values, True, "", float(out.get("seconds") or 0.0), fields, meta)


def info() -> dict[str, Any]:
    """What this domain is, for the reports: the variables, the fixed conditions and the mesh family."""
    return {"name": ShipHull.name, "variables": [v.name for v in VARIABLES], "conditions": CONDITIONS,
            "meshes": sorted(MESHES), "points": int(len(hull_points())), "model_length_m": MODEL_LENGTH,
            "outputs": list(OUTPUTS), "fields": ["cp", "cf", "wave"], "wave_shape": list(WAVE_SHAPE),
            "routes": {"vof": {"class": ShipHull.__name__, "meshes": sorted(MESHES), "outputs": list(OUTPUTS),
                               "fields": ["cp", "cf", "wave"], "cost": "hours per case"},
                       "double_body": {"class": ShipHullDoubleBody.__name__, "meshes": sorted(DOUBLE_BODY_MESHES),
                                       "outputs": list(DOUBLE_BODY_OUTPUTS), "fields": ["cp", "cf"],
                                       "cost": "minutes per case"}}}
