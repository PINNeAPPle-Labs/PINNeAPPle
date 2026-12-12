"""Ship resistance and the flow around a hull in OpenFOAM (interFoam, volume of fluid, k-omega SST).

One object takes a :class:`~pinneapple_simulation.naval.hull_form.HullForm` and a speed, writes a complete
free-surface case (``FreeSurfaceFlow``: a background box with named outer patches, the hull as an obstacle with
prism layers, snappyHexMesh), runs it, and reads back what a resistance study needs:

* **total resistance** ``Rt`` and its split into pressure and friction, from the wall faces of the hull (kinematic
  pressure ``p_rgh`` of the VOF solver turned into static pressure with the local mixture density, plus the wall
  shear the wall function imposes on the first cell);
* **the resistance coefficient** ``Ct = Rt / (0.5 rho S U^2)`` on the wetted area, next to the ITTC-57 friction line
  for the same Reynolds number, so the friction part of the answer is checked against the standard line and not only
  against itself;
* **the fields a surrogate is trained on**: the pressure coefficient and the skin-friction coefficient on a fixed
  template of points on the hull (the same material points for every design), and the free-surface elevation on a
  fixed grid over the wave zone;
* **a time history** of ``Rt`` over the written times, which is what says whether the run settled.

What this is not: no propeller, no sinkage and trim (the hull is captive at its static attitude), no dynamic trim,
no transom dry-out model. Those change the resistance of a real ship by percent, and they are stated in every
report this module writes rather than hidden.

Boundary conditions: uniform velocity and liquid fraction 1 at the inlet, open (total pressure) at the outlet and the
atmosphere, slip on the sides and the bottom, no-slip with wall functions on the hull. Gravity is 9.81 m/s2 down,
the liquid level at z = 0 and the hull's waterline at z = 0 as well, so the static attitude is the design one.

    hull = HullForm()                                   # the Wigley model, 3 m
    sim = ShipResistance(hull, speed=1.63, mesh="campaign", end_time=6.0)
    sim.check()                                         # in words, before anything is meshed
    meta = sim.run("runs/wigley_fr30", procs=8)         # mesh + solve + read back
    meta["Rt"], meta["Ct"], meta["cf_ittc57"], meta["cells"]
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import hull_form as hf
from .hull_form import HullForm

__all__ = ["MESHES", "ShipResistance", "FreeSurfaceFields", "resistance_of", "wave_elevation",
           "hull_template", "qa_checks", "DEFAULT_SPEED"]

# The mesh family: one geometric refinement ratio (sqrt(2)) for the grid-convergence study and "campaign", the member
# the design of experiments runs on. `surface_level` is the snappy level on the hull, `far_level` the level of the box
# around it (the near field, where the waves and the boundary layer are), `cell` the background cell in metres.
MESHES: dict[str, dict[str, Any]] = {
    "L0": {"cell": 0.60, "surface_level": 3, "far_level": 2, "layers": 2},
    "L1": {"cell": 0.42, "surface_level": 4, "far_level": 3, "layers": 3},
    "L2": {"cell": 0.30, "surface_level": 5, "far_level": 4, "layers": 4},
    "campaign": {"cell": 0.42, "surface_level": 4, "far_level": 3, "layers": 3},
}

DEFAULT_SPEED = 1.63          # m/s: Froude 0.30 on the 3 m Wigley model, the classic resistance comparison


@dataclass
class ShipResistance:
    """interFoam resistance of one hull at one speed. ``mesh``: a key of :data:`MESHES`; ``end_time`` (s): how much
    physical time is solved; ``sample_every`` (s): how often a time is written (the resistance history is read from
    those). The domain extends ``upstream``, ``downstream``, ``half_width``, ``below`` and ``above`` lengths ``L`` from
    the hull."""
    hull: HullForm = field(default_factory=HullForm)
    speed: float = DEFAULT_SPEED
    mesh: str = "campaign"
    procs: int = 4
    end_time: float = 6.0
    sample_every: float = 0.25
    max_co: float = 10.0        # the DTCHull tutorial's own Courant targets for a hull at speed: 10 and 5, which is
    max_alpha_co: float = 5.0   # what makes a case minutes long instead of hours
    upstream: float = 1.5
    downstream: float = 4.0
    half_width: float = 1.5
    below: float = 1.0
    above: float = 0.5
    damping: float = 0.0        # strength d (1/s) of the wave-absorption zone at the outlet; 0 = no zone. A closed
    #                             tank keeps the wave it made: the longitudinal seiche (period 2L_box/sqrt(g h)) does not
    #                             decay inside a run of tens of seconds, so the pressure integral keeps swinging and Rt
    #                             never settles. The zone is a Darcy sink in the momentum equation, weighted by the
    #                             liquid fraction, so it damps the water and not the air. It is OFF by default because
    #                             d has to be tuned on the mesh in use (start near 2/t_wave and raise until the
    #                             resistance history flattens); a zone too strong reflects the wave back.
    damping_length: float = 0.15   # zone length, as a fraction of L, ending at the outlet face
    damping_quadratic: float = 0.0  # Forchheimer part f (1/m): |U| U, for a zone that absorbs the steep front too
    keep_cases: bool = True
    name = "OpenFOAM interFoam (VOF free surface, k-omega SST), captive hull"
    fidelity = "reference"
    outputs = ("Rt", "Ct", "R_pressure", "R_viscous", "Cpressure", "Cf", "Cf_ittc57", "wetted_area", "Re", "Froude",
               "cells", "wave_amplitude")
    field_names = ("cp", "cf", "wave")

    # ------------------------------------------------------------------ checks
    def check(self) -> list[str]:
        """The mesh name, the speed and the Froude number against the range this setup is meant for, and the hull's own
        geometry checks. Says what it checked; it does not run anything."""
        issues: list[str] = list(self.hull.check())
        if self.mesh not in MESHES:
            issues.append(f"unknown mesh {self.mesh!r}; use one of {sorted(MESHES)}")
        if self.speed <= 0:
            issues.append(f"speed must be positive, got {self.speed}")
        fr = self.hull.froude(self.speed)
        if not 0.05 <= fr <= 0.45:
            issues.append(f"Froude {fr:.3f} is outside 0.05-0.45: below it the wave resistance is at the level of the "
                          f"numerical noise of this mesh, above it the flow is transom-dry and partly turbulent "
                          f"breaking, which this incompressible VOF setup does not model")
        if self.damping > 0 and not 0.02 <= self.damping_length <= 0.5:
            issues.append(f"damping_length {self.damping_length:g} is outside 0.02-0.5 L: a shorter zone cannot absorb "
                          f"a wave of length ~2 pi U^2/g and a longer one eats into the domain the hull needs")
        if self.end_time * self.speed < 1.5 * self.hull.L:
            issues.append(f"end_time {self.end_time:g} s carries the hull {self.end_time * self.speed / self.hull.L:.2f} L "
                          f"only: the flow needs at least 1.5 L to develop")
        return issues

    # ------------------------------------------------------------------ case
    def case(self) -> tuple[dict, dict, dict]:
        """``(regions, roles, info)`` of the free-surface case: the hull as the obstacle and the box faces named."""
        regions, roles, info = self.hull.fluid_domain(
            self.speed, upstream=self.upstream, downstream=self.downstream, half_width=self.half_width,
            below=self.below, above=self.above, n_stations=81, n_sections=24)
        regions = {k: v for k, v in regions.items() if k == "hull"}
        info.update(box=self._box(), cell=MESHES[self.mesh]["cell"], hull=self.hull)
        return regions, roles, info

    def bounds(self) -> tuple[list[float], list[float]]:
        """The outer box of the domain, in the hull frame: the hull plus the margins ``upstream``/``downstream``/
        ``half_width``/``below``/``above`` (lengths L)."""
        L, T = self.hull.L, self.hull.T
        return ([round(-0.5 * L - self.upstream * L, 6), round(-self.half_width * L, 6),
                 round(-T - self.below * L, 6)],
                [round(0.5 * L + self.downstream * L, 6), round(self.half_width * L, 6),
                 round(self.above * L, 6)])

    def _box(self) -> dict[str, str]:
        """Which role each face of the background box takes."""
        return {"inlet": "x_min", "outlet": "x_max", "atmosphere": "z_max", "bottom": "z_min",
                "side_left": "y_max", "side_right": "y_min"}

    def flow(self):
        """The :class:`FreeSurfaceFlow` of this case (not written, not run)."""
        from ..numerical_solvers.free_surface import FreeSurfaceFlow, Phase
        regions, roles, info = self.case()
        m = MESHES[self.mesh]
        L, T = self.hull.L, self.hull.T
        hull_box = ([-0.5 * L - 0.1 * L, -0.10 * L, -T - 0.10 * L], [0.5 * L + 0.2 * L, 0.10 * L, 0.06 * L])
        # two bands around the waterline: the interface and the waves the hull raises are resolved at the far level
        # over the length the waves actually occupy, and one level coarser beyond it, where they only have to travel
        wave_band = ([-0.5 * L - 1.0 * L, -0.6 * L, -0.10 * L], [0.5 * L + 1.5 * L, 0.6 * L, 0.05 * L])
        wave_far = ([-0.5 * L - 1.2 * L, -0.9 * L, -0.10 * L], [0.5 * L + 3.0 * L, 0.9 * L, 0.05 * L])
        return FreeSurfaceFlow(
            regions=regions, roles={**roles, "inlet_air": "inlet_air"}, box=self._box(),
            box_bounds=self.bounds(),
            inlet_velocity={"inlet": (self.speed, 0.0, 0.0), "inlet_air": (self.speed, 0.0, 0.0)}, level=0.0,
            inlet_ramp=2.0,
            liquid=Phase("water", hf.RHO_WATER, hf.NU_WATER), gas=Phase("air", 1.2, 1.5e-5), sigma=0.074,
            end_time=self.end_time, delta_t=1e-4, max_co=self.max_co, max_alpha_co=self.max_alpha_co,
            max_delta_t=0.02,
            sample_every=self.sample_every, cell_size=m["cell"], surface_level={"hull": m["surface_level"]},
            refine_boxes=[tuple(hull_box) + (m["far_level"],), tuple(wave_band) + (m["far_level"],),
                          tuple(wave_far) + (m["far_level"] - 1,)],
            layers={"hull": m["layers"]},
            location_in_mesh=self._inside_point(), turbulence="kOmegaSST", decomposition="scotch",
            fv_options=self.fv_options())

    def damping_zone(self) -> tuple[list[float], list[float]] | None:
        """The box of the absorption zone, or None when it is off: the last ``damping_length`` L of the tank, full
        width, from below the keel to above the highest wave the inlet ramp can make."""
        if self.damping <= 0:
            return None
        lo, hi = self.bounds()
        L = self.hull.L
        x0 = hi[0] - self.damping_length * L
        # the whole depth and a hand's width of air: the air costs nothing (the sink is weighted by the liquid
        # fraction) and a crest taller than the zone would pass over it undamped
        top = min(hi[2], 0.1 * L)
        return [round(x0, 6), lo[1], lo[2]], [round(hi[0], 6), hi[1], round(top, 6)]

    def fv_options(self) -> str | None:
        """``constant/fvOptions`` with the absorption zone as an explicit porosity source, or None.

        The selection is geometric (a box), so no ``topoSet`` run and no cellZone come before the solver; the
        resistance is isotropic, and interFoam multiplies it by the liquid fraction, so the air over the waves is left
        alone."""
        zone = self.damping_zone()
        if zone is None:
            return None
        (x0, y0, z0), (x1, y1, z1) = zone
        d = float(self.damping)
        f = float(self.damping_quadratic)
        return f"""absorption
{{
    type            explicitPorositySource;
    selectionMode   geometric;
    selection
    {{
        zone
        {{
            action  use;
            source  box;
            min     ({x0} {y0} {z0});
            max     ({x1} {y1} {z1});
        }}
    }}
    explicitPorositySourceCoeffs
    {{
        type            DarcyForchheimer;
        UNames          (U);
        d               ({d:g} {d:g} {d:g});
        f               ({f:g} {f:g} {f:g});
        coordinateSystem
        {{
            origin  (0 0 0);
            e1      (1 0 0);
            e2      (0 0 1);
        }}
    }}
}}
"""

    def _inside_point(self) -> tuple[float, float, float]:
        """A point in the fluid, away from the hull and from any cell face: high on the inlet side."""
        lo, hi = self.bounds()
        L = self.hull.L
        return (float(lo[0] + 0.05 * L), float(lo[1] + 0.5 * (hi[1] - lo[1])), float(hi[2] - 0.25 * (hi[2] - lo[2])))

    # ------------------------------------------------------------------ run
    def run(self, workdir: str, procs: int | None = None,
            log: Callable[[str], None] = print) -> dict[str, Any]:
        """Write, mesh, solve, reconstruct and read back. ``workdir`` is the case directory (kept unless
        ``keep_cases`` is False, because a resistance number without its case is not evidence)."""
        t0 = time.perf_counter()
        procs = int(procs or self.procs)
        case = os.path.abspath(workdir)
        os.makedirs(os.path.dirname(case), exist_ok=True)
        flow = self.flow()
        meta: dict[str, Any] = {"ok": True, "error": "", "mesh": self.mesh, "procs": procs, "speed": self.speed,
                                "end_time": self.end_time, "Froude": self.hull.froude(self.speed),
                                "Re": self.hull.reynolds(self.speed), "hull": self.hull.__dict__}
        try:
            flow.write(case, procs)
            meta["timings_s"] = flow.run(case, procs, log=log)
            self._reconstruct(case, procs, log=log)
            meta.update(self._read_all(case))
        except Exception as e:  # noqa: BLE001 - the failure and its logs are the outcome
            meta.update(ok=False, error=f"{type(e).__name__}: {e}", seconds=time.perf_counter() - t0,
                        logs=self._log_tail(case))
            return meta
        bad = [k for k in self.outputs if isinstance(meta.get(k), float) and not math.isfinite(meta[k])]
        meta.update(ok=not bad, error=f"non-finite outputs {bad}" if bad else "",
                    seconds=time.perf_counter() - t0)
        return meta

    def _reconstruct(self, case: str, procs: int, log: Callable[[str], None] = print) -> None:
        """Bring the parallel times back into the case directory (``reconstructParMesh`` once, then every time, so
        the resistance history can be read)."""
        if procs <= 1:
            return
        _clean_subnormals(os.path.join(case))
        self._sh(case, "reconstructParMesh -constant", "reconstructMesh", log)
        self._sh(case, "reconstructPar", "reconstruct", log)

    @staticmethod
    def _sh(case: str, cmd: str, name: str, log: Callable[[str], None] = print) -> dict[str, float]:
        from ..numerical_solvers.external_flow import foam_bashrc
        t0 = time.time()
        full = f'source "{foam_bashrc()}" >/dev/null 2>&1; cd "{case}" && {{ {cmd} ; }} > log.{name} 2>&1'
        r = subprocess.run(["bash", "-c", full])
        dt = round(time.time() - t0, 1)
        log(f"  {name}: {dt} s (exit {r.returncode})")
        return {"name": name, "seconds": dt, "exit": r.returncode}

    @staticmethod
    def _log_tail(case: str, lines: int = 12) -> dict[str, str]:
        out = {}
        for name in ("snappyHexMesh", "checkMesh", "interFoam", "reconstruct"):
            p = os.path.join(case, f"log.{name}")
            if os.path.exists(p):
                with open(p, errors="replace") as f:
                    out[name] = "".join(f.readlines()[-lines:])
        return out

    # ------------------------------------------------------------------ reading
    def _read_all(self, case: str) -> dict[str, Any]:
        """Resistance at every written time, then the fields at the last one."""
        times = _time_dirs(case)
        if not times:
            raise FileNotFoundError(f"no written time with p_rgh in {case} (see log.interFoam)")
        history, last = [], None
        for t, name in times:
            cf = FreeSurfaceFields(case, name)
            r = cf.resistance(self.speed, self.hull.wetted_area)
            history.append({"t": t, **r})
            last = (t, cf, r)
        t_last, cf, r = last
        V, labels, _ = hull_template(self.hull)
        cp, cf_skin = cf.skin_on(V, self.speed)
        wave = cf.wave_elevation(self.hull, self.speed)
        cells = cf.n_cells
        q = 0.5 * hf.RHO_WATER * self.speed ** 2
        out = {"Rt": r["Rt"], "Ct": r["Ct"], "R_pressure": r["R_pressure"], "R_viscous": r["R_viscous"],
               "Cpressure": r["R_pressure"] / (q * r["wetted_area"]), "Cf": r["Cf"], "wetted_area": r["wetted_area"],
               "Cf_ittc57": self.hull.ittc57_cf(self.hull.reynolds(self.speed)), "cells": cells,
               "history": history, "t_last": t_last, "hull_cp": cp, "hull_cf": cf_skin,
               "hull_points": V, "hull_regions": labels, "wave": wave["h"], "wave_x": wave["x"],
               "wave_y": wave["y"], "wave_amplitude": wave["amplitude"], "yplus": cf.yplus(self.speed),
               "checkmesh": _check_mesh(case)}
        out["Rt_settled"] = _settled(history)
        out["convergence"] = _convergence(history)
        return out

    # ------------------------------------------------------------------ fields for a surrogate
    def field_points(self) -> np.ndarray:
        """The template points on the hull, the same for every design: ``(n, 3)`` in the hull frame."""
        V, _, _ = hull_template(self.hull)
        return V


# ---------------------------------------------------------------------- reading a case
class FreeSurfaceFields:
    """One written time of a free-surface case: the mesh geometry, ``p_rgh``, ``alpha.water``, ``U`` and the hull patch,
    with the reductions a resistance study and a field surrogate need."""

    def __init__(self, case: str, t: str | None = None):
        from pinneapple_data.cae.foam import read_field, read_polymesh
        from pinneapple_data.cae.geometry import cell_geometry, face_geometry, face_mesh
        self.case = case
        self.t = t or _latest(case)
        blobs = {}
        for f in ("points", "faces", "owner", "neighbour", "boundary"):
            p = os.path.join(case, "constant", "polyMesh", f)
            if os.path.exists(p):
                blobs[f"constant/polyMesh/{f}"] = open(p, "rb").read()
        for f in ("p_rgh", "U", "alpha.water"):
            blobs[f"{self.t}/{f}"] = open(os.path.join(case, self.t, f), "rb").read()
        self.mesh = read_polymesh(blobs)
        fm = face_mesh(self.mesh)
        self.fg = face_geometry(fm)
        self.cg = cell_geometry(fm, self.fg)
        nc = int(self.mesh.poly.n_cells)
        self.p_rgh = read_field(blobs[f"{self.t}/p_rgh"], nc)[0].ravel()
        self.U = read_field(blobs[f"{self.t}/U"], nc)[0]
        self.alpha = np.clip(read_field(blobs[f"{self.t}/alpha.water"], nc)[0].ravel(), 0.0, 1.0)
        self.n_cells = nc
        self.rho = self.alpha * hf.RHO_WATER + (1.0 - self.alpha) * 1.2
        self.z = self.cg["centres"][:, 2]

    # ------------------------------------------------------------------ hull surface
    def hull_patch(self) -> dict[str, Any] | None:
        for p in self.mesh.poly.patches:
            if p["name"] == "hull":
                return p
        return None

    def wall(self, speed: float, nu: float = hf.NU_WATER) -> dict[str, np.ndarray]:
        """Per hull face: centre, outward area vector, static pressure (Pa), the dynamic part (Pa), wall shear stress
        (Pa), Cp and Cf on ``0.5 rho U^2``, and y+ from the log law the wall function imposes."""
        p = self.hull_patch()
        if p is None:
            raise RuntimeError("the case has no hull patch")
        s, n = int(p["startFace"]), int(p["nFaces"])
        idx = np.arange(s, s + n)
        sf = self.fg["areas"][idx]                       # into the body? outward from the body, as the STL was built
        A = np.linalg.norm(sf, axis=1)
        nhat = sf / np.maximum(A, 1e-30)[:, None]
        own = self.mesh.poly.owner[idx]
        rho = self.rho[own]
        # p_rgh -> static: p_rgh = p - rho * (g . (x - hRef)), so p = p_rgh + rho * (g . x) with g = (0, 0, -9.81) and
        # hRef = 0 at the waterline. Below the surface this adds the hydrostatic head, which is what the hull carries.
        zf = self.fg["centres"][idx][:, 2]
        p_static = self.p_rgh[own] + rho * (-9.81) * zf          # total: what the hull carries
        p_dyn = self.p_rgh[own]                                  # p_rgh is the hydrostatic head taken out
        up = self.U[own]
        ut = up - (up * nhat).sum(1, keepdims=True) * nhat
        d = np.abs(((self.cg["centres"][own] - self.fg["centres"][idx]) * nhat).sum(1)) + 1e-12
        Ut = np.linalg.norm(ut, axis=1) + 1e-12
        utau = np.sqrt(nu * Ut / d)
        for _ in range(40):
            yp = np.maximum(d * utau / nu, 1e-6)
            utau = np.where(yp > 11.25, Ut * 0.41 / np.log(9.8 * yp), np.sqrt(nu * Ut / d))
        tau_w = rho * utau ** 2
        q = 0.5 * hf.RHO_WATER * float(speed) ** 2
        # the deck is the waterline plane, not a wetted surface: it carries no water, and its no-slip faces would add
        # a friction the ship does not have
        wetted = zf < -1e-9
        # Cp is quoted against the hydrostatic head, as a towing tank does: the head integrates to exactly zero along
        # the hull (Archimedes), so keeping it in the coefficient only buries the dynamic pressure under rho g z
        return {"xyz": self.fg["centres"][idx], "area_vec": sf, "area": A, "normal": nhat, "p": p_static,
                "p_dyn": p_dyn, "cp": p_dyn / q, "cp_static": p_static / q, "tau": tau_w, "cf": tau_w / q,
                "ut": ut, "Umag": Ut, "yplus": d * utau / nu, "wetted": wetted}

    def resistance(self, speed: float, wetted_area: float | None = None) -> dict[str, float]:
        """Pressure and viscous resistance in x, the total and its coefficient, on the wetted surface below the
        waterline (``wetted_area`` when given: the closed-form area of the form, which does not carry the
        discretisation error of the surface mesh).

        The pressure integral uses the dynamic part only. The hydrostatic head integrates to exactly zero along x
        (its resultant is the buoyancy, vertical), so including it would add a large number that has to cancel to
        nothing -- and on a hull discretised with flat facets it does not cancel exactly, which is how a resistance
        comes out the wrong sign."""
        w = self.wall(speed)
        m = w["wetted"]
        area, normal, p, tau = w["area"][m], w["normal"][m], w["p_dyn"][m], w["tau"][m]
        ut, Umag = w["ut"][m], w["Umag"][m]
        # the fluid pushes the hull along -n (n is the body's outward normal) and drags it along the wall-tangential flow
        R_p = float(-(p * area * normal[:, 0]).sum())
        R_v = float((tau * area * ut[:, 0] / np.maximum(Umag, 1e-12)).sum())
        S = float(wetted_area if wetted_area is not None else area.sum())
        q = 0.5 * hf.RHO_WATER * speed ** 2
        return {"R_pressure": R_p, "R_viscous": R_v, "Rt": R_p + R_v, "wetted_area": S,
                "Ct": (R_p + R_v) / (q * S), "Cf": R_v / (q * S),
                "Cp_mean": float(w["cp"][m].mean()), "yplus_mean": float(w["yplus"][m].mean())}

    def skin_on(self, V: np.ndarray, speed: float) -> tuple[np.ndarray, np.ndarray]:
        """Cp and Cf of the nearest hull face for every template vertex."""
        from scipy.spatial import cKDTree
        w = self.wall(speed)
        _, j = cKDTree(w["xyz"]).query(V)
        return w["cp"][j], w["cf"][j]

    def wave_elevation(self, hull: HullForm, speed: float, nx: int = 61, ny: int = 31) -> dict[str, Any]:
        """Free-surface elevation on a fixed grid around the hull.

        Taken from the interface cells of the VOF solution (``0.2 < alpha < 0.8``) as the mean z of the interface cells
        that fall in each grid cell; a grid point with no interface cell in it is filled by nearest neighbour. This
        keeps the whole wave field without a sampling function object, at the resolution of the interface cells."""
        from scipy.interpolate import griddata
        m = (self.alpha > 0.2) & (self.alpha < 0.8)
        if not m.any():
            zeros = dict(h=np.zeros(nx * ny), x=np.zeros(nx * ny), y=np.zeros(nx * ny), amplitude=0.0,
                         crest=np.zeros(nx * ny), trough=np.zeros(nx * ny))
            return zeros
        P, Z = self.cg["centres"][m], self.z[m]
        L, B = hull.L, hull.B
        x = np.linspace(-0.5 * L - 1.0 * L, 0.5 * L + 3.0 * L, nx)
        y = np.linspace(-0.9 * L, 0.9 * L, ny)
        X, Y = np.meshgrid(x, y, indexing="ij")
        gx, gy = X.ravel(), Y.ravel()
        h = griddata(P[:, :2], Z, (gx, gy), method="nearest")
        # mask the points inside the hull footprint (the deck is not a wave)
        inside = (gx > -0.5 * L) & (gx < 0.5 * L) & (np.abs(gy) < 0.5 * B)
        h = np.where(inside, np.nan, h)
        amp = float(np.nanmax(np.abs(h))) if np.isfinite(h).any() else 0.0
        return dict(h=h, x=gx, y=gy, amplitude=amp, crest=float(np.nanmax(h)), trough=float(np.nanmin(h)))

    def yplus(self, speed: float) -> dict[str, float]:
        yp = self.wall(speed)["yplus"]
        return {"mean": float(yp.mean()), "p05": float(np.percentile(yp, 5)), "p95": float(np.percentile(yp, 95)),
                "max": float(yp.max()), "frac_30_300": float(np.mean((yp >= 30) & (yp <= 300)))}



def hull_template(hull: HullForm, n_stations: int = 41, n_sections: int = 17) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The fixed set of material points on the hull every design is sampled at, with the region label of each
    ("bottom", "bow", "side" or "stern"), so a field surrogate has the same input for every hull."""
    si = np.linspace(-1.0, 1.0, int(n_stations))
    ej = np.linspace(0.0, 1.0, int(n_sections))
    P = hull._points(si[:, None], ej[None, :])
    half = P.reshape(-1, 3)
    V = np.concatenate([half, half * np.array([1.0, -1.0, 1.0])], axis=0)
    s = np.repeat(si, len(ej))
    s = np.concatenate([s, s])
    eta = np.tile(ej, len(si))
    eta = np.concatenate([eta, eta])
    labels = np.where(eta > 0.85, "bottom", np.where(s > 0.75, "bow", np.where(s < -0.75, "stern", "side"))).astype("<U8")
    return V, labels, s


def resistance_of(case: str, speed: float, time: str | None = None) -> dict[str, float]:
    """Resistance of an existing case at one time (the last by default)."""
    return FreeSurfaceFields(case, time).resistance(speed)


def wave_elevation(case: str, hull: HullForm, speed: float, time: str | None = None) -> dict[str, Any]:
    """Free-surface elevation of an existing case."""
    return FreeSurfaceFields(case, time).wave_elevation(hull, speed)


# ---------------------------------------------------------------------- helpers
_SUBNORMAL = re.compile(rb"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)[eE]-(?:3(?:0[89]|[1-9]\d)|[4-9]\d\d)(?![\w.])")
_NOT_A_NUMBER = re.compile(rb"(?<![\w.])[-+]?(?:nan|inf)(?![\w.])", re.IGNORECASE)


def _clean_subnormals(case: str) -> int:
    """Replace the subnormal doubles the VOF solve leaves in the gas phase by zero, in the written processor fields.

    ``interFoam`` writes values like ``8.1e-315`` in cells that hold no liquid (the limiter's own noise), and
    OpenFOAM's ASCII reader rejects a subnormal with "Bad token - could not get scalar value", so ``reconstructPar``
    of an otherwise healthy run stops. Zero is what those numbers mean: they are below the smallest normal double and
    several hundred orders of magnitude under any physical alpha. Returns the number of files touched."""
    n = 0
    for root, _dirs, files in os.walk(case):
        if not any(part.startswith("processor") for part in os.path.relpath(root, case).split(os.sep)):
            continue
        if not os.path.basename(root).replace(".", "").isdigit():
            continue                                    # only the written times, not the mesh
        for f in files:                                 # every field of the time, auxiliary ones included
            p = os.path.join(root, f)
            with open(p, "rb") as fh:
                txt = fh.read()
            fixed = _NOT_A_NUMBER.sub(b"0", _SUBNORMAL.sub(b"0", txt))
            if fixed != txt:
                with open(p, "wb") as fh:
                    fh.write(fixed)
                n += 1
    return n


def _is_num(d: str) -> bool:
    try:
        float(d)
        return True
    except ValueError:
        return False


def _time_dirs(case: str) -> list[tuple[float, str]]:
    """``[(time, directory name)]`` of the written times that have a pressure field, oldest first."""
    out = [(float(d), d) for d in os.listdir(case)
           if _is_num(d) and os.path.exists(os.path.join(case, d, "p_rgh"))]
    return sorted(out)


def _latest(case: str) -> str:
    ts = _time_dirs(case)
    if not ts:
        raise FileNotFoundError(f"no time with p_rgh in {case}")
    return ts[-1][1]


def _settled(history: Sequence[Mapping[str, float]]) -> float:
    """Relative spread of Rt over the last third of the run: the number that says whether the run can be quoted."""
    if len(history) < 3:
        return float("nan")
    tail = [h["Rt"] for h in history[len(history) // 3 * 2:]]
    mean = float(np.mean(tail))
    return float((max(tail) - min(tail)) / abs(mean)) if mean else float("nan")


def _convergence(history: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    if len(history) < 3:
        return {"n_times": len(history), "note": "too few written times to judge convergence"}
    tail = [h["Rt"] for h in history[len(history) // 3 * 2:]]
    return {"n_times": len(history), "Rt_last": tail[-1], "Rt_mean_tail": float(np.mean(tail)),
            "Rt_spread_tail": _settled(history), "t_first": history[0]["t"], "t_last": history[-1]["t"]}


def _check_mesh(case: str) -> dict[str, Any]:
    """The headline lines of checkMesh: cells, and whether it reports a mesh OK."""
    p = os.path.join(case, "log.checkMesh")
    out: dict[str, Any] = {}
    if not os.path.exists(p):
        return out
    with open(p, errors="replace") as f:
        txt = f.read()
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("cells:"):
            out["cells"] = int(s.split()[1])
        elif s.startswith("Mesh OK"):
            out["ok"] = True
        elif "Failed" in s and "mesh checks" in s:
            out["ok"] = False
        elif s.startswith("Max aspect ratio:"):
            out["max_aspect_ratio"] = float(s.split()[-1])
        elif s.startswith("Max non-orthogonality"):
            out["max_non_orthogonality"] = float(s.split()[-1])
    return out


def qa_checks(meta: Mapping[str, Any], limits: Mapping[str, float] | None = None) -> dict[str, Any]:
    """The checks a resistance number needs before it is used, each with its value and its verdict."""
    lim = {"yplus_mean": (30.0, 300.0), "settled": 0.05, "cells": (50_000, 5_000_000)}
    lim.update(limits or {})
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, value: Any = None, limit: Any = None, reason: str = "", critical: bool = True):
        checks.append({"name": name, "ok": bool(ok), "value": value, "limit": limit, "reason": reason,
                       "critical": critical})

    cm = meta.get("checkmesh") or {}
    add("mesh_ok", cm.get("ok") is True, cm.get("ok"), True, "checkMesh reports the mesh as a valid one")
    n = meta.get("cells")
    add("cells", bool(n) and lim["cells"][0] <= n <= lim["cells"][1], n, lim["cells"],
        "the near-wall and wave resolution of this setup lives in this range")
    yp = (meta.get("yplus") or {}).get("mean")
    add("yplus_mean", yp is not None and lim["yplus_mean"][0] <= yp <= lim["yplus_mean"][1], yp, lim["yplus_mean"],
        "wall functions are valid in the log layer; outside it the friction part of Rt is not")
    st = meta.get("Rt_settled")
    add("Rt_settled", st is not None and np.isfinite(st) and st <= lim["settled"], st, lim["settled"],
        "the spread of Rt over the last third of the run")
    hist = meta.get("history") or []
    add("history", len(hist) >= 5, len(hist), 5, "written times to read the resistance history from")
    return {"checks": checks, "passed": all(c["ok"] for c in checks if c["critical"]),
            "failed": [c["name"] for c in checks if not c["ok"] and c["critical"]]}
