"""Ship resistance by the double-body (rigid lid) route: steady RANS on the hull and its mirror image, in minutes.

The two ways to get the resistance of a hull in this package are complements, not alternatives:

``ship_resistance``
    interFoam with a real free surface. It resolves the wave pattern, so it carries the wave resistance -- and it
    costs hours and a run of hundreds of ship lengths before the tank has settled (the honest number for the
    "8 h of CFD" in the reference). Use it for the wave elevation, the wave-making part and the visual reference.

this module
    the waterline is replaced by a plane of symmetry: the hull is mirrored about z = 0 and a single-phase steady
    RANS is solved around the resulting closed solid. No free surface, no wave resistance, no transient -- a case
    that finishes in minutes, which is what makes it usable as the generator of a surrogate's training set. What it
    does give is the **viscous** resistance split into friction and form, which is exactly the part the
    ITTC-78 route needs::

        Ct = (1 + k) Cf        with Cf from the ITTC-57 line at the model Reynolds

so the form factor (1 + k) measured here is the one that closes that equation, and ``Cf`` read off the wall must
land on the ITTC-57 value or the run is not trustworthy (that comparison is a check, not a comfort).

The mirror is not the same as a ``symmetryPlane`` patch in one respect only: a symmetry patch halves the cell count.
Here both halves are meshed, which costs twice the cells and saves the snappy special case (a hull that crosses the
symmetry plane needs freeboard and a clipped patch). For a 3 m model that is the right trade; for a full-scale hull
with a fine mesh, switch to a half domain.

    from pinneapple_simulation.naval.hull_form import HullForm
    from pinneapple_simulation.naval.ship_double_body import ShipDoubleBody

    hull = HullForm(L=3.0, L_B=10.0, B_T=1.6, cb=4 / 9, waterline_exponent=2.0, fullness=1.0, section_exponent=2.0)
    case = ShipDoubleBody(hull, speed=hull.speed_for_froude(0.30), mesh="L1")
    print(case.check())
    out = case.run("pin-runs/db-wigley", procs=8, log=print)
    print(out["resistance"])          # Rt, Rp, Rv, Ct, Cf, 1 + k, y+
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pinneapple_simulation.naval.hull_form import NU_WATER, RHO_WATER, HullForm

#: Ordinal meshes, as ``(cells per ship length, (min, max) snappy surface level, prism layers)``. The surface level is
#: in background cells, so the hull cell is ``L / (per_length * 2**level)``; with ``layers`` the first cell is about a
#: third of that, which puts y+ in the wall-function band at model Reynolds numbers (checked after the run).
MESHES: dict[str, tuple[int, tuple[int, int], int]] = {
    "L0": (20, (2, 2), 0),
    "L1": (32, (2, 3), 3),
    "L2": (48, (3, 4), 3),
}

YPLUS_RANGE = (30.0, 300.0)          # wall-function validity on the hull
SETTLED_TOL = 0.01                   # max relative drift of the force over the last written iterations


@dataclass
class ShipDoubleBody:
    """Steady single-phase RANS around ``hull`` mirrored about the waterline.

    speed (m/s), mesh ("L0" | "L1" | "L2" or an explicit ``cells_per_length``), procs, iterations; nu / rho default to
    sea water. ``domain`` is the box in ship lengths (upstream, downstream, half width, half height); ``layers``
    overrides the mesh's prism layers and ``write_every`` the interval of the force history (0: none)."""
    hull: HullForm
    speed: float
    mesh: str = "L1"
    procs: int = 8
    iterations: int = 1500
    nu: float = NU_WATER
    rho: float = RHO_WATER
    cells_per_length: float | None = None
    layers: int | None = None
    domain: tuple[float, float, float, float] = (1.5, 4.0, 2.0, 0.8)
    write_every: int = 250
    title: str = "Ship resistance, double body"
    stl_stations: int = 121
    stl_sections: int = 32

    # ------------------------------------------------------------------ set-up
    def resolved_mesh(self) -> tuple[float, tuple[int, int], int]:
        if self.mesh not in MESHES:
            raise ValueError(f"unknown mesh {self.mesh!r}; choose one of {sorted(MESHES)}")
        per_len, level, layers = MESHES[self.mesh]
        return (float(self.cells_per_length or per_len), level,
                int(self.layers if self.layers is not None else layers))

    def check(self) -> list[str]:
        """Warnings about the set-up, before any solver time is spent."""
        out = list(self.hull.check())
        if self.speed <= 0:
            out.append(f"speed must be positive, got {self.speed}")
        per_len, level, _ = self.resolved_mesh()
        h = self.hull.L / per_len
        first = h / 2 ** level[1]
        if self.layers == 0 and first * self.speed / self.nu > YPLUS_RANGE[1] * 8:
            out.append(f"no prism layers and a {first * 1000:.1f} mm first cell: y+ will be far above the wall-function "
                       f"band, use layers>0 or a finer surface level")
        if self.hull.froude(self.speed) > 0.45:
            out.append(f"Fr = {self.hull.froude(self.speed):.2f}: above ~0.45 the double-body assumption degrades "
                       f"(the real case is dominated by waves) and this route is not the one to quote")
        return out

    def geometry(self) -> tuple[np.ndarray, np.ndarray]:
        return self.hull.surface_double_body(self.stl_stations, self.stl_sections)

    def flow(self):
        """The :class:`ExternalFlow` this case is: one body, the double-body solid, referenced to the wetted area."""
        from pinneapple_simulation.numerical_solvers.external_flow import ExternalFlow

        per_len, level, layers = self.resolved_mesh()
        V, F = self.geometry()
        return ExternalFlow(
            bodies={"hull": (V, F)}, speed=self.speed, nu=self.nu, rho=self.rho,
            ref_area=2.0 * self.hull.wetted_area,        # both sides of the mirror; Ct is then F / (q A_wet)
            ref_length=self.hull.L, resolution="medium", cells_per_length=per_len, surface_level=level,
            layers=layers, iterations=self.iterations, write_every=self.write_every or None,
            turbulence="kOmegaSST", title=self.title, domain=self.domain)

    # ------------------------------------------------------------------ run
    def run(self, workdir: str, procs: int | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
        """Write, solve and read the case; returns the resistance dictionary and the fields behind it."""
        import time
        t0 = time.perf_counter()
        flow = self.flow()
        info = flow.write(workdir, int(procs or self.procs))
        if log:
            log(f"double body: background cell {info['background_cell']:.4f} m, surface level "
                f"{tuple(info['surface_level'])}, {info['layers']} layers; L = {self.hull.L:g} m, "
                f"U = {self.speed:g} m/s, Re = {self.hull.reynolds(self.speed):.3g}")
        flow.run(workdir, int(procs or self.procs), log)
        result = flow.read(workdir)
        history = flow.force_history(workdir) if self.write_every else []
        out = {"coefficients": result.coefficients, "info": info, "result": result,
               "seconds": round(time.perf_counter() - t0, 1),
               "resistance": self.resistance_of(result), "history": history,
               "settled": _settled(history), "qa": []}
        out["qa"] = self.qa_checks(out["resistance"], history)
        with open(os.path.join(workdir, "pinneapple_resistance.json"), "w") as f:
            json.dump({k: v for k, v in out.items() if k != "result"}, f, indent=1, default=_jsonable)
        if log:
            r = out["resistance"]
            log(f"  Rt {r['Rt_N']:.1f} N (form {r['Rp_N']:.1f} + friction {r['Rv_N']:.1f}), Ct {r['Ct']:.5f}, "
                f"Cf {r['Cf_field']:.5f} (ITTC-57 {r['Cf_ittc57']:.5f}), 1+k {r['form_factor']:.3f}")
            for w in out["qa"]:
                log(f"  ! {w}")
        return out

    # ------------------------------------------------------------------ results
    def resistance_of(self, result) -> dict[str, Any]:
        """The coefficients of a :class:`FlowResult`, in resistance language.

        ``Ct`` uses the wetted area, so ``Rt = Ct * 0.5 * rho * U² * A_wet``; ``Cf_field`` is the area-weighted mean
        of the skin friction on the submerged half, which is the number to compare with the ITTC-57 line; the form
        factor is ``Ct / Cf_field``, the (1 + k) of the ITTC-78 route."""
        c = result.coefficients
        q = 0.5 * self.rho * self.speed ** 2
        A = float(self.hull.wetted_area)
        s = result.surface
        wet = s["xyz"][:, 2] < -1e-9
        cf = s["cf"][wet]
        w = s["area"][wet] if "area" in s else np.ones(cf.size)   # area-weighted, so a fine patch cannot skew it
        cf_field = float(np.average(cf, weights=w)) if cf.size else float("nan")
        yp = s["yplus"][wet] if "yplus" in s else np.array([])
        rv = float(c["CD_friction"]) * q * A
        rp = float(c["CD_pressure"]) * q * A
        return {
            "speed": self.speed, "Re": self.hull.reynolds(self.speed), "Fr": self.hull.froude(self.speed),
            "wetted_area": A, "cells": int(c.get("cells", 0)),
            "Rt_N": rp + rv, "Rp_N": rp, "Rv_N": rv,
            "Ct": float(c["CD"]), "Cp": float(c["CD_pressure"]), "Cv": float(c["CD_friction"]),
            "Cf_field": cf_field, "Cf_ittc57": float(self.hull.ittc57_cf(self.hull.reynolds(self.speed))),
            "form_factor": float(c["CD"]) / cf_field if cf_field else float("nan"),
            "Rt_check_N": float(c["CD"]) * q * A,
            "yplus_median": float(np.median(yp)) if yp.size else float("nan"),
            "yplus_p10": float(np.percentile(yp, 10)) if yp.size else float("nan"),
            "yplus_p90": float(np.percentile(yp, 90)) if yp.size else float("nan"),
            "yplus_band_pct": float(np.mean((yp >= YPLUS_RANGE[0]) & (yp <= YPLUS_RANGE[1])) * 100) if yp.size else float("nan"),
        }

    def qa_checks(self, r: dict[str, Any], history: Sequence[dict[str, Any]]) -> list[str]:
        """What has to be true before the number is quotable: wall-function band, friction against ITTC-57, and
        forces that have stopped moving."""
        out = []
        if r["yplus_band_pct"] < 90:
            out.append(f"y+ in band on {r['yplus_band_pct']:.0f}% of the hull (median {r['yplus_median']:.0f}): "
                       f"the wall function is outside its validity; refine the surface or add layers")
        dev = (r["Cf_field"] / r["Cf_ittc57"] - 1.0) * 100 if r["Cf_ittc57"] else float("nan")
        if abs(dev) > 10:
            out.append(f"mean skin friction {r['Cf_field']:.5f} is {dev:+.0f}% off the ITTC-57 line "
                       f"({r['Cf_ittc57']:.5f}): the friction part is not resolved")
        if history and not _settled(history):
            last = history[-1]["CD"]
            out.append(f"the force has not stopped moving over the last written iterations (CD {last:.5f}): "
                       f"run longer or average the tail")
        return out

    def field_points(self, n_stations: int = 81, n_sections: int = 24) -> dict[str, np.ndarray]:
        """The hull template the surrogate and the dashboard sample: the submerged half only."""
        return self.hull.surface(n_stations, n_sections)


def _settled(history: Sequence[dict[str, Any]]) -> bool:
    """True when the last four written iterations agree to ``SETTLED_TOL``."""
    if len(history) < 4:
        return False
    tail = [float(h["CD"]) for h in history[-4:]]
    span = max(tail) - min(tail)
    return span <= SETTLED_TOL * max(abs(tail[-1]), 1e-12)


def _jsonable(v: Any):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


__all__ = ["MESHES", "SETTLED_TOL", "YPLUS_RANGE", "ShipDoubleBody"]
