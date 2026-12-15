"""The check battery the decision rests on, written against the values each check measured.

Every check returns a :class:`~pinneapple_veriphysics.check_record.CheckResult`: the value, the threshold it was
compared with, the unit, what it means in words and the evidence it was computed from. Nothing here decides a status
by itself -- :mod:`pinneapple_veriphysics.contracts` does that, from the contract the example declares -- and a check
that could not be asked is ``not run``, never a pass.

The checks fall in four families:

* **conservation** -- the net flux through a closed control box, and the pointwise continuity residual of the velocity
  field, both measured on the same lattice for the reference and the prediction;
* **momentum** -- the steady incompressible momentum balance ``u.grad(u) + grad(p)/rho - nu lap(u)`` evaluated on the
  prediction and normalised by the size of its own terms;
* **physical consistency** -- the pressure coefficient inside the range incompressible flow allows, and the pressure
  drag the *field* integrates to against the drag the *scalar* model states (the two halves of one prediction telling
  the same story);
* **evidence** -- agreement with an independent reference run this design did not see, and whether the query is inside
  the domain the evidence covers at all.

The tolerances are read from ``configs/challenge.json``; the file records, per check, the evidence the number came
from. The conservation and momentum thresholds are calibrated once, on the *reference* fields, before any model is
evaluated, and the measured reference level is recorded beside them (see ``results/tolerances.json``).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from pinneapple_veriphysics.check_record import CheckReport, CheckResult

from . import config, volume

__all__ = ["FieldCase", "control_box", "mass_balance", "continuity_residual", "momentum_residual",
           "pressure_bounds", "wall_flux", "battery", "reference_checks", "state_of", "tolerances"]


def tolerances() -> dict[str, float]:
    """The thresholds the checks compare against: the declared ones, raised to twice the measured reference level
    where stage 3 found the reference itself noisier (``results/tolerances.json``), and the declared ones otherwise."""
    path = os.path.join(config.RESULTS, "tolerances.json")
    if os.path.exists(path):
        with open(path) as f:
            return {k: float(v) for k, v in json.load(f)["effective"].items()}
    return {k: config.tolerance(k) for k in config.acceptance()}


@dataclass
class FieldCase:
    """What a model says about one design: the volume on the lattice, the skin field, and the scalars."""

    id: str
    params: dict[str, float]
    U: np.ndarray
    p: np.ndarray
    inside: np.ndarray
    cp: np.ndarray | None = None                # on the 1751 template points
    cd: float | None = None
    cl: float | None = None
    cd_pressure: float | None = None
    source: str = "prediction"                  # "reference" | "prediction" | "perturbed"
    note: str = ""

    @property
    def speed(self) -> np.ndarray:
        return volume.speed(self.U)


def _space(axis: tuple[int, int], n: int) -> np.ndarray:
    return np.linspace(axis[0], axis[1], n)


def control_box(lat: volume.Lattice) -> dict[str, Any]:
    """The closed box the mass balance integrates over: the whole lattice, which contains the body.

    The box faces never cut the body (the nose sits at x = 0, the lattice starts half a body length upstream; the roof
    is at 0.288 m, the lattice goes to 0.97 m; the ground is a wall with no normal velocity). So for an incompressible
    field the flux through the five fluid faces must integrate to zero, whatever the body does inside.
    """
    return {"x": (float(lat.xs[0]), float(lat.xs[-1])), "y": (float(-lat.ys[-1]), float(lat.ys[-1])),
            "z": (float(lat.zs[0]), float(lat.zs[-1]))}


def mass_balance(lat: volume.Lattice, U: np.ndarray) -> dict[str, Any]:
    """Net volume flux through the control box and the total flux through it, on the full-width field.

    Uses ``pinneapple_check.balances.grid_mass`` -- the same operator the physics linter applies to a stored field --
    so the number a prediction is judged by is computed by the code that judges stored results.
    """
    from pinneapple_check.balances import grid_mass

    ys, g = volume.full_vector(lat, U)
    vel = [g[..., 0], g[..., 1], g[..., 2]]
    out = grid_mass([lat.xs, ys, lat.zs], ["x", "y", "z"], vel)
    total = float(out["total"]) or 1e-30
    return {"net": float(out["net"]), "total": total, "relative": abs(float(out["net"])) / total,
            "patches": {k: float(v) for k, v in out["patches"].items()}, "uref": float(out["uref"])}


def _fluid_interior(lat: volume.Lattice, inside: np.ndarray, margin: int = 2) -> np.ndarray:
    """Mask of the full-width lattice points where the flow is resolved: not in the body, not on a boundary."""
    _, full_inside = volume.full(lat, inside.astype(float))
    solid = full_inside > 0.5
    ok = ~solid
    # the two lattice cells that touch the body hold the wall-function layer, which the lattice does not resolve:
    # a divergence or momentum residual measured there measures the interpolation, not the field
    for axis in range(3):
        for shift in (-2, -1, 1, 2):
            ok &= ~np.roll(solid, shift, axis=axis)
    ok[:margin, :, :] = ok[-margin:, :, :] = False
    ok[:, :margin, :] = ok[:, -margin:, :] = False
    ok[:, :, :margin] = ok[:, :, -margin:] = False
    # the ground layer is wall-modelled too
    ok[:, :, :4] = False
    return ok


def continuity_residual(lat: volume.Lattice, U: np.ndarray, inside: np.ndarray) -> dict[str, Any]:
    """rms(div u) normalised by the rms of the velocity gradients that form it, on the resolved region.

    A field that has been made divergence-free by construction scores well here and can still be wrong: this is the
    check that characterises a field as a solution of the continuity equation at the resolution it is shown at, not
    as a solution of the problem.
    """
    ys, g = volume.full_vector(lat, U)
    dx, dy, dz = lat.spacing
    ux, uy, uz = g[..., 0], g[..., 1], g[..., 2]
    div = (np.gradient(ux, axis=0, edge_order=2) / dx + np.gradient(uy, axis=1, edge_order=2) / dy
           + np.gradient(uz, axis=2, edge_order=2) / dz)
    m = _fluid_interior(lat, inside)
    scale = math.sqrt(float(np.mean((np.gradient(ux, axis=0, edge_order=2) / dx)[m] ** 2)))
    scale += math.sqrt(float(np.mean((np.gradient(uy, axis=1, edge_order=2) / dy)[m] ** 2)))
    scale += math.sqrt(float(np.mean((np.gradient(uz, axis=2, edge_order=2) / dz)[m] ** 2)))
    rms = math.sqrt(float(np.mean(div[m] ** 2)))
    relative = rms / scale if scale > 1e-12 else (0.0 if rms < 1e-12 else float("inf"))
    _, inside_full = volume.full(lat, inside.astype(float))
    mid = div[:, div.shape[1] // 2, :].copy()
    mid[inside_full[:, inside_full.shape[1] // 2, :] > 0.5] = np.nan
    return {"rms_div": rms, "scale": scale, "relative": relative, "points": int(m.sum()), "div": mid}


def momentum_residual(lat: volume.Lattice, U: np.ndarray, p: np.ndarray, inside: np.ndarray,
                      nu: float = 1.5e-5) -> dict[str, Any]:
    """Steady incompressible momentum residual of the field, normalised by the size of its own terms.

    ``u.grad(u) + grad(p) - nu lap(u)``, with the pressure the solver writes (kinematic, m^2/s^2) and ``rho = 1``.
    The viscous term is three orders of magnitude below the convective one for this flow at this resolution and is
    included anyway, because a field can only be called a solution of the equation that was written.
    """
    ys, g = volume.full_vector(lat, U)
    _, pg = volume.full(lat, np.asarray(p, float))
    dx, dy, dz = lat.spacing

    def d(a, axis, order=1):
        return np.gradient(a, axis=axis, edge_order=2) / (dx, dy, dz)[axis]

    ux, uy, uz = g[..., 0], g[..., 1], g[..., 2]
    resid = []
    for comp, u in enumerate((ux, uy, uz)):
        conv = ux * d(u, 0) + uy * d(u, 1) + uz * d(u, 2)
        visc = nu * (d(d(u, 0), 0) + d(d(u, 1), 1) + d(d(u, 2), 2))
        resid.append(conv + d(pg, comp) - visc)
    resid = np.stack(resid, -1)
    m = _fluid_interior(lat, inside)
    # the scales of the terms themselves: the convective term and the pressure gradient
    conv_scale = []
    for u in (ux, uy, uz):
        conv = ux * d(u, 0) + uy * d(u, 1) + uz * d(u, 2)
        conv_scale.append(math.sqrt(float(np.mean(conv[m] ** 2))))
    p_scale = [math.sqrt(float(np.mean(d(pg, c)[m] ** 2))) for c in range(3)]
    scale = sum(conv_scale) + sum(p_scale)
    rms = math.sqrt(float(np.mean(resid[m] ** 2)))
    relative = rms / scale if scale > 1e-12 else (0.0 if rms < 1e-12 else float("inf"))
    return {"rms": rms, "scale": scale, "relative": relative, "points": int(m.sum())}


def pressure_bounds(cp: np.ndarray, low: float = -3.0, high: float = 1.05) -> dict[str, Any]:
    """Share of the surface where Cp leaves the range incompressible flow allows, and the extremes."""
    cp = np.asarray(cp, float)
    outside = (cp < low) | (cp > high)
    return {"fraction": float(np.mean(outside)), "min": float(cp.min()), "max": float(cp.max()),
            "low": low, "high": high}


def wall_flux(lat: volume.Lattice, U: np.ndarray, inside: np.ndarray) -> dict[str, Any]:
    """Velocity just outside the body surface, as a fraction of the freestream: the wall is a no-slip surface.

    Taken on the first lattice plane outside the body, not on the surface itself (the lattice has no point there), so
    it is a *bound*: a field that carries a large velocity on the cells that touch the body is not a wall-bounded flow.
    """
    _, g = volume.full_vector(lat, U)
    _, m_in = volume.full(lat, inside.astype(float))
    # a cell touches the body when it is fluid and one of its six neighbours is inside
    touches = np.zeros_like(m_in, dtype=bool)
    inside_full = m_in > 0.5
    for axis in range(3):
        for shift in (-1, 1):
            touches |= np.roll(inside_full, shift, axis=axis)
    touches &= ~inside_full
    sp = np.linalg.norm(g, axis=-1)
    return {"mean_speed": float(sp[touches].mean()) if touches.any() else float("nan"),
            "points": int(touches.sum())}


def reference_checks(meta: dict[str, Any], ny: int = 5) -> CheckReport:
    """The reference's own verification, from what the solver wrote: mesh, wall resolution, balance and convergence."""
    results: list[CheckResult] = []
    yp = meta.get("yplus") or {}
    if yp:
        results.append(CheckResult("reference/yplus_in_wall_function_range", "pass" if 0.0 < yp.get("p95", 0) < 300 else "warning",
                                   value=float(yp.get("mean", float("nan"))), threshold=300.0, unit="1",
                                   message=f"y+ mean {yp.get('mean', float('nan')):.1f}, p95 {yp.get('p95', float('nan')):.1f}, "
                                           f"{100 * yp.get('frac_30_300', 0):.0f} % inside 30-300"))
    mb = meta.get("mass_balance") or {}
    if mb:
        rel = abs(float(mb.get("net_m3_s", 0.0))) / max(float(mb.get("inflow_m3_s", 1.0)), 1e-30)
        results.append(CheckResult("reference/mass_balance", "pass" if rel <= 1e-2 else "fail", value=rel, threshold=1e-2,
                                   unit="1", message=f"net volume flux / inflow = {rel:.2e} over the boundary"))
    conv = meta.get("convergence") or {}
    if conv:
        cd = float(conv.get("CD_rel_change", conv.get("cd_rel_change", float("nan"))))
        ok = math.isfinite(cd) and abs(cd) <= 5e-2
        results.append(CheckResult("reference/force_convergence", "pass" if ok else "warning", value=abs(cd),
                                   threshold=5e-2, unit="1",
                                   message=f"relative change of CD over the last averaging window: {cd:.3%}"))
    cells = meta.get("cells")
    if cells:
        results.append(CheckResult("reference/cells", "pass", value=float(cells), threshold=None, unit="1",
                                   message=f"openfoam mesh: {int(cells)} cells"))
    return CheckReport.of("reference solver verification", results, subject=str(meta.get("case", "")))


def battery(pred: FieldCase, ref: FieldCase | None, *, tol: dict[str, float] | None = None,
            domain: dict[str, Any] | None = None, extra_missing: str = "") -> list[CheckResult]:
    """Every check on one prediction, against the reference run of the same design and the declared tolerances."""
    from pinneapple_autolab.domains.ahmed import pressure_drag_from_cp
    from pinneapple_veriphysics.surrogate_gates import relative_l2

    t = tol or tolerances()
    lat = volume.lattice()
    out: list[CheckResult] = []

    # ---- conservation
    mb = mass_balance(lat, pred.U)
    out.append(CheckResult("conservation/mass_balance", "pass" if mb["relative"] <= t["mass_conservation"] else "fail",
                           value=mb["relative"], threshold=t["mass_conservation"], unit="1",
                           message=f"net volume flux through the control box / total flux through it; "
                                   f"net {mb['net']:.3e} m3/s against {mb['total']:.3e} m3/s",
                           evidence=("pinneapple_check.balances.grid_mass",)))
    co = continuity_residual(lat, pred.U, pred.inside)
    out.append(CheckResult("conservation/continuity", "pass" if co["relative"] <= t["continuity_residual"] else "fail",
                           value=co["relative"], threshold=t["continuity_residual"], unit="1",
                           message=f"rms div(u) / rms of the gradients that form it, on {co['points']} resolved points",
                           evidence=("finite differences on the sampling lattice",)))
    mo = momentum_residual(lat, pred.U, pred.p, pred.inside)
    out.append(CheckResult("physics/momentum_balance",
                           "pass" if mo["relative"] <= t["momentum_residual"] else "fail",
                           value=mo["relative"], threshold=t["momentum_residual"], unit="1",
                           message="rms of u.grad(u) + grad(p) - nu lap(u) over the rms of its own terms, "
                                   f"on {mo['points']} resolved points"))

    # ---- physical consistency
    if pred.cp is not None:
        pb = pressure_bounds(pred.cp)
        out.append(CheckResult("physics/pressure_bounds", "pass" if pb["fraction"] <= t["pressure_bounds"] else "fail",
                               value=pb["fraction"], threshold=t["pressure_bounds"], unit="1",
                               message=f"share of the surface outside [{pb['low']}, {pb['high']}]; "
                                       f"Cp ranges {pb['min']:.3f} to {pb['max']:.3f}"))
        if pred.cd_pressure is not None and pred.cd is not None:
            self_gap = abs(float(pred.cd_pressure) - pressure_drag_from_cp(pred.params, pred.cp))
            ref_gap = (abs(float(ref.cd_pressure) - pressure_drag_from_cp(ref.params, ref.cp))
                       if ref is not None and ref.cp is not None else float("nan"))
            budget = max(abs(float(ref.cd)) if ref is not None and ref.cd is not None else abs(float(pred.cd)), 1e-9)
            ref_gap_text = ("—" if not np.isfinite(ref_gap) else f"{ref_gap / budget:.3f}")
            out.append(CheckResult("consistency/field_against_scalars",
                                   "pass" if self_gap / budget <= t["reference_agreement_cd"] else "fail",
                                   value=self_gap / budget, threshold=t["reference_agreement_cd"], unit="1",
                                   message=f"|CD_pressure stated - pressure drag integrated from the predicted Cp| / CD "
                                           f"= {self_gap / budget:.3f}; the reference field's own gap on the same "
                                           f"template is {ref_gap_text}"))
    wf = wall_flux(lat, pred.U, pred.inside)
    # A no-slip condition is a condition on the surface, and the lattice has no point on it: the first fluid cell is
    # centimetres away, outside the boundary layer, so a velocity of order U_inf there is correct and says nothing.
    # The wall condition is therefore not decided here -- it is imposed and checked on the solver's own mesh
    # (``pinneapple_check`` PC203 and the y+ record), and this row says so instead of inventing a verdict.
    out.append(CheckResult("physics/wall_velocity", "not run",
                           message=f"the sampling lattice resolves no boundary layer: the {wf['points']} cells that "
                                   f"touch the body carry |u|/U_inf = "
                                   f"{wf['mean_speed'] / max(pred.params.get('speed', 1.0), 1e-9):.2f}, which is the "
                                   f"first cell, not the wall; the no-slip condition is checked on the solver's mesh"))

    # ---- evidence
    if ref is None:
        why = "no independent reference run exists for this query: the design was never solved"
        out.append(CheckResult("validation/reference_field", "not run", message=why))
        out.append(CheckResult("validation/reference_drag", "not run", message=why))
    else:
        common = ~(pred.inside | ref.inside)
        if common.any():
            sp_p, sp_r = volume.speed(pred.U)[common], volume.speed(ref.U)[common]
            err = relative_l2(sp_p, sp_r)
            out.append(CheckResult("validation/reference_field",
                                   "pass" if err <= t["reference_agreement_field"] else "fail",
                                   value=err, threshold=t["reference_agreement_field"], unit="1",
                                   message=f"relative L2 of the speed against the independent reference run, on "
                                           f"{int(common.sum())} common lattice points"))
        else:
            out.append(CheckResult("validation/reference_field", "not run",
                                   message="the prediction and the reference share no fluid point"))
        if pred.cd is not None and ref.cd is not None:
            cd_err = abs(float(pred.cd) - float(ref.cd)) / max(abs(float(ref.cd)), 1e-9)
            out.append(CheckResult("validation/reference_drag", "pass" if cd_err <= t["reference_agreement_cd"] else "fail",
                                   value=cd_err, threshold=t["reference_agreement_cd"], unit="1",
                                   message=f"|CD - CD_ref| / CD_ref; CD {pred.cd:.4f} against {ref.cd:.4f}"))
    if domain is not None:
        supported = domain.get("status") == "EMPIRICALLY_SUPPORTED"
        # not supported is *missing evidence*, not a violated law: a query nobody measured is UNVERIFIED, and it only
        # becomes REJECTED when a physics or reference check actually fails on it
        out.append(CheckResult("applicability/validated_domain",
                               "pass" if supported else "not run",
                               value=float(domain.get("distance", float("nan"))) if supported else None,
                               threshold=t["validated_domain"], unit="1",
                               message=f"{domain.get('reason')}; nearest validated design at "
                                       f"{domain.get('distance', float('nan')):.3f} in the unit cube"
                                       + (f"; {extra_missing}" if extra_missing else "")))
    return out


def state_of(report: CheckReport, contract_status: str) -> tuple[str, str]:
    """The public state of a decision, from the contract's verdict.

    ``accepted`` -> APPROVED, ``rejected`` -> REJECTED, ``inconclusive`` -> UNVERIFIED, ``conditional`` ->
    APPROVED WITH CONDITIONS. The mapping is explicit and one-way: nothing here re-opens a verdict the contract made.
    """
    mapping = {"accepted": ("APPROVED", "every required check produced a verdict and none failed"),
               "conditional": ("APPROVED WITH CONDITIONS", "no check failed, but at least one raised a warning"),
               "rejected": ("REJECTED", "a required check failed"),
               "inconclusive": ("UNVERIFIED", "the evidence needed to decide is not there")}
    state, why = mapping.get(contract_status, ("UNKNOWN", f"contract status {contract_status!r}"))
    return state, why
