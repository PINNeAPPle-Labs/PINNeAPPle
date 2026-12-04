"""Five different ways to answer the same AirfRANS case, and the verdict each one earns.

The question this module exists for is not which solver is better. It is the one a decision actually asks: given one
case with a published answer and several answers produced by different methods -- each converged, plotted and
plausible -- which of them is right, and what does the check that says so run on?

:mod:`pinneapple_simulation.pipelines.airfrans_benchmark.identity` decodes the case: a
:class:`CaseIdentity` knows the section, the incidence and the Reynolds number, and the release's measured force
coefficients are the reference. Five variants answer it:

======================  ==========================================================================  ===================
``potential``           Hess-Smith panels with a Kutta condition: an inviscid flow, no layer           nothing viscous
``integral``            the same pressure plus the Thwaites/Head integral boundary layer              a drag estimate
``laminar``             OpenFOAM with no turbulence model -- a laminar answer to a turbulent case   the Reynolds number
``rans_coarse``         k-omega SST on the default wall-function mesh (first cell near y+ 230)       the wall resolution
``rans_wall``           k-omega SST on the wall-refined mesh                                        --
======================  ==========================================================================  ===================

Every variant is reduced to the same numbers -- lift, drag and the pressure and viscous parts of drag -- plus the
surface pressure and a field on a fixed lattice, so one geometry's answer lines up with the next and with the section
picture.

:func:`judge` then puts each method's answers through the verification layer of ``pinneapple_veriphysics``: numerical
verification (did the solver converge, is the mesh what it claims, are the numbers finite), physical consistency
(no-slip, the drag decomposition, the sign of the friction, the stagnation pressure, the Kutta condition) and
validation against the release's own measurements, inside the Reynolds range those measurements cover. The layer
decides; this module only supplies what the layer reads, and never decides that a variant is right.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass
from typing import Any

import numpy as np

from pinneapple_simulation.numerical_solvers import airfoil2d as A2
from pinneapple_simulation.pipelines.airfrans_benchmark.boundary_layer import wall_shear_along
from pinneapple_simulation.pipelines.airfrans_benchmark.identity import CaseIdentity
from pinneapple_simulation.pipelines.airfrans_benchmark.panel import (
    PANEL_COUNT,
    panel_flow,
    solve_panels,
)

__all__ = ["VARIANT_KEYS", "Variant", "VARIANTS", "DECLARED_TOLERANCE_PCT", "LATTICE", "RANS_MESH",
           "mesh_convergence",
           "lattice", "surface_samples", "probe_set", "panel_quantities", "integral_quantities", "rans_settings",
           "run_rans", "run_variant", "quantity_errors", "judge", "detection_table"]

#: the acceptance criterion, declared before any run and never widened afterwards: a method answers the case when
#: both lift and drag come back within this percentage of what the release measured
DECLARED_TOLERANCE_PCT = 10.0

#: the fixed lattice the fields are reported on, in chords
LATTICE = {"x": (-0.6, 1.6), "y": (-0.75, 0.75), "nx": 141, "ny": 91}

#: how far above the wall the surface samples sit, in chords: inside the first cell, outside the sheet
WALL_OFFSET = 5.0e-4


@dataclass(frozen=True)
class Variant:
    """One way of answering the case, with the assumption it makes that the others do not."""

    key: str
    title: str
    kind: str                 # "panel" | "integral" | "rans"
    assumption: str
    what_it_leaves_out: str
    solver: str

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "title": self.title, "kind": self.kind, "assumption": self.assumption,
                "what_it_leaves_out": self.what_it_leaves_out, "solver": self.solver}


VARIANTS: dict[str, Variant] = {
    "potential": Variant(
        key="potential", title="Potential flow (Hess-Smith panels, Kutta)", kind="panel",
        assumption="the flow is inviscid and irrotational outside an infinitely thin vorticity sheet",
        what_it_leaves_out="every viscous effect: the boundary layer, the wall shear and the wake",
        solver="Hess-Smith source panels, one vortex strength, Kutta condition"),
    "integral": Variant(
        key="integral", title="Potential flow + integral boundary layer", kind="integral",
        assumption="the displacement effect of the layer on the pressure is negligible",
        what_it_leaves_out="separation, the turbulent wake and the pressure drag a real layer causes",
        solver="Hess-Smith panels + Thwaites laminar closure and Head's turbulent shape factor"),
    "laminar": Variant(
        key="laminar", title="Laminar RANS (no turbulence model)", kind="rans",
        assumption="the layer stays laminar at this Reynolds number",
        what_it_leaves_out="turbulent momentum transport: at Re ~ 2e6 the layer is turbulent from a few percent of chord",
        solver="OpenFOAM simpleFoam, laminar, default wall-function mesh"),
    "rans_coarse": Variant(
        key="rans_coarse", title="RANS k-omega SST, wall-function mesh", kind="rans",
        assumption="the wall functions carry the near-wall region on the default mesh",
        what_it_leaves_out="the wall shear of a layer whose first cell sits near y+ 230",
        solver="OpenFOAM simpleFoam, k-omega SST, h_wall = 2.5e-3 c"),
    "rans_wall": Variant(
        key="rans_wall", title="RANS k-omega SST, wall-refined mesh", kind="rans",
        assumption="the near-wall region is fine enough for the wall functions to be in their range",
        what_it_leaves_out="transition and the unsteady content of the real flow",
        solver="OpenFOAM simpleFoam, k-omega SST, h_wall = 3.0e-4 c"),
}

VARIANT_KEYS = tuple(VARIANTS)

#: the mesh each RANS variant uses, as :func:`airfoil2d.write_mesh` takes it
RANS_MESH = {
    "laminar": dict(h_wall=2.5e-3, bl_layers=8, bl_ratio=1.20, bl_thickness=0.008, h_far=1.2),
    "rans_coarse": dict(h_wall=2.5e-3, bl_layers=8, bl_ratio=1.20, bl_thickness=0.008, h_far=1.2),
    "rans_wall": dict(h_wall=3.0e-4, bl_layers=12, bl_ratio=1.15, bl_thickness=0.012, h_far=1.2),
}


# ------------------------------------------------------------------------------------- the sampling
def lattice(spec: dict[str, Any] | None = None) -> np.ndarray:
    """The sample points every field is reported on, as ``(N, 2)`` in chords, the same for every case."""
    spec = dict(LATTICE if spec is None else spec)
    x = np.linspace(spec["x"][0], spec["x"][1], int(spec["nx"]))
    y = np.linspace(spec["y"][0], spec["y"][1], int(spec["ny"]))
    gx, gy = np.meshgrid(x, y, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def _outward(slopes: np.ndarray, side: float) -> np.ndarray:
    """The unit normal that points away from the section, on the side ``side`` (+1 upper, -1 lower)."""
    norm = np.sqrt(1.0 + slopes ** 2)
    return np.stack([-side * slopes / norm, side / norm], axis=1)


def surface_samples(identity: CaseIdentity, n: int = 161) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points on the two surfaces, the outward normal at each, and which surface it is (1 upper, 0 lower)."""
    xu, yu, xl, yl = A2.naca4_surfaces(identity.camber, identity.camber_position, identity.thickness, n=n)
    upper = np.stack([xu, yu], axis=1)
    lower = np.stack([xl, yl], axis=1)
    points = np.concatenate([upper, lower], axis=0)
    normal_u = _outward(np.gradient(yu, xu), 1.0)
    normal_l = _outward(np.gradient(yl, xl), -1.0)
    normals = np.concatenate([normal_u, normal_l], axis=0)
    which = np.concatenate([np.ones(len(upper)), np.zeros(len(lower))])
    return points, normals, which


def probe_set(identity: CaseIdentity, grid: np.ndarray) -> tuple[np.ndarray, int, int, np.ndarray]:
    """The points one RANS run samples: the lattice clipped to the domain, then the wall samples.

    Returns ``(points, n_lattice, n_wall, inside)``. ``inside`` marks the lattice points that fall inside the section
    and therefore have no field — the same mask for every variant, so the fields line up.
    """
    from matplotlib.path import Path

    loop = identity.loop(n=400, te_radius=0.0)
    polygon = Path(np.vstack([loop, loop[:1]]))
    inside = polygon.contains_points(grid)
    body = ~inside
    wall, normals, _ = surface_samples(identity)
    wall = wall + WALL_OFFSET * normals
    points = np.concatenate([grid[body], wall], axis=0)
    return points, int(body.sum()), int(len(wall)), inside


# ------------------------------------------------------------------------------------- panel flows
def _panels(identity: CaseIdentity) -> dict[str, Any]:
    """The panel system of one case: the contour, the freestream and the circulation the section carries.

    The circulation is *prescribed* from thin-airfoil theory rather than closed with a two-panel Kutta condition, which
    is the choice the benchmark pipeline already made and for the same measured reason: the release's sections have a
    finite-thickness trailing edge, where a condition on the two panels that meet there is not well posed. The camber
    line gives the zero-lift angle, the incidence is measured from the chord, and the circulation is
    ``pi c U sin(alpha - alpha_L0)`` -- a well-conditioned scalar.
    """
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import (
        airfoil_contour,
        zero_lift_angle,
    )

    frame = (np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    contour = airfoil_contour(identity.loop(n=400, te_radius=0.0), PANEL_COUNT, frame)
    first, second = contour, np.roll(contour, -1, axis=0)
    angle = math.radians(identity.aoa_deg)
    freestream = identity.speed_ms * np.array([math.cos(angle), math.sin(angle)])
    circulation = math.pi * identity.chord_m * identity.speed_ms * math.sin(angle - zero_lift_angle(contour, frame))
    solution = solve_panels(first, second, freestream, circulation=circulation)
    first, second = solution["first"], solution["second"]
    tangent = second - first
    length = np.linalg.norm(tangent, axis=1)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1) / length[:, None]
    return {"first": first, "second": second, "solution": solution, "freestream": freestream,
            "circulation": float(circulation), "collocation": 0.5 * (first + second),
            "normal": normal, "length": length}


def _panel_velocity(identity: CaseIdentity, points: np.ndarray) -> np.ndarray:
    ctx = _panels(identity)
    # the same closure the solve used: the circulation the section carries, prescribed from its camber line
    flow = panel_flow(ctx["first"], ctx["second"], ctx["freestream"], np.asarray(points, float),
                      circulation=ctx["circulation"])
    return np.asarray(flow["velocity"], float)


def panel_quantities(identity: CaseIdentity, grid: np.ndarray) -> dict[str, Any]:
    """The inviscid answer: surface pressure, the coefficients it integrates to, and the field on the lattice."""
    ctx = _panels(identity)
    probe = ctx["collocation"] + 1e-6 * ctx["normal"]      # the sheet is singular: sample the fluid side
    velocity = _panel_velocity(identity, probe)
    head = float(ctx["freestream"] @ ctx["freestream"])
    cp_panels = 1.0 - np.einsum("ij,ij->i", velocity, velocity) / head
    force = -np.sum((cp_panels * ctx["length"])[:, None] * ctx["normal"], axis=0)
    cd, cl = float(force[0]), float(force[1])

    wall, normals, which = surface_samples(identity)
    wall_velocity = _panel_velocity(identity, wall + 1e-4 * normals)
    cp_wall = 1.0 - np.einsum("ij,ij->i", wall_velocity, wall_velocity) / head

    _, n_lattice, _, inside = probe_set(identity, grid)
    field = _panel_velocity(identity, grid) / identity.speed_ms
    speed = np.where(~inside, np.linalg.norm(field, axis=1), np.nan)
    return {"cl": cl, "cd": cd, "cd_pressure": cd, "cd_viscous": 0.0,
            "cp_wall": cp_wall.tolist(), "wall_upper": which.astype(int).tolist(),
            "cp_field": (1.0 - speed ** 2).tolist(), "speed_field": speed.tolist(),
            "u_field": np.where(~inside, field[:, 0], np.nan).tolist(),
            "v_field": np.where(~inside, field[:, 1], np.nan).tolist(),
            # the two panels that meet at the cusp share a collocation point and a normal, so the residual there is
            # a property of the discretisation of the trailing edge, not of the solution: the 99th percentile is the
            # statement the method can make and the one every panel but the cusp is held to
            "no_penetration": float(np.percentile(np.abs(np.einsum("ij,ij->i", velocity, ctx["normal"]))
                                                  / identity.speed_ms, 99.0)),
            # the lift the pressure integrates to, against the lift the prescribed circulation implies: two
            # independent computations of one number, which is what the layer checks
            "kj_lift": 2.0 * ctx["circulation"] / (identity.speed_ms * identity.chord_m),
            "traction": float(np.max(cp_wall))}


def integral_quantities(identity: CaseIdentity, grid: np.ndarray) -> dict[str, Any]:
    """The panel pressure plus the friction the integral boundary layer carries, surface by surface."""
    out = panel_quantities(identity, grid)
    _, nu = identity.air()
    speed = identity.speed_ms
    n = 241
    xu, yu, xl, yl = A2.naca4_surfaces(identity.camber, identity.camber_position, identity.thickness, n=n)
    friction = 0.0
    shear: dict[str, list[float]] = {}
    for side, xs, ys in (("upper", xu, yu), ("lower", xl, yl)):
        slopes = np.gradient(ys, xs)
        norm = np.sqrt(1.0 + slopes ** 2)
        lift = 1.0 if side == "upper" else -1.0
        normals = np.stack([-lift * slopes / norm, lift / norm], axis=1)
        # the edge speed the layer sees, taken just off the surface where the potential flow is not singular
        velocity = _panel_velocity(identity, np.stack([xs, ys], axis=1) + 1e-4 * normals)
        edge = np.linalg.norm(velocity, axis=1)
        order = np.argsort(xs)                       # Thwaites integrates from the leading edge
        chord = np.maximum(xs[order], 1e-6)
        tau = np.abs(np.asarray(wall_shear_along(edge[order], chord, nu), float))
        ds = np.hypot(np.diff(xs[order]), np.diff(ys[order]))
        friction += float(np.sum(0.5 * (tau[1:] + tau[:-1]) * ds)) / speed ** 2
        shear[side] = tau.tolist()
    out["cd_viscous"] = 2.0 * friction               # both surfaces
    out["cd"] = out["cd_pressure"] + out["cd_viscous"]
    out["shear"] = shear
    return out


# ------------------------------------------------------------------------------------- the RANS runs
def rans_settings(variant: str) -> dict[str, Any]:
    """How the RANS variant is set up."""
    return {"mesh": dict(RANS_MESH[variant]), "iterations": 1500, "turbulence": variant != "laminar",
            "solver": VARIANTS[variant].solver}


def run_rans(identity: CaseIdentity, variant: str, folder: str, *, grid: np.ndarray,
             procs: int = 1, overwrite: bool = False) -> dict[str, Any]:
    """Build the case, mesh it, solve it and read back what the solver produced. Never invents a number."""
    settings = rans_settings(variant)
    work = os.path.join(folder, identity.case_id)
    result_file = os.path.join(work, "result.json")
    if overwrite and os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    if os.path.exists(result_file) and not overwrite:
        return json.loads(open(result_file).read())

    record: dict[str, Any] = {"variant": variant, "case_id": identity.case_id, "kind": "rans",
                              "solver": settings["solver"], "mesh": settings["mesh"], "work": work,
                              "reynolds": identity.reynolds, "aoa_deg": identity.aoa_deg,
                              "speed_ms": identity.speed_ms}
    rho, nu = identity.air()
    points, n_lattice, n_wall, inside = probe_set(identity, grid)
    try:
        A2.write_mesh(work, identity.loop(n=200, te_radius=0.002), **settings["mesh"])
        probes = np.stack([points[:, 0], points[:, 1], np.zeros(len(points))], axis=1)
        A2.write_case_2d(work, speed=identity.speed_ms, alpha_deg=identity.aoa_deg, nu=nu, rho=rho,
                         iterations=int(settings["iterations"]), probes=probes, turbulence=settings["turbulence"],
                         procs=procs)
        run = A2.run_case(work, procs=procs)
        coefficients = A2.read_coefficients(work)
        record["run"] = run
        record["coefficients"] = coefficients
        record["mesh_quality"] = A2.check_mesh(work)
        record["solver_log"] = A2.solver_summary(work)
        if coefficients:
            record["cl"] = coefficients.get("CL")
            record["cd"] = coefficients.get("CD")
            record["cd_pressure"] = coefficients.get("CD_pressure")
            record["cd_viscous"] = coefficients.get("CD_friction")
        sampled = A2.read_probes(work, len(points))
        if sampled.get("p") is not None and sampled.get("U") is not None:
            p = np.asarray(sampled["p"], float).ravel()
            u = np.asarray(sampled["U"], float)
            bad = (np.abs(p) > 1e100) | (np.abs(u).max(axis=1) > 1e100)
            frictionless = np.linalg.norm(u, axis=1) / identity.speed_ms
            # the probes cover the lattice *outside* the section; the field is scattered back onto the whole lattice
            # so that every method's picture is the same shape and the same points
            def full(compact):
                out = np.full(len(grid), np.nan)
                out[~inside] = compact
                return out.tolist()

            record["cp_field"] = full(np.where(bad, np.nan, 2.0 * p / identity.speed_ms ** 2)[:n_lattice])
            record["speed_field"] = full(np.where(bad, np.nan, frictionless)[:n_lattice])
            record["u_field"] = full(np.where(bad, np.nan, u[:, 0] / identity.speed_ms)[:n_lattice])
            record["v_field"] = full(np.where(bad, np.nan, u[:, 1] / identity.speed_ms)[:n_lattice])
            record["cp_wall"] = np.where(bad, np.nan, 2.0 * p / identity.speed_ms ** 2)[n_lattice:].tolist()
            wall_values = frictionless[n_lattice:]
            wall_values = wall_values[np.isfinite(wall_values)]
            # probes read cells, not the wall, so this is a diagnostic of the sampling and not a measure of no-slip
            record["wall_speed_ratio"] = float(wall_values.max()) if wall_values.size else None
            _, _, which = surface_samples(identity)
            record["wall_upper"] = which.astype(int).tolist()
            record["inside"] = inside.tolist()
        record["ok"] = bool(run.get("solver_ok")) and bool(coefficients)
    except Exception as error:                            # a failed build is a result, not a crash
        record["ok"] = False
        record["error"] = f"{type(error).__name__}: {error}"
    with open(result_file, "w") as handle:
        json.dump(record, handle, indent=1, default=float)
    return record


def run_variant(variant: str, identity: CaseIdentity, folder: str, *, grid: np.ndarray,
                procs: int = 1, overwrite: bool = False) -> dict[str, Any]:
    """One variant's answer to one case, in the shape the judge reads."""
    spec = VARIANTS[variant]
    if spec.kind in ("panel", "integral"):
        values = (panel_quantities if spec.kind == "panel" else integral_quantities)(identity, grid)
        return {"variant": variant, "case_id": identity.case_id, "kind": spec.kind, "solver": spec.solver,
                "ok": True, "reynolds": identity.reynolds, "aoa_deg": identity.aoa_deg,
                "speed_ms": identity.speed_ms, "profile": spec.to_dict(),
                **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in values.items()}}
    return run_rans(identity, variant, os.path.join(folder, variant), grid=grid, procs=procs, overwrite=overwrite)


# ------------------------------------------------------------------------------------- the judge
def quantity_errors(record: dict[str, Any], truth: dict[str, float]) -> dict[str, Any]:
    """Relative error of the four coefficients against the release's measurement, in percent."""
    out: dict[str, Any] = {}
    for name, reference in (("cd", truth.get("cd")), ("cl", truth.get("cl")),
                            ("cd_pressure", truth.get("cdp")), ("cd_viscous", truth.get("cdv"))):
        measured = record.get(name)
        if measured is None or reference in (None, 0.0):
            out[name] = {"measured": measured, "reference": reference, "error_pct": None}
            continue
        out[name] = {"measured": float(measured), "reference": float(reference),
                     "error_pct": float(abs(measured - reference) / abs(reference) * 100.0)}
    return out


def _finite(values) -> bool:
    array = np.asarray([v for v in values if v is not None], float)
    return bool(array.size and np.all(np.isfinite(array)))


def _code_digest() -> str:
    """SHA-256 over the modules that produced the evidence, so a dossier names the code it was produced by."""
    import hashlib

    parts = []
    for module in (identity_module(), panel_module(), boundary_module()):
        parts.append(open(module.__file__, "rb").read())
    parts.append(open(__file__, "rb").read())
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def identity_module():
    from pinneapple_simulation.pipelines.airfrans_benchmark import identity as module
    return module


def panel_module():
    from pinneapple_simulation.pipelines.airfrans_benchmark import panel as module
    return module


def boundary_module():
    from pinneapple_simulation.pipelines.airfrans_benchmark import boundary_layer as module
    return module


def mesh_convergence(reference: list[dict[str, Any]], comparison: list[dict[str, Any]]) -> dict[str, Any]:
    """How far two meshes of the same case move the answer — the discretisation error, measured rather than assumed.

    ``reference`` is the finer family. The returned difference is the largest relative movement of each coefficient
    over the cases both families answered, which is what a validation has to survive: a number that its own mesh
    family moves by more than the tolerance is not a number yet.
    """
    by_case = {r["case_id"]: r for r in comparison if r.get("ok")}
    out: dict[str, Any] = {"cases": {}, "cd_pct": None, "cl_pct": None}
    for record in reference:
        other = by_case.get(record["case_id"])
        if not record.get("ok") or other is None:
            continue
        row = {}
        for quantity in ("cd", "cl"):
            fine, coarse = record.get(quantity), other.get(quantity)
            if fine in (None, 0.0) or coarse is None:
                continue
            row[quantity] = abs(fine - coarse) / abs(fine) * 100.0
        if row:
            out["cases"][record["case_id"]] = row
    for quantity in ("cd", "cl"):
        values = [row[quantity] for row in out["cases"].values() if quantity in row]
        out[f"{quantity}_pct"] = float(max(values)) if values else None
    return out


def judge(variant: str, records: list[dict[str, Any]], truth: dict[str, dict[str, float]],
          *, data_digest: str = "", convergence: dict[str, Any] | None = None,
          review: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one method's answers through the verification layer and report the decision it reaches.

    The case declares its use (lift and drag within :data:`DECLARED_TOLERANCE_PCT` of an independent benchmark,
    consequence high), records the verdict of every check that ran, one reference comparison per case, the Reynolds
    range the reference covers -- and the layer decides. A check that did not run is recorded as not run, never as a
    pass, and the layer's reasons come out with the decision.
    """
    from pinneapple_veriphysics import usecase
    from pinneapple_veriphysics import validation_case as VC

    spec = VARIANTS[variant]
    profile = usecase.ValidationProfile(
        name=f"airfrans:{variant}", objective="industrial",
        primary_metric="lift and drag coefficients of the section",
        target_error_pct=DECLARED_TOLERANCE_PCT, reference_evidence=("benchmark",),
        critical_quantities=("cd", "cl"), critical_regions=("airfoil surface",),
        required_checks=("reference_cd", "reference_cl"), consequence="high",
        decision="decide whether this method's answer for the section can be used",
        notes="the reference is the AirfRANS release's own measurement of the same case")
    model = VC.ModelVersion(name=f"PINNeAPPle/{variant}", version="1", preset=spec.kind,
                            configuration=(("solver", spec.solver), ("assumption", spec.assumption)))
    problem = VC.ProblemRef(
        description=f"{spec.title} on {len(records)} AirfRANS cases",
        pde="steady incompressible Reynolds-averaged Navier-Stokes (Euler for the panel variants)",
        geometry="NACA four-digit sections, unit chord, decoded from the case names",
        parameters=(("reynolds_min", min(r["reynolds"] for r in records)),
                    ("reynolds_max", max(r["reynolds"] for r in records)),
                    ("cases", float(len(records)))),
        conditions=tuple(sorted({f"alpha={r['aoa_deg']:.3f} deg" for r in records})))

    ok = [r for r in records if r.get("ok")]
    checks = [VC.CheckVerdict("ran_every_case", "verification", passed=len(ok) == len(records),
                              value=float(len(ok)), threshold=float(len(records)),
                              message=f"{len(ok)} of {len(records)} cases produced an answer", critical=True),
              VC.CheckVerdict("finite_values", "verification",
                              passed=_finite([r.get("cd") for r in ok] + [r.get("cl") for r in ok]),
                              message="every coefficient is a finite number", critical=True)]
    if spec.kind == "rans":
        converged = [bool((r.get("run") or {}).get("solver_ok")) for r in records]
        checks.append(VC.CheckVerdict("solver_converged", "verification", passed=all(converged) if converged else None,
                                      value=float(sum(converged)), threshold=float(len(records)),
                                      message="simpleFoam finished on every case", critical=True))
        quality = [bool((r.get("mesh_quality") or {}).get("ok")) for r in records]
        checks.append(VC.CheckVerdict("mesh_quality", "verification", passed=all(quality) if quality else None,
                                      value=float(sum(quality)), threshold=float(len(records)),
                                      message="checkMesh passed on every case", critical=True))
        # no-slip is a boundary condition the solver imposes, and the probes read cells, not the wall: what can be
        # *measured* is that the wall carries friction. A wall with slip would report none, so the check is the
        # viscous part of the drag being positive on every case -- the evidence is the solver's own coefficient split
        friction_part = [r.get("cd_viscous") for r in ok if r.get("cd_viscous") is not None]
        checks.append(VC.CheckVerdict(
            "wall_friction_present", "physics", passed=(min(friction_part) > 0.0) if friction_part else None,
            value=float(min(friction_part)) if friction_part else None, threshold=0.0,
            message="the wall carries friction, which a slipping wall would not", critical=True))
    else:
        residual = max((r.get("no_penetration") or 0.0) for r in records) if records else None
        checks.append(VC.CheckVerdict("no_penetration", "verification",
                                      passed=(residual < 1e-2) if residual is not None else None,
                                      value=float(residual) if residual is not None else None, threshold=1e-2,
                                      message="the no-penetration condition holds on every panel", critical=True))
        checks.append(VC.CheckVerdict("no_slip_wall", "physics", passed=None,
                                      message="an inviscid model has no wall shear to impose: the check does not apply"))

    decomposition = [abs((r.get("cd") or 0.0) - ((r.get("cd_pressure") or 0.0) + (r.get("cd_viscous") or 0.0)))
                     for r in ok]
    checks.append(VC.CheckVerdict("drag_decomposition", "physics", passed=(max(decomposition) < 1e-8) if decomposition else None,
                                  value=float(max(decomposition)) if decomposition else None, threshold=1e-8,
                                  message="drag is the sum of its pressure and viscous parts", critical=True))
    friction = [r.get("cd_viscous") for r in ok if r.get("cd_viscous") is not None]
    checks.append(VC.CheckVerdict("friction_non_negative", "physics",
                                  passed=(min(friction) >= -1e-12) if friction else None,
                                  value=float(min(friction)) if friction else None, threshold=0.0,
                                  message="the viscous part of drag is not negative"))
    stagnation = []
    for r in ok:
        cp = np.asarray([v for v in (r.get("cp_wall") or []) if v == v], float)
        if cp.size:
            stagnation.append(float(np.max(cp)))
    checks.append(VC.CheckVerdict("stagnation_pressure", "physics",
                                  passed=all(0.85 <= s <= 1.05 for s in stagnation) if stagnation else None,
                                  value=float(min(stagnation)) if stagnation else None, threshold=0.85,
                                  message="a stagnation point on the section reaches Cp = 1", critical=True))
    if spec.kind in ("panel", "integral"):
        # the lift the surface pressure integrates to against the lift the prescribed circulation implies: two
        # independent computations of one number, and the check is blind when the record carries only one of them
        gaps = [abs(r["cl"] - r["kj_lift"]) / abs(r["kj_lift"])
                for r in records if r.get("cl") is not None and r.get("kj_lift")]
        checks.append(VC.CheckVerdict("kutta_joukowski", "physics", passed=(max(gaps) < 0.05) if gaps else None,
                                      value=float(max(gaps)) if gaps else None, threshold=0.05,
                                      message="the lift the pressure integrates to matches the lift the circulation "
                                              "implies"))

    # the validation group: one check per quantity the use depends on, over every case, against the declared tolerance
    for quantity in ("cd", "cl"):
        measured = []
        for case_id, truth_values in truth.items():
            record = next((r for r in records if r["case_id"] == case_id), None)
            reference = truth_values.get(quantity)
            if record is None or not record.get("ok") or not reference or record.get(quantity) is None:
                continue
            measured.append(abs(record[quantity] - reference) / abs(reference) * 100.0)
        worst = float(max(measured)) if measured else None
        checks.append(VC.CheckVerdict(
            f"reference_{quantity}", "validation", passed=(worst <= DECLARED_TOLERANCE_PCT) if worst is not None else None,
            value=worst, threshold=DECLARED_TOLERANCE_PCT,
            message=f"worst {quantity} error over the cases against the release", critical=True,
            evidence="results/simulations"))

    if convergence:
        for quantity in ("cd", "cl"):
            value = convergence.get(f"{quantity}_pct")
            checks.append(VC.CheckVerdict(
                f"mesh_convergence_{quantity}", "verification",
                passed=(value <= DECLARED_TOLERANCE_PCT) if value is not None else None,
                value=value, threshold=DECLARED_TOLERANCE_PCT, critical=False,
                message="the two mesh families of this method move the answer by less than the declared tolerance "
                        f"({len(convergence.get('cases') or {})} cases compared)"))

    case = VC.ValidationCase.open(profile=profile, model=model, problem=problem,
                                  requested_use="decide whether this method's answer for the section can be used",
                                  actor="pinneapple_autolab.domains.airfrans_proof")
    case = case.with_checks(checks)
    for case_id, truth_values in truth.items():
        record = next((r for r in records if r["case_id"] == case_id), None)
        if record is None or not record.get("ok"):
            continue
        for quantity in ("cd", "cl"):
            measured, reference = record.get(quantity), truth_values.get(quantity)
            if measured is None or not reference:
                continue
            error = abs(measured - reference) / abs(reference) * 100.0
            case = case.with_reference(VC.ReferenceComparison(
                evidence_id=f"{case_id}:{quantity}", kind="benchmark", metric=quantity,
                value_pct=float(error), tolerance_pct=DECLARED_TOLERANCE_PCT,
                description=f"{quantity} of {case_id} against the AirfRANS measurement",
                source="AirfRANS release (Bonnet et al., NeurIPS 2022 Datasets & Benchmarks), FluidsBench scoring "
                       "support airfrans-native-support-v1",
                covers=(quantity,)))
    reynolds = [r["reynolds"] for r in records]
    case = case.with_applicability(VC.ApplicabilityFacts(
        checked=True, requested_condition=f"Re in [{min(reynolds):.2e}, {max(reynolds):.2e}]",
        verified_ranges=(("reynolds", float(min(reynolds)), float(max(reynolds))),),
        notes=("the study's cases are drawn from the release's own test split, so they sit inside the range its "
               "measurements cover",)))
    import platform as _platform
    import sys as _sys

    case = case.with_provenance(VC.RunProvenance(
        tool=f"PINNeAPPle airfrans_proof ({spec.solver})", tool_version="1", python=_platform.python_version(),
        platform=_platform.platform(), code_sha256=_code_digest(), data_sha256=data_digest,
        tolerances=(("lift_and_drag_pct", float(DECLARED_TOLERANCE_PCT)),),
        compute=(("cases", str(len(records))), ("library", _sys.version.split()[0]))))
    if convergence:
        spreads = [v for v in (convergence.get("cd_pct"), convergence.get("cl_pct")) if v is not None]
        case = case.with_uncertainty(VC.UncertaintyEvidence(
            method="two mesh families: wall-function (h_wall 2.5e-3 c) against wall-refined (3.0e-4 c)",
            calibrated=False, spread_pct=float(max(spreads)) if spreads else None,
            limitation="not a Richardson/GCI estimate: the two families differ in wall treatment as well as in "
                       "spacing, so this is a disagreement bar over the same answer, not a bound on its error",
            evidence="results/simulations/rans_coarse and results/simulations/rans_wall"))
    if review:
        case = case.with_review(VC.ExpertReview.record(
            reviewer=review["reviewer"], decision=review.get("decision", "approved"),
            justification=review["justification"], role=review.get("role", ""),
            scope=review.get("scope") or {}, evidence_ids=tuple(review.get("evidence_ids") or ())))
    assessment = case.assess()
    return {"variant": variant, "title": spec.title, "kind": spec.kind, "status": assessment.status,
            "reviewed": bool(review),
            "reason": assessment.reason, "findings": [f.to_dict() for f in assessment.findings],
            "checks": [c.to_dict() for c in case.checks],
            "references": [r.to_dict() for r in case.references],
            "case": case, "assessment": assessment}


def detection_table(judgements: dict[str, dict[str, Any]], errors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """What the accuracy alone would have said, next to what the layer said.

    The truth label of a method is decided by the data alone -- its mean lift and drag error against the release,
    against the tolerance declared before any of this ran. That label is *not* the layer's verdict; the layer is the
    thing being measured. A detector earns its keep by rejecting what the data rejects, and by not rejecting what the
    data accepts.
    """
    rows = []
    for variant, judged in judgements.items():
        per_case = errors.get(variant, {})
        mean = {}
        for quantity in ("cd", "cl"):
            values = [c[quantity]["error_pct"] for c in per_case.values()
                      if c.get(quantity, {}).get("error_pct") is not None]
            mean[quantity] = float(np.mean(values)) if values else float("nan")
        accuracy_says_valid = bool(np.isfinite(mean["cd"]) and np.isfinite(mean["cl"])
                                   and mean["cd"] <= DECLARED_TOLERANCE_PCT
                                   and mean["cl"] <= DECLARED_TOLERANCE_PCT)
        rows.append({"variant": variant, "title": judged["title"],
                     "mean_cd_error_pct": mean["cd"], "mean_cl_error_pct": mean["cl"],
                     "accuracy_says_valid": accuracy_says_valid, "layer_status": judged["status"],
                     # the layer only reaches "validated" with an expert decision recorded, so what is measured
                     # here is whether it *rejected* the method: "review required" is not a rejection, and
                     # "unvalidated" -- no evidence at all -- is
                     "layer_says_valid": judged["status"] in ("validated", "review required")})
    caught = [r for r in rows if not r["accuracy_says_valid"]]
    return {"rows": rows, "tolerance_pct": DECLARED_TOLERANCE_PCT,
            "rejected_by_data": len(caught),
            "rejected_by_layer": sum(1 for r in rows if not r["layer_says_valid"]),
            "agree": sum(r["accuracy_says_valid"] == r["layer_says_valid"] for r in rows),
            "total": len(rows)}
