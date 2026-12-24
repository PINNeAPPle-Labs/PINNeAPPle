"""Native structural field cases for the design-space LPM training workflow.

Both generate a fresh physical geometry, execute genuine native CalculiX,
retain solver inputs/outputs, and return fields on independent native volume
nodes, not surface points fitted to themselves. All dimensions and fields are SI.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pinneapple as pp
from pinneapple_neural.lpm_pipeline import CustomProblem, DesignSpec
from pinneapple_simulation.external_solvers.calculix.contact.mesh import FACES
from pinneapple_simulation.external_solvers.calculix.native import (
    NativeCase,
    NativeResult,
    run_native_case,
)

CASE_NAMES = ("drill_pipe", "automotive_impact")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _new_run(native_dir: Path, spec: DesignSpec) -> Path:
    if not re.fullmatch(r"custom-\d{7}", spec.label):
        raise ValueError("native run requires safe custom dataset label")
    out = native_dir / spec.label
    out.mkdir(parents=True, exist_ok=False)
    return out


def _surface_cloud(native: NativeResult) -> tuple[np.ndarray, np.ndarray]:
    """Extract exterior quad centroids and outward normals from real brick topology.

    Shared faces are removed by native point ID. Outward direction is derived
    from each face-to-owner centroid; inner bore face normals correctly point
    into the bore and separate bodies retain their own exterior surfaces.
    """
    frd = native.frd
    if not frd.elements:
        raise ValueError("native geometry has no element topology")
    coords = {int(i): x for i, x in zip(frd.node_ids, frd.coordinates, strict=True)}
    faces: dict[tuple[int, ...], list[tuple[np.ndarray, np.ndarray]]] = {}
    for elem in frd.elements:
        if elem.type_code != 1 or len(elem.node_ids) != 8:
            raise ValueError("this extraction supports native linear eight-node bricks only")
        owner = np.array([coords[n] for n in elem.node_ids]).mean(axis=0)
        for local in FACES.values():
            ids = tuple(elem.node_ids[k] for k in local)
            q = np.array([coords[n] for n in ids])
            faces.setdefault(tuple(sorted(ids)), []).append((q, owner))
    points, normals = [], []
    for uses in faces.values():
        if len(uses) > 2:
            raise ValueError("nonmanifold volume mesh face")
        if len(uses) == 2:
            continue
        quad, owner = uses[0]
        midpoint = quad.mean(axis=0)
        normal = np.cross(quad[1] - quad[0], quad[2] - quad[0]) + np.cross(quad[2] - quad[0], quad[3] - quad[0])
        norm = np.linalg.norm(normal)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("degenerate native mesh face")
        normal /= norm
        orientation = float(normal @ (midpoint - owner))
        if orientation == 0:
            raise ValueError("ambiguous native outward orientation")
        points.append(midpoint)
        normals.append(normal if orientation > 0 else -normal)
    return np.asarray(points), np.asarray(normals)


def _store(out: Path, spec: DesignSpec, native: NativeResult, points: np.ndarray,
           normals: np.ndarray, query: np.ndarray, node_ids: np.ndarray, target: np.ndarray,
           field_names: tuple[str, ...], scope: str, evidence: dict, **provenance) -> None:
    """Store exact physical-unit arrays and reference provenance for the callback."""
    np.savez_compressed(out / "lpm_fields.npz", points_m=points, normals=normals, query_m=query,
                        query_node_ids=node_ids, target=target, field_names=np.asarray(field_names))
    manifest = native.manifest
    run_prefix = native.workdir.relative_to(out)
    info = {"solver": "CalculiX", "version": manifest["solver_version"],
            "solver_version": manifest["solver_version"], "backend": manifest["backend"],
            "scope": scope, "design": spec.as_dict(), "units": "SI", "status": manifest["status"],
            "native_input_sha256": {str(run_prefix / k): v for k, v in manifest["input_sha256"].items()},
            "native_output_sha256": {str(run_prefix / k): v for k, v in manifest["artifact_sha256"].items()},
            "native_manifest": str(run_prefix / "run.json"),
            "native_manifest_sha256": _digest(native.workdir / "run.json"),
            "lpm_fields": "lpm_fields.npz", "lpm_fields_sha256": _digest(out / "lpm_fields.npz"),
            "physical_evidence": evidence, **provenance}
    # Include every retained file (including the derived field archive) to enable
    # the campaign runner to verify identity without reading large numeric arrays.
    info["file_sha256"] = {str(p.relative_to(out)): _digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "provenance.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")


def _drill_problem() -> CustomProblem:
    return pp.lpm.problem(
        "drill_pipe", dim=3, title="Axially loaded hollow drill-pipe segment",
        domain="civil drilling tubular structural mechanics",
        geometry_params={"inner_radius_m": (0.035, 0.045), "outer_radius_m": (0.052, 0.065),
                         "length_m": (0.30, 0.55)},
        operating_params={"young_modulus_pa": (195e9, 215e9), "poisson_ratio": (0.25, 0.32),
                          "axial_force_n": (50e3, 100e3)},
        fields={"ux": "m", "uy": "m", "uz": "m", "sigma_zz": "Pa"},
        field_scale=(5e-6, 5e-6, 5e-5, 3e7), characteristic_length_m=.4, tolerance=.15,
        tolerance_note="Exploratory field-relative-L2 target, not an agreed industrial tolerance.",
        reference={"name": "CalculiX native polygonal annulus linear elasticity", "implements": "solver",
                   "provenance": "Fresh PINNeAPPle industrial_solver_cases.pipe_deck C3D8 native runs; case-level input and output hashes. CalculiX GPL solver, no external datasets.",
                   "licence": "Apache-2.0", "citation": "https://www.dhondt.de/ccx_2.20.pdf",
                   "assumptions": ("Isotropic small-strain elasticity of an unthreaded pipe segment",
                                   "Axial tension with radial contraction free and rigid modes removed",
                                   "No rotating drillstring, joints, torsion, external pressure, contact or formation")},
        equations=("div(sigma)=0; sigma=lambda tr(epsilon) I+2 mu epsilon",),
    )


def _drill_callback(problem: CustomProblem, native_dir: Path, spec: DesignSpec):
    from examples.industrial_solver_cases.run import DrillPipe, pipe_deck
    problem.validate_parameters(spec)
    out = _new_run(native_dir, spec)
    cfg = DrillPipe(**spec.geometry, **spec.operating, sectors=24, radial_cells=2, axial_cells=4)
    deck, area = pipe_deck(cfg)
    native = run_native_case(NativeCase(deck, "SI", required_fields=("DISP", "STRESS")), out / "ccx")
    if native.field("DISP").components != ("D1", "D2", "D3"):
        raise ValueError("unexpected native displacement component ordering")
    c = native.field("STRESS").components
    if "SZZ" not in c:
        raise ValueError("missing native axial stress")
    xyz, disp, stress = native.frd.coordinates, native.array("DISP"), native.array("STRESS")
    axial = stress[:, c.index("SZZ")]
    expected = cfg.axial_force_n * cfg.length_m / (cfg.young_modulus_pa * area)
    tip = np.isclose(xyz[:, 2], cfg.length_m, atol=1e-7, rtol=6e-6)
    if not tip.any():
        raise ValueError("native pipe mesh did not retain tip nodes")
    measured = float(disp[tip, 2].mean())
    tip_error = abs(measured - expected) / abs(expected)
    stress_error = abs(float(axial.mean()) - cfg.axial_force_n / area) / abs(cfg.axial_force_n / area)
    if tip_error > .01 or stress_error > .01:
        raise ValueError("native pipe reference failed independent axial displacement or stress check")
    points, normals = _surface_cloud(native)
    target = np.column_stack((disp, axial))
    _store(out, spec, native, points, normals, xyz, native.frd.node_ids, target,
           problem.field_names, "unthreaded annular pipe linear elastic axial tension",
           {"area_polygon_m2": area, "mean_tip_displacement_m": measured,
            "analytical_tip_displacement_m": expected, "relative_tip_error": tip_error,
            "relative_mean_sigma_zz_error": stress_error},
           query_source="native undeformed mesh nodes; no interpolated or manufactured labels",
           mesh={"sectors": cfg.sectors, "radial_cells": cfg.radial_cells, "axial_cells": cfg.axial_cells})
    return pp.lpm.case(spec, points=points, normals=normals, query=xyz, target=target)


def _impact_problem() -> CustomProblem:
    return pp.lpm.problem(
        "automotive_impact", dim=3, title="Guided elastic automotive coupon impact, fixed normalized snapshot",
        domain="civilian automotive material safety verification",
        geometry_params={"length": (.08, .12), "width": (.018, .024), "depth": (.018, .024)},
        operating_params={"young_modulus": (80e6, 120e6), "density": (900., 1100.), "speed": (1.5, 2.5)},
        fields={"ux": "m", "vx": "m/s", "sigma_xx": "Pa", "kinetic_energy_density": "J/m^3"},
        field_scale=(6e-4, 2., 7e5, 2e3), characteristic_length_m=.1, tolerance=.25,
        tolerance_note="Exploratory single-snapshot normalized field-relative-L2 target; not automotive safety criteria.",
        reference={"name": "CalculiX checked native explicit elastic guided impact", "implements": "solver",
                   "provenance": "Fresh PINNeAPPle GuidedImpact/run_guided_impact calls; actual FRD displacement, velocity, stress at exact native terminal frame; kinetic energy density derived from node velocity and declared material density. Full histories retained. No external datasets.",
                   "licence": "Apache-2.0", "citation": "https://www.dhondt.de/ccx_2.20.pdf",
                   "assumptions": ("Guided homogeneous low-speed elastic coupon and fully fixed barrier; face-to-face penalty contact",
                                   "Snapshot at t=gap/speed + 0.75*L/c (nominal impact plus three quarters of wave transit); time is not a model coordinate",
                                   "No plastic/folding/irreversible crush, full vehicle, restraints or injury model")},
        equations=("rho u_tt=div(sigma), elastic constitutive law and native contact",
                   "kinetic energy density = rho ||v||^2/2"),
    )


def _impact_callback(problem: CustomProblem, native_dir: Path, spec: DesignSpec):
    from pinneapple_simulation.external_solvers.calculix.automotive_impact import (
        GuidedImpact,
        run_guided_impact,
    )
    problem.validate_parameters(spec)
    out = _new_run(native_dir, spec)
    g, op = spec.geometry, spec.operating
    gap = 0.0002
    nx = 20
    c = math.sqrt(op["young_modulus"] / op["density"])
    end = gap/op["speed"] + .75*g["length"]/c
    dt = min(end/500, .05*min(g["length"]/nx, g["width"], g["depth"])/c)
    cfg = GuidedImpact(**g, **op, nx=nx, ny=1, nz=1, gap=gap, end_time=end,
                       max_time_increment=dt, output_every=5)
    run = run_guided_impact(cfg, out / "ccx")
    if run.metrics["numerical_screen"] != "PASS" or not run.metrics["checks"]["contact_observed"]:
        raise ValueError("native impact did not pass its required physical screening")
    native = run.native
    points, normals = _surface_cloud(native)
    xyz = native.frd.coordinates
    coupon = xyz[:, 0] <= cfg.length * (1 + 6e-6)
    if not coupon.any() or coupon.all():
        raise ValueError("native coupon/barrier identities could not be separated by undeformed clearance")
    for name in ("DISP", "VELO", "STRESS"):
        if not math.isclose(native.field(name).abscissa, end, rel_tol=6e-6, abs_tol=1e-12):
            raise ValueError("native terminal frame does not correspond to required normalized snapshot")
    stress_components = native.field("STRESS").components
    if "SXX" not in stress_components or native.field("DISP").components != ("D1", "D2", "D3") or native.field("VELO").components != ("V1", "V2", "V3"):
        raise ValueError("native terminal fields have unexpected components")
    v = native.array("VELO")[coupon]
    energy_density = .5*cfg.density*np.sum(v*v, axis=1)
    target = np.column_stack((native.array("DISP")[coupon, 0], v[:, 0],
                              native.array("STRESS")[coupon, stress_components.index("SXX")], energy_density))
    _store(out, spec, native, points, normals, xyz[coupon], native.frd.node_ids[coupon], target,
           problem.field_names, "guided low-speed elastic automotive coupon snapshot; no irreversible crush",
           run.metrics, query_source="actual undeformed coupon nodes, geometry cloud includes coupon + barrier",
           snapshot={"native_time_s": float(run.time[-1]), "requested_time_s": end,
                     "normalized_elapsed_transit": .75, "reference_wave_speed_m_s": c,
                     "nominal_first_contact_s": gap/op["speed"]},
           derived_field="kinetic_energy_density = 0.5 * declared density * sum(native velocity squared); local nodal quantity, not integrated native energy",
           mesh={"axial_cells": nx, "transverse_cells_width": 1, "transverse_cells_depth": 1},
           native_transient_artifact="ccx/impact_fields.npz", native_transient_metrics="ccx/impact_metrics.json")
    return pp.lpm.case(spec, points=points, normals=normals, query=xyz[coupon], target=target)


def make(case_name: str, native_dir: Path):
    """Return the portable problem contract and stable-geometry solver callback."""
    if case_name == "drill_pipe":
        problem = _drill_problem()
        callback = _drill_callback
    elif case_name == "automotive_impact":
        problem = _impact_problem()
        callback = _impact_callback
    else:
        raise KeyError(case_name)
    native_dir = Path(native_dir)
    return problem, lambda spec: callback(problem, native_dir, spec)
