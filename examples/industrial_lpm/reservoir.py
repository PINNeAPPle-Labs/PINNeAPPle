"""Native OPM Flow → PINNeAPPle custom LPM, synthetic layered reservoir.

The target is the final native report only; all native report fields and
summary histories are retained as provenance, not mixed into a spatial target.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pinneapple import lpm
from pinneapple_neural.lpm_pipeline import CaseData, CustomProblem, DesignSpec
from pinneapple_simulation.oilfield import (
    OpmCartesianGrid,
    OpmControl,
    OpmDeadOilFluid,
    OpmNumerics,
    OpmReservoirCase,
    OpmScheduleInterval,
    OpmWell,
    run_opm_reservoir,
)

CASE_NAMES = ("oil_reservoir",)
TOP_DEPTH_M = 1000.
REPORT_DAYS = (5., 10., 15.)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _grid(spec: DesignSpec) -> OpmCartesianGrid:
    g = spec.geometry
    dx = tuple(g["length_m"] * np.asarray([.12, .17, .2, .2, .17, .14]))
    dy = tuple(g["width_m"] * np.asarray([.3, .4, .3]))
    f = g["top_layer_fraction"]
    dz = (g["thickness_m"] * f, g["thickness_m"] * (1. - f))
    return OpmCartesianGrid(dx, dy, dz, top_depth_m=TOP_DEPTH_M)


def _surface(grid: OpmCartesianGrid) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Exact rectangular outer cell-face centres, in local metres (+z downward)."""
    edges = tuple(np.r_[0., np.cumsum(dx)] for dx in (grid.dx_m, grid.dy_m, grid.dz_m))
    centres = tuple((e[:-1] + e[1:]) * .5 for e in edges)
    surface, normals = [], []
    for axis in range(3):
        transverse = [i for i in range(3) if i != axis]
        mesh = np.meshgrid(*(centres[i] for i in transverse), indexing="ij")
        for side in (-1, 1):
            face = np.empty((mesh[0].size, 3))
            face[:, axis] = edges[axis][0 if side == -1 else -1]
            for i, m in zip(transverse, mesh, strict=True):
                face[:, i] = m.ravel(order="C")
            normal = np.zeros_like(face)
            normal[:, axis] = side
            surface.append(face)
            normals.append(normal)
    return np.vstack(surface), np.vstack(normals), edges


def _geometry_for_solver(spec: DesignSpec) -> tuple[OpmReservoirCase, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    grid = _grid(spec)
    op = spec.operating
    # Deterministically layered and laterally heterogeneous rock. Every
    # varying geological parameter is a declared LPM conditioning input.
    k = (op["base_permx_md"] * np.asarray([1., .8, 1.15, .7, 1.2, .9])[:, None, None]
         * np.asarray([.9, 1.1, 1.])[None, :, None]
         * np.asarray([1., op["bottom_layer_perm_multiplier"]])[None, None, :])
    porosity = np.broadcast_to(np.asarray([.18, .24])[None, None, :], grid.shape)
    rate, bhp = op["injection_rate_m3_day"], op["producer_bhp_bar"]
    nx, ny, nz = grid.shape
    case = OpmReservoirCase(
        grid=grid, fluid=OpmDeadOilFluid(), porosity=porosity,
        permx_md=k, permy_md=.6 * k, permz_md=.08 * k,
        initial_pressure_bar=210., initial_water=.2,
        wells=(
            OpmWell("INJ", "injector", tuple((0, ny // 2, z) for z in range(nz))),
            OpmWell("PROD", "producer", tuple((nx - 1, ny // 2, z) for z in range(nz))),
        ),
        schedule=tuple(
            OpmScheduleInterval(day, {
                "INJ": OpmControl("RATE", rate * fraction, 350.),
                "PROD": OpmControl("BHP", bhp),
            })
            for day, fraction in zip(REPORT_DAYS, (.65, 1., .85), strict=True)
        ),
    )
    points, normals, edges = _surface(grid)
    return case, points, normals, edges


def _problem() -> CustomProblem:
    return lpm.problem(
        "oil_reservoir",
        title="Layered reservoir waterflood at day 15",
        domain="petroleum reservoir engineering",
        dim=3,
        fields={"pressure_pa": "Pa", "water_saturation": "1"},
        field_scale=(2.0e7, 1.0),
        characteristic_length_m=100.,
        geometry_params={
            "length_m": (80., 120.),
            "width_m": (24., 48.),
            "thickness_m": (8., 16.),
            "top_layer_fraction": (.32, .58),
        },
        operating_params={
            "base_permx_md": (80., 160.),
            "bottom_layer_perm_multiplier": (1.8, 3.2),
            "injection_rate_m3_day": (18., 40.),
            "producer_bhp_bar": (188., 196.),
        },
        tolerance=.05,
        tolerance_note="Illustrative research target, not an industrial acceptance criterion.",
        reference={
            "name": "OPM Flow native finite-volume dead-oil/water",
            "implements": "solver",
            "provenance": "Each design is computed from its generated native Eclipse deck; no synthetic field formula.",
            "licence": "GPL-3.0-or-later",
            "citation": "https://opm-project.org/?page_id=19",
            "assumptions": (
                "synthetic fully active 6×3×2 rectilinear grid with two layers",
                "directional permeability, compressible dead oil/water, one PVT/SAT region",
                "initial pressure 210 bar, initial water saturation 0.2, named fully completed wells",
                "fixed 15-day schedule; final actual native report is the target",
                "local Cartesian coordinates with depth positive down, origin 1000 m below datum",
                "not a history-matched reservoir or field validation",
            ),
        },
    )


def make(case_name: str, native_dir: Path) -> tuple[CustomProblem, Callable[[DesignSpec], CaseData]]:
    """Return the custom LPM contract and native simulator callback."""
    if case_name not in CASE_NAMES:
        raise ValueError(f"Unknown reservoir LPM case: {case_name}")
    problem = _problem()
    native_dir = Path(native_dir)

    def simulate(spec: DesignSpec) -> CaseData:
        problem.validate_parameters(spec)
        if not isinstance(spec.label, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", spec.label):
            raise ValueError("Use a safe dataset-generated design label")
        path = native_dir / spec.label
        path.mkdir(parents=True, exist_ok=False)
        cfg, points, normals, edges = _geometry_for_solver(spec)
        # The deck writes exact cell widths and top depths; these are not a
        # learned geometry approximation or normals at interior query cells.
        np.savez_compressed(
            path / "geometry.npz", points_m=points, normals=normals,
            x_edges_m=edges[0], y_edges_m=edges[1], depth_below_top_edges_m=edges[2],
            top_depth_m=TOP_DEPTH_M,
        )
        result = run_opm_reservoir(
            cfg, path / "flow",
            executable=os.environ.get("OPM_FLOW_EXECUTABLE", os.environ.get("OPM_FLOW_TEST_EXECUTABLE", "flow")),
            threads=1, timeout_s=120., numerics=OpmNumerics(linear_solver="cprw"),
        )
        # Use coordinates from the native result contract, not interpolation.
        # Translate native absolute depth into local physical metres for LPM.
        axes = (result.x_m, result.y_m, result.depth_m - TOP_DEPTH_M)
        query = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3, order="C")
        target = np.column_stack((
            result.pressure_pa[-1].ravel(order="C"),
            result.water_saturation[-1].ravel(order="C"),
        ))
        if not np.isfinite(target).all():
            raise ValueError("Native output is not a finite LPM target")
        requested = result.requested_time_s
        if requested is None:
            raise ValueError("Use the timestamp-aware OPM Flow adapter; nominal schedule missing")
        np.savez_compressed(
            path / "native_fields.npz",
            x_m=result.x_m, y_m=result.y_m, depth_m=result.depth_m,
            time_s=result.time_s, requested_time_s=requested,
            pressure_pa=result.pressure_pa, water_saturation=result.water_saturation,
            oil_saturation=result.oil_saturation,
            porosity=cfg.porosity, permx_md=cfg.permx_md, permy_md=cfg.permy_md, permz_md=cfg.permz_md,
            query_m=query, target=target, summary_values=result.summary.values,
            summary_time_s=result.summary.time_s,
        )
        (path / "summary_columns.json").write_text(
            json.dumps([asdict(c) for c in result.summary.columns], indent=2), encoding="utf-8")
        provenance = {
            "solver": "OPM Flow", "version": result.native.version,
            "source": "native generated Eclipse deck",
            "native_execution": True,
            "source_hashes": dict(result.native.hashes),
            "native_artifacts": {"flow/" + name: sha for name, sha in result.native.hashes.items()},
            "geometry_sha256": _digest(path / "geometry.npz"),
            "fields_sha256": _digest(path / "native_fields.npz"),
            "summary_columns_sha256": _digest(path / "summary_columns.json"),
            "solver_arguments": list(result.native.arguments),
            "spec": spec.as_dict(),
            "units": {"pressure_pa": "Pa", "water_saturation": "1", "oil_saturation": "1",
                      "time_s": "s", "x_m": "m", "y_m": "m", "depth_m": "m positive down",
                      "summary_values": "native units in summary_columns.json"},
            "coordinate_frame": {
                "x_y_origin_m": [0., 0.], "top_depth_m": TOP_DEPTH_M,
                "query_z": "absolute native depth_m minus top_depth_m, positive down",
                "geometry_samples": "outer physical cell-face centres with outward unit normals",
                "query_samples": "native cell centres",
                "array_order": "restart reshaped to native (i,j,k); query/target flattened C order together",
            },
            "target": {
                "fields": list(problem.field_names), "units": list(problem.field_units),
                "report_index": -1, "actual_time_s": float(result.time_s[-1]),
                "requested_time_s": float(requested[-1]),
                "note": "fixed nominal final report; not a time-conditioned trajectory model",
            },
            "limitations": [
                "Synthetic 36-cell dead-oil/water model, not a field-scale reservoir or SPE10.",
                "The final-time field is verified as native output, not independently calibrated or converged.",
                "Field values are saved exactly; no mock, interpolation or analytical target.",
            ],
        }
        (path / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        return lpm.case(spec, points=points, normals=normals, query=query, target=target)

    return problem, simulate
