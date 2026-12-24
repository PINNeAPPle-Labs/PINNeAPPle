"""Executable civilian industrial starter cases using PINNeAPPle's native solvers.

These are independent scoped physics subproblems, not calibrated plant twins.
See README.md for the assumptions, input units, and missing physical coupling.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


def _int_range(value, name, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} requires an integer in [{lo}, {hi}]")


@dataclass(frozen=True)
class Exchanger:
    length_m: float = 1.0
    gap_m: float = 0.25
    width_m: float = 0.3
    density_kg_m3: float = 1000.
    kinematic_viscosity_m2_s: float = .02
    pressure_drop_pa: float = 40.
    wall_thickness_m: float = .02
    wall_conductivity_w_m_k: float = 16.
    hot_bulk_k: float = 360.
    cold_bulk_k: float = 300.
    hot_film_w_m2_k: float = 500.
    cold_film_w_m2_k: float = 250.
    mesh_axial: int = 18
    mesh_transverse: int = 6

    def __post_init__(self):
        for f in fields(self):
            if f.name.startswith("mesh_"):
                _int_range(getattr(self, f.name), f.name, 3, 36)
            else:
                _positive(getattr(self, f.name), f.name)
        if self.hot_bulk_k <= self.cold_bulk_k:
            raise ValueError("hot_bulk_k must exceed cold_bulk_k")
        # This template is a laminar passage demo and does not select a
        # turbulent model or represent full conjugate heat transfer.
        characteristic_u = self.pressure_drop_pa / self.density_kg_m3 * self.gap_m**2 / (
            8 * self.kinematic_viscosity_m2_s * self.length_m)
        if characteristic_u * min(self.gap_m, self.width_m) / self.kinematic_viscosity_m2_s > 500:
            raise ValueError("parameters outside this low-Re laminar template; use an audited turbulence case")


@dataclass(frozen=True)
class DrillPipe:
    inner_radius_m: float = .04
    outer_radius_m: float = .055
    length_m: float = .4
    young_modulus_pa: float = 210.e9
    poisson_ratio: float = .3
    axial_force_n: float = 80.e3
    sectors: int = 24
    radial_cells: int = 2
    axial_cells: int = 4

    def __post_init__(self):
        for n in ("inner_radius_m", "outer_radius_m", "length_m", "young_modulus_pa", "axial_force_n"):
            _positive(getattr(self, n), n)
        if self.outer_radius_m <= self.inner_radius_m:
            raise ValueError("outer_radius_m must exceed inner_radius_m")
        if (isinstance(self.poisson_ratio, bool) or not isinstance(self.poisson_ratio, (int, float))
                or not math.isfinite(self.poisson_ratio) or not -1 < self.poisson_ratio < .5):
            raise ValueError("poisson_ratio must lie in (-1,.5)")
        _int_range(self.sectors, "sectors", 8, 64)
        _int_range(self.radial_cells, "radial_cells", 1, 8)
        _int_range(self.axial_cells, "axial_cells", 1, 20)
        if self.sectors % 4:
            raise ValueError("sectors must be divisible by four")
        if self.axial_force_n / (math.pi * (self.outer_radius_m**2 - self.inner_radius_m**2)
                                 * self.young_modulus_pa) > .005:
            raise ValueError("case requires small elastic strain; no plastic material law in this template")


@dataclass(frozen=True)
class FurnaceWall:
    thickness_m: float = .25
    width_m: float = .25
    conductivity_w_m_k: float = 2.
    capacity_j_m3_k: float = 2.e6
    hot_bulk_k: float = 1450.
    cold_bulk_k: float = 310.
    hot_film_w_m2_k: float = 70.
    cold_film_w_m2_k: float = 12.
    initial_k: float = 310.
    duration_s: float = 3600.
    steps: int = 20
    nx: int = 24
    ny: int = 4

    def __post_init__(self):
        for f in fields(self):
            if f.name in {"steps", "nx", "ny"}:
                _int_range(getattr(self, f.name), f.name, 2, 120)
            else:
                _positive(getattr(self, f.name), f.name)
        if not self.cold_bulk_k <= self.initial_k <= self.hot_bulk_k:
            raise ValueError("require cold_bulk_k <= initial_k <= hot_bulk_k")


@dataclass(frozen=True)
class Reservoir:
    cells_x: int = 8
    cell_width_m: float = 20.
    top_depth_m: float = 1000.
    lower_perm_md: float = 50.
    upper_perm_md: float = 150.
    vertical_perm_md: float = 10.
    porosity: float = .2
    pressure_bar: float = 200.
    initial_water: float = .2
    injection_rate_m3_day: float = 10.
    injection_max_bhp_bar: float = 300.
    production_bhp_bar: float = 190.
    duration_days: float = 7.

    def __post_init__(self):
        for f in fields(self):
            if f.name == "cells_x":
                _int_range(self.cells_x, "cells_x", 3, 30)
            else:
                _positive(getattr(self, f.name), f.name)
        if not 0 < self.porosity < 1 or not 0 < self.initial_water < 1:
            raise ValueError("porosity and initial_water must be in (0,1)")
        if not float(self.duration_days).is_integer() or self.duration_days < 3:
            raise ValueError("this template requires at least three whole report days")
        if not 50 <= self.production_bhp_bar < self.pressure_bar < self.injection_max_bhp_bar <= 400:
            raise ValueError("BHP and initial pressure must be within default PVDO table and ordered")


def plate_problem(thickness, width, conductivity, hot, cold, hot_film, cold_film, nx, ny, **extra):
    from pinneapple_simulation.external_solvers.fenics.native import (
        FenicsBoxMesh,
        FenicsScalarBoundary,
        FenicsScalarProblem,
    )
    return FenicsScalarProblem(
        mesh=FenicsBoxMesh(((0., thickness), (0., width)), (nx, ny)),
        boundaries=(FenicsScalarBoundary("x-", "robin", hot, transfer=hot_film),
                    FenicsScalarBoundary("x+", "robin", cold, transfer=cold_film)),
        conductivity=conductivity, field_name="temperature", field_units="K", **extra
    )


def exact_plate(c, thickness, conductivity, hot, cold, hhot, hcold):
    flux = (hot - cold) / (1 / hhot + thickness / conductivity + 1 / hcold)
    return hot - flux / hhot - flux * c / conductivity, flux


def run_exchanger(c, out):
    from pinneapple_simulation.external_solvers.fenics.native import solve_native
    from pinneapple_simulation.external_solvers.openfoam.box_cases import (
        BoundaryValue,
        BoxMesh,
        BoxNumerics,
        LaminarFlowBox,
        run_openfoam_box,
    )

    mesh = BoxMesh((c.length_m, c.gap_m, c.width_m),
                   (c.mesh_axial, c.mesh_transverse, c.mesh_transverse),
                   wall_patches=("ymin", "ymax", "zmin", "zmax"))
    u = {p: BoundaryValue("fixedValue", (0., 0., 0.)) for p in mesh.wall_patches}
    p = {name: BoundaryValue("zeroGradient") for name in mesh.wall_patches}
    u.update(xmin=BoundaryValue("zeroGradient"), xmax=BoundaryValue("zeroGradient"))
    p.update(xmin=BoundaryValue("fixedValue", c.pressure_drop_pa / c.density_kg_m3),
             xmax=BoundaryValue("fixedValue", 0.))
    fluid = run_openfoam_box(LaminarFlowBox(
        mesh, BoxNumerics(600, 1, 600, convection="upwind"), c.kinematic_viscosity_m2_s, u, p))
    wall = solve_native(plate_problem(
        c.wall_thickness_m, c.width_m, c.wall_conductivity_w_m_k,
        c.hot_bulk_k, c.cold_bulk_k, c.hot_film_w_m2_k, c.cold_film_w_m2_k, 12, 6))
    exact, flux = exact_plate(wall.coordinates[:, 0], c.wall_thickness_m,
                             c.wall_conductivity_w_m_k, c.hot_bulk_k, c.cold_bulk_k,
                             c.hot_film_w_m2_k, c.cold_film_w_m2_k)
    np.savez_compressed(out / "fields.npz", coolant_centres_m=fluid.cell_centres,
                        coolant_volume_m3=fluid.cell_volumes, coolant_velocity_m_s=fluid.fields["U"][-1],
                        coolant_kinematic_pressure_m2_s2=fluid.fields["p"][-1],
                        plate_coordinates_m=wall.coordinates, plate_connectivity=wall.connectivity,
                        plate_temperature_k=wall.values[-1, :, 0])
    velocity = fluid.fields["U"][-1, :, 0]
    return {
        "native_solvers": ["OpenFOAM SIMPLE", "DOLFINx steady solid heat"],
        "scope": "independent laminar rectangular passage and Robin separating-wall heat transfer; not coupled",
        "mean_velocity_m_s": float(np.average(velocity, weights=fluid.cell_volumes)),
        "thermal_analytic_flux_w_m2": float(flux),
        "plate_temperature_max_error_k": float(np.max(np.abs(wall.values[-1, :, 0] - exact))),
        "provenance": {"fluid": fluid.provenance, "wall": wall.provenance},
    }


def pipe_deck(c):
    """Generate a polygonal annular drill-pipe segment, uniform axial traction.

    Planar nodal equivalent loads are derived from the polygonal face area.
    Radial contraction is free; three in-plane DOFs remove rigid modes.
    """
    n, nr, nz = c.sectors, c.radial_cells, c.axial_cells
    radii = np.linspace(c.inner_radius_m, c.outer_radius_m, nr+1)
    def node(z, r, i):
        return (z*(nr+1)+r)*n+i%n+1
    lines = ["*HEADING", "Civil drilling pipe segment: axial tension, SI", "*NODE"]
    for z in range(nz+1):
        for r, radius in enumerate(radii):
            for i in range(n):
                a = 2*math.pi*i/n
                lines.append(f"{node(z,r,i)}, {radius*math.cos(a):.12g}, {radius*math.sin(a):.12g}, {z*c.length_m/nz:.12g}")
    lines.append("*ELEMENT, TYPE=C3D8, ELSET=PIPE")
    e = 0
    nodal_area = {}
    for z in range(nz):
        for r in range(nr):
            # Positive right-handed ordering: radial then angular then z.
            a = .5*math.sin(2*math.pi/n)*(radii[r+1]**2-radii[r]**2)
            for i in range(n):
                corners = [node(z,r,i), node(z,r+1,i), node(z,r+1,i+1), node(z,r,i+1)]
                top = [node(z+1,r,i), node(z+1,r+1,i), node(z+1,r+1,i+1), node(z+1,r,i+1)]
                e += 1
                lines.append(", ".join(map(str, [e, *corners, *top])))
                if z == nz-1:
                    # Consistent bilinear face integration on a straight-sided
                    # annular wedge: Jacobian varies linearly in radial direction.
                    inner = a*(2*radii[r]+radii[r+1])/(6*(radii[r]+radii[r+1]))
                    outer = a*(radii[r]+2*radii[r+1])/(6*(radii[r]+radii[r+1]))
                    for nid, portion in zip(top, [inner, outer, outer, inner], strict=True):
                        nodal_area[nid] = nodal_area.get(nid, 0.) + portion
    area = sum(nodal_area.values())
    lines += ["*NSET,NSET=BASE,GENERATE", f"1,{(nr+1)*n},1",
              "*MATERIAL,NAME=STEEL", "*ELASTIC", f"{c.young_modulus_pa},{c.poisson_ratio}",
              "*SOLID SECTION,ELSET=PIPE,MATERIAL=STEEL", "*BOUNDARY", "BASE,3,3,0",
              f"{node(0,0,0)},1,2,0", f"{node(0,0,n//2)},2,2,0",
              "*STEP", "*STATIC", "1.,1.", "*CLOAD"]
    for nid, a in nodal_area.items():
        lines.append(f"{nid},3,{c.axial_force_n*a/area:.12g}")
    lines += ["*NODE FILE", "U", "*EL FILE", "S", "*END STEP"]
    return "\n".join(lines)+"\n", area


def run_drillpipe(c, out):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    deck, area = pipe_deck(c)
    run = run_native_case(NativeCase(deck, "SI", required_fields=("DISP", "STRESS")), out/"ccx")
    displacement = run.array("DISP")[:, :3]
    xyz = run.frd.coordinates
    tip = np.isclose(xyz[:, 2], c.length_m, rtol=1e-6)
    exact = c.axial_force_n*c.length_m/(c.young_modulus_pa*area)
    measured = float(displacement[tip, 2].mean())
    np.savez_compressed(out/"fields.npz", node_ids=run.frd.node_ids, coordinates_m=xyz,
                        displacement_m=displacement, stress_pa=run.array("STRESS"))
    return {"native_solvers": ["CalculiX static elasticity C3D8"],
            "scope": "unthreaded drill pipe under axial tension; no rotating drillstring, contact, or formation",
            "area_polygon_m2": area, "analytic_axial_displacement_m": exact,
            "mean_tip_axial_displacement_m": measured,
            "relative_tip_error": abs(measured-exact)/abs(exact),
            "provenance": run.manifest}


def run_furnace(c, out):
    from pinneapple_simulation.external_solvers.fenics.native import FenicsTimeGrid, solve_native

    args = (c.thickness_m, c.width_m, c.conductivity_w_m_k, c.hot_bulk_k,
            c.cold_bulk_k, c.hot_film_w_m2_k, c.cold_film_w_m2_k, c.nx, c.ny)
    transient = solve_native(plate_problem(*args, capacity=c.capacity_j_m3_k,
        time=FenicsTimeGrid(c.duration_s/c.steps, c.steps, c.initial_k)))
    steady = solve_native(plate_problem(*args))
    exact, flux = exact_plate(steady.coordinates[:, 0], c.thickness_m, c.conductivity_w_m_k,
                             c.hot_bulk_k, c.cold_bulk_k, c.hot_film_w_m2_k, c.cold_film_w_m2_k)
    np.savez_compressed(out/"fields.npz", coordinates_m=transient.coordinates,
                        connectivity=transient.connectivity, time_s=transient.times,
                        temperature_k=transient.values[:, :, 0],
                        steady_temperature_k=steady.values[-1, :, 0])
    return {"native_solvers": ["DOLFINx transient and steady solid heat"],
            "scope": "homogeneous refractory wall through-thickness thermal transient; no reacting furnace shaft",
            "final_min_temperature_k": float(transient.values[-1].min()),
            "final_max_temperature_k": float(transient.values[-1].max()),
            "steady_analytic_flux_w_m2": float(flux),
            "steady_max_error_k": float(np.max(np.abs(steady.values[-1, :, 0]-exact))),
            "provenance": {"transient": transient.provenance, "steady": steady.provenance}}


def run_reservoir(c, out):
    from pinneapple_simulation.oilfield.opm_cases import (
        OpmCartesianGrid,
        OpmControl,
        OpmReservoirCase,
        OpmScheduleInterval,
        OpmWell,
        run_opm_reservoir,
    )
    grid = OpmCartesianGrid((c.cell_width_m,)*c.cells_x, (20.,20.), (5.,8.), c.top_depth_m)
    perm = np.broadcast_to(np.asarray([c.upper_perm_md, c.lower_perm_md]), grid.shape)
    wells = (OpmWell("INJ", "injector", ((0,0,0), (0,0,1))),
             OpmWell("PROD", "producer", ((c.cells_x-1,1,0), (c.cells_x-1,1,1))))
    # Whole report days avoid calendar quantization in native restart headers.
    report_days = (int(c.duration_days/3), int(2*c.duration_days/3), int(c.duration_days))
    schedule = tuple(OpmScheduleInterval(day, {
        "INJ": OpmControl("RATE", c.injection_rate_m3_day, c.injection_max_bhp_bar),
        "PROD": OpmControl("BHP", c.production_bhp_bar)})
        for day in report_days)
    result = run_opm_reservoir(OpmReservoirCase(
        grid=grid, porosity=c.porosity, permx_md=perm, permy_md=perm,
        permz_md=c.vertical_perm_md, initial_pressure_bar=c.pressure_bar,
        initial_water=c.initial_water, wells=wells, schedule=schedule), out/"flow")
    np.savez_compressed(out/"fields.npz", time_s=result.time_s, x_m=result.x_m, y_m=result.y_m,
                        depth_m=result.depth_m, pressure_pa=result.pressure_pa,
                        water_saturation=result.water_saturation, oil_saturation=result.oil_saturation)
    return {"native_solvers": ["OPM Flow dead-oil/water"],
            "scope": "synthetic layered heterogeneous Cartesian waterflood with two wells; no field calibration",
            "final_pressure_range_pa": [float(result.pressure_pa[-1].min()), float(result.pressure_pa[-1].max())],
            "final_water_saturation_range": [float(result.water_saturation[-1].min()),
                                             float(result.water_saturation[-1].max())],
            "provenance": {"version": result.native.version, "hashes": dict(result.native.hashes),
                           "arguments": result.native.arguments}}


CASES = {
    "heat_exchanger": (Exchanger, run_exchanger),
    "drill_pipe": (DrillPipe, run_drillpipe),
    "furnace_wall": (FurnaceWall, run_furnace),
    "oil_reservoir": (Reservoir, run_reservoir),
}


def config_for(case, overrides):
    cls, _ = CASES[case]
    if not isinstance(overrides, dict):
        raise ValueError("params must be a JSON object")
    unknown = set(overrides) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    return cls(**overrides)


def run_case(case, overrides, out):
    config = config_for(case, overrides)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _, runner = CASES[case]
    result = {"case": case, "configuration": asdict(config), **runner(config, out)}
    # Native metadata may carry tuples/NumPy values; no fabricated values.
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False,
        default=lambda a: a.tolist() if isinstance(a, np.ndarray) else str(a)) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--params", default="{}", help="JSON object with case configuration overrides")
    parser.add_argument("--out", type=Path, help="new output directory (no stale-results reuse)")
    parser.add_argument("--list", action="store_true", help="print available cases and default parameters")
    args = parser.parse_args()
    if args.list:
        print(json.dumps({k: asdict(cls()) for k, (cls, _) in CASES.items()}, indent=2))
        return
    if args.case is None or args.out is None:
        parser.error("--case and --out are required")
    result = run_case(args.case, json.loads(args.params), args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "provenance"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
