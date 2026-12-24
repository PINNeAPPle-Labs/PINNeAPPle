"""Native thermal data callbacks for the industrial LPM starter campaign.

Geometry/operating conditions come from the native PINNeAPPle LPM design-space
sampler. All targets are independent native-solver DOF/cell samples: no analytic
reference values, interpolation or invented solid-fluid field components. The
small geometry families are engineering demonstrations, not calibrated plants.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

CASE_NAMES = ("exchanger_cht", "furnace_wall")

# One fixed native report time for all exchanger designs; the wall history's
# final report time is an explicit operating parameter.
EXCHANGER_TIME_S = 8.0
EXCHANGER_DT_S = .2
EXCHANGER_AXIAL = 12
EXCHANGER_QUADRANT_CELLS = 2
EXCHANGER_RADIAL = (2, 1, 2)
WALL_STEPS = 16
# Uniform reference mesh for this design space. The earlier coarse
# tetrahedral prototype produced temperature undershoot on a short-duration
# native case; a single-case refinement audit motivated the 28-cell Q1 mesh.
WALL_SUBDIVISIONS = (28, 3, 3)
WALL_CELL = "tensor"


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unable to serialize {type(value).__name__}")


def _json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False, default=_json_default) + "\n")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _case_directory(root, spec):
    if not re.fullmatch(r"custom-[0-9]{7}", spec.label):
        raise ValueError("Expected safe native LPM design label custom-NNNNNNN")
    case_dir = Path(root) / spec.label
    case_dir.mkdir(parents=True, exist_ok=False)
    return case_dir


def _exchanger_surface(radii, length):
    """Sampling of the faceted O-grid geometry from the configured blockMesh arcs.

    With two cells per quadrant the three radial interfaces are octagons, with
    vertices at pi/4+k*pi/4. Use chord-centre samples (on the planar design faces)
    rather than sampling field grid points or a circumscribed ideal cylinder.
    Normals are outward from the central separating wall on its inner/outer
    surfaces, and outward from the complete cylindrical domain on its hull/end
    caps. Two internal interface surfaces and the exterior hull are represented
    distinctly instead of merging or duplicating their opposite-region normals.
    """
    ri, ro, rs = radii
    n = 4 * EXCHANGER_QUADRANT_CELLS
    theta = math.pi/4 + np.arange(n)*2*math.pi/n
    radial_vertices = np.column_stack([np.cos(theta), np.sin(theta)])
    mids = (radial_vertices + np.roll(radial_vertices, -1, axis=0)) / 2
    normals_xy = mids / np.linalg.norm(mids, axis=1, keepdims=True)
    points, normals, surfaces = [], [], []
    z_samples = length * (np.arange(8) + .5) / 8
    for radius, sign, name in ((ri, -1., "wall_inner"), (ro, 1., "wall_outer"), (rs, 1., "domain_outer")):
        for z in z_samples:
            xyz = np.column_stack([radius*mids, np.full(n, z)])
            normal = np.column_stack([sign*normals_xy, np.zeros(n)])
            points.append(xyz)
            normals.append(normal)
            surfaces.extend([name]*len(xyz))
    # End caps cover the disk, solid annulus and cold annulus to expose
    # through-opening sizes and orientation. Samples exclude cap seams.
    for z, sign, name in ((0., -1., "end_z0"), (length, 1., "end_zL")):
        for low, high in ((0., ri), (ri, ro), (ro, rs)):
            radius = (low + high)/2
            xyz = np.column_stack([radius*mids, np.full(n, z)])
            normal = np.column_stack([np.zeros((n, 2)), np.full(n, sign)])
            points.append(xyz)
            normals.append(normal)
            surfaces.extend([name]*len(xyz))
    return np.concatenate(points), np.concatenate(normals), np.asarray(surfaces)


def _box_surface(size):
    """Axis-aligned solid's six faces with outward unit normals, no seam duplications."""
    length = np.asarray(size, dtype=float)
    unit = (np.arange(6) + .5)/6
    aa, bb = np.meshgrid(unit, unit, indexing="ij")
    points, normals, groups = [], [], []
    for i, axis in enumerate(("x", "y", "z")):
        other = [j for j in range(3) if j != i]
        for sign, bound, side in ((-1., 0., "-"), (1., length[i], "+")):
            xyz = np.zeros((aa.size, 3))
            xyz[:, i] = bound
            xyz[:, other[0]] = aa.ravel()*length[other[0]]
            xyz[:, other[1]] = bb.ravel()*length[other[1]]
            normal = np.zeros_like(xyz)
            normal[:, i] = sign
            points.append(xyz)
            normals.append(normal)
            groups.extend([axis+side]*len(xyz))
    return np.concatenate(points), np.concatenate(normals), np.asarray(groups)


def _stream(mass_flow, temperature):
    # Fixed water-like constant properties (synthetic engineering inputs).
    return dict(mass_flow=mass_flow, density=998., viscosity=.001, cp=4180.,
                thermal_k=.6, temperature_k=temperature)


def _archive_exchanger_inputs(path, plan, reference_hashes):
    """Archive the candidate dictionary input and check it equals staged native input.

    The public concentric adapter creates a private scratch case. Reproduce its
    literal generated dictionaries and the adapter's two controlDict changes,
    then compare every member against actual input hashes. No inference or
    reconstruction of numerical result fields is performed.
    """
    from pinneapple_systems.process_components.cht_case import assemble_case

    result = assemble_case(plan, end_time=EXCHANGER_TIME_S, delta_t=EXCHANGER_DT_S,
                           quadrant_cells=EXCHANGER_QUADRANT_CELLS,
                           radial_cells=EXCHANGER_RADIAL)
    payload = {}
    for name, content in result["files"].items():
        if name == "system/controlDict":
            content = content.replace("purgeWrite 2;", "purgeWrite 0;")
            content = content.replace("writeFormat ascii;", "writeFormat ascii;\nwritePrecision 15;")
        payload[name] = content.encode()
    hashes = {name: _sha(data) for name, data in payload.items()}
    if hashes != reference_hashes:
        raise RuntimeError("Archived CHT dictionaries differ from actual staged inputs")
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        for name, data in sorted(payload.items()):
            z.writestr(name, data)


def _run_exchanger(problem, spec, root):
    from pinneapple.lpm import case
    from pinneapple_simulation.external_solvers.openfoam import run_concentric_cht
    from pinneapple_systems.process_components.cht_case_spec import plan_concentric_cht

    problem.validate_parameters(spec)
    g, o = spec.geometry, spec.operating
    ri = g["inner_radius_m"]
    ro = ri+g["wall_thickness_m"]
    rs = ro+g["cold_gap_m"]
    radii = (ri, ro, rs)
    length = g["length_m"]
    plan = plan_concentric_cht(
        radii, length, _stream(o["hot_mass_kg_s"], o["hot_inlet_k"]),
        _stream(o["cold_mass_kg_s"], o["cold_inlet_k"]),
        o["wall_conductivity_w_m_k"], axial_cells=EXCHANGER_AXIAL,
        sectors=4*EXCHANGER_QUADRANT_CELLS,
    )
    if max(region["reynolds"] for region in plan["regions"] if region["kind"] == "fluid") > 500:
        raise ValueError("Outside the admitted low-Re laminar exchanger demonstration")
    folder = _case_directory(root, spec)
    result = run_concentric_cht(
        plan, end_time=EXCHANGER_TIME_S, delta_t=EXCHANGER_DT_S,
        quadrant_cells=EXCHANGER_QUADRANT_CELLS, radial_cells=EXCHANGER_RADIAL,
        timeout_s=180, max_cells=5000,
    )
    native = result.native
    if not native.completed or not np.isclose(native.times[-1], EXCHANGER_TIME_S, rtol=0, atol=1e-8):
        raise RuntimeError("Incomplete CHT report time; refusing training targets")
    # Temperature exists in all three regions. The fluid velocity and pressure
    # do not exist in the solid wall and are archived with their own region
    # coordinates, not padded with zeros to make fabricated training labels.
    query, target, labels = [], [], []
    fields = {"time_s": native.times.copy()}
    units = {}
    for name in ("hot", "wall", "cold"):
        region = native.regions[name]
        if not region.completed or not np.array_equal(region.times, native.times):
            raise RuntimeError("Native CHT regions have inconsistent report times")
        coords = region.cell_centres
        values = region.fields["T"][-1]
        if values.shape != (len(coords), 1):
            raise RuntimeError("unexpected cell-centred temperature shape")
        query.append(coords)
        target.append(values)
        labels.extend([name]*len(coords))
        fields[f"{name}_cell_centres_m"] = coords
        fields[f"{name}_cell_volumes_m3"] = region.cell_volumes
        fields[f"{name}_temperature_k"] = region.fields["T"]
        units[f"{name}_temperature_k"] = "K"
        if name != "wall":
            fields[f"{name}_velocity_m_s"] = region.fields["U"]
            fields[f"{name}_pressure_pa"] = region.fields["p"]
            units[f"{name}_velocity_m_s"] = "m/s"
            units[f"{name}_pressure_pa"] = "Pa"
    for rn, patch_series in native.patches.items():
        for (field, patch), data in patch_series.items():
            prefix = f"{rn}_{patch}_{field}"
            fields[prefix+"_values"] = data.values
            fields[prefix+"_centres_m"] = data.face_centres
            fields[prefix+"_areas_m2"] = data.area
            units[prefix+"_values"] = {"T": "K", "p": "Pa", "phi": "kg/s per face"}[field]
    query = np.concatenate(query)
    target = np.concatenate(target)
    if not np.isfinite(query).all() or not np.isfinite(target).all():
        raise RuntimeError("Non-finite native CHT labels")
    # This bounded low-speed constant-property heat exchange has no internal
    # heat source. Record extrema and reject catastrophic unphysical output;
    # small discrepancies are not silently corrected.
    if target.min() < o["cold_inlet_k"]-1. or target.max() > o["hot_inlet_k"]+1.:
        raise RuntimeError("Native CHT target substantially outside inlet temperature range")

    points, normals, surface_groups = _exchanger_surface(radii, length)
    np.savez_compressed(folder/"geometry.npz", points_m=points, outward_normals=normals,
                        surface_group=surface_groups)
    np.savez_compressed(folder/"native_fields.npz", **fields, lpm_query_m=query,
                        lpm_temperature_k=target, lpm_query_region=np.asarray(labels))
    _archive_exchanger_inputs(folder/"native_input.zip", plan, native.provenance["input_sha256"])
    with ZipFile(folder/"native_logs.zip", "w", compression=ZIP_DEFLATED) as z:
        for name, log in native.logs.items():
            z.writestr(name+".log", log)
    _json(folder/"provenance.json", {
        "case": spec.as_dict(), "solver": "OpenFOAM chtMultiRegionFoam",
        "version": native.provenance.get("build"), "source": native.provenance,
        "callback_sha256": _sha(Path(__file__).read_bytes()), "generated_plan": plan,
        "geometry_sampling": "faceted O-grid design hull and separating wall interface samples (distinct from native cell centres)",
        "geometry_radii_m": radii, "native_fields_units": units,
        "field_units": {"temperature_k": "K"}, "training_report_time_s": float(native.times[-1]),
        "training_sampling": "native temperature at all hot/wall/cold cell centres; final saved transient time",
        "n_query": len(query), "target_min_k": float(target.min()), "target_max_k": float(target.max()),
        "diagnostics": result.diagnostics,
        "limitations": ["Transient low-Re single-phase constant-property concentric demonstration; not steady or a calibrated exchanger",
                        "Surrogate only temperature; velocity and pressure archived for fluid cells only",
                        "Full heat conservation and experimental validation not established"],
    })
    return case(spec, points=points, normals=normals, query=query, target=target)


def _run_wall(problem, spec, root):
    from pinneapple.lpm import case
    from pinneapple_simulation.external_solvers.fenics import (
        FenicsBoxMesh,
        FenicsLinearOptions,
        FenicsScalarBoundary,
        FenicsScalarProblem,
        FenicsTimeGrid,
        solve_native,
    )

    problem.validate_parameters(spec)
    g, o = spec.geometry, spec.operating
    size = (g["thickness_m"], g["width_m"], g["height_m"])
    folder = _case_directory(root, spec)
    mesh = FenicsBoxMesh(tuple((0., d) for d in size), WALL_SUBDIVISIONS, cell=WALL_CELL)
    config = FenicsScalarProblem(
        mesh=mesh,
        boundaries=(FenicsScalarBoundary("x-", "robin", o["hot_bulk_k"], transfer=o["hot_film_w_m2_k"]),
                    FenicsScalarBoundary("x+", "robin", o["cold_bulk_k"], transfer=o["cold_film_w_m2_k"])),
        conductivity=o["conductivity_w_m_k"], capacity=o["capacity_j_m3_k"],
        time=FenicsTimeGrid(o["report_time_s"]/WALL_STEPS, WALL_STEPS, initial=o["cold_bulk_k"]),
        options=FenicsLinearOptions(degree=1, include_cell_fields=True),
        field_name="temperature_k", field_units="K", flux_units="W/m^2",
    )
    native = solve_native(config)
    if (len(native.times) != WALL_STEPS+1 or not np.isclose(native.times[-1], o["report_time_s"])
            or any(d["ksp_reason"] <= 0 for d in native.diagnostics)):
        raise RuntimeError("Incomplete native heat history; refusing training targets")
    query, target = native.coordinates, native.values[-1]
    if target.shape != (len(query), 1) or not np.isfinite(target).all():
        raise RuntimeError("Unexpected wall native samples")
    if native.values.min() < o["cold_bulk_k"]-2. or native.values.max() > o["hot_bulk_k"]+2.:
        raise RuntimeError("Native wall temperature history substantially outside admissible temperatures")
    points, normals, groups = _box_surface(size)
    np.savez_compressed(folder/"geometry.npz", points_m=points, outward_normals=normals, surface_group=groups)
    np.savez_compressed(folder/"native_fields.npz", dof_coordinates_m=query,
                        dof_connectivity=native.connectivity, time_s=native.times,
                        temperature_k=native.values, cell_coordinates_m=native.cell_coordinates,
                        cell_heat_flux_w_m2=native.cell_values, lpm_query_m=query, lpm_temperature_k=target)
    _json(folder/"provenance.json", {
        "case": spec.as_dict(), "solver": "DOLFINx/PETSc backward Euler thermal conduction",
        "version": native.provenance["dolfinx_version"], "source": native.provenance,
        "callback_sha256": _sha(Path(__file__).read_bytes()), "geometry_size_m": size,
        "geometry_sampling": "six rectangle faces of the generated 3-D solid design; outward normals",
        "native_fields_units": {"temperature_k": "K", "cell_heat_flux_w_m2": "W/m^2"},
        "field_units": {"temperature_k": "K"}, "training_report_time_s": float(native.times[-1]),
        "training_sampling": "native Q1 DOF temperature at requested final report duration; time is operating parameter",
        "n_query": len(query), "target_min_k": float(target.min()), "target_max_k": float(target.max()),
        "diagnostics": native.diagnostics,
        "native_mesh": {"cell": WALL_CELL, "subdivisions": WALL_SUBDIVISIONS,
                        "reference": "uniform 28x3x3 hexahedral Q1 for entire campaign"},
        "history_min_temperature_k": float(native.values.min()),
        "history_max_temperature_k": float(native.values.max()),
        "limitations": ["Homogeneous refractory solid transient with prescribed Robin bulk temperatures; not a reacting furnace shaft",
                        "No radiation, phase changes, fluid cooling network, chemical or structural coupling; source=0",
                        "Flux is native DG0 cell interpolation-point field, archived separately; no experimental validation"],
    })
    return case(spec, points=points, normals=normals, query=query, target=target)


def make(case_name: str, native_dir: Path):
    """Return an LPM CustomProblem and native data callback without training side effects."""
    from pinneapple.lpm import problem as lpm_problem

    licence = "Synthetic solver-generated data; PINNeAPPle workflow code Apache-2.0; no external dataset"
    if case_name == "exchanger_cht":
        problem = lpm_problem(
            case_name, dim=3, fields={"temperature_k": "K"}, field_scale=(100.,),
            characteristic_length_m=.1, title="Concentric exchanger: transient conjugate heat transfer",
            domain="industrial_thermal",
            geometry_params={"inner_radius_m": (.008, .012), "wall_thickness_m": (.0015, .0025),
                             "cold_gap_m": (.010, .014), "length_m": (.06, .10)},
            operating_params={"hot_mass_kg_s": (.0025, .0035), "cold_mass_kg_s": (.004, .007),
                              "hot_inlet_k": (318., 330.), "cold_inlet_k": (288., 300.),
                              "wall_conductivity_w_m_k": (12., 20.)},
            reference={"name": "Native OpenFOAM chtMultiRegionFoam (concentric CHT)",
                       "implements": "solver", "provenance": "Actual native regional cell temperatures after coupled CHT; generated inputs and source hashes per design",
                       "licence": licence, "assumptions": ("8 s transient report time fixed across designs",
                          "Low Reynolds, single-phase constant-property synthetic water-like streams",
                          "Coarse faceted O-grid; thermal interface mapping is native; no calibrated plant")},
            tolerance=.05, tolerance_note="Exploratory held-out temperature error target; absolute-temperature metric does not establish heat-duty accuracy",
            equations=("Native transient fluid momentum/energy and solid heat conduction with conjugate temperature coupling",),
        )

        def simulate(spec):
            return _run_exchanger(problem, spec, native_dir)

    elif case_name == "furnace_wall":
        problem = lpm_problem(
            case_name, dim=3, fields={"temperature_k": "K"}, field_scale=(1000.,),
            characteristic_length_m=1., title="Industrial furnace: transient refractory wall conduction",
            domain="industrial_thermal",
            geometry_params={"thickness_m": (.18, .32), "width_m": (.4, .6), "height_m": (.6, .8)},
            operating_params={"conductivity_w_m_k": (1.5, 2.5), "capacity_j_m3_k": (1.6e6, 2.4e6),
                              "hot_bulk_k": (1350., 1550.), "cold_bulk_k": (295., 320.),
                              "hot_film_w_m2_k": (50., 90.), "cold_film_w_m2_k": (8., 20.),
                              "report_time_s": (1800., 7200.)},
            reference={"name": "Native DOLFINx/PETSc 3-D transient homogeneous refractory",
                       "implements": "solver", "provenance": "Actual native Q1 hexahedral temperature DOFs on uniform 28x3x3 mesh at requested final time; 16 backward-Euler steps, saved history and per-design config",
                       "licence": licence, "assumptions": ("Homogeneous refractory material",
                          "Prescribed bulk temperature and Robin film exchange; other sides insulated",
                          "Zero internal source; initial temperature equals cold bulk",
                          "Uniform 28x3x3 hexahedral Q1 reference mesh; 16 backward-Euler steps",
                          "No reacting shaft, radiation or experimental calibration")},
            tolerance=.05, tolerance_note="Exploratory held-out temperature error target; not a process-design tolerance",
            equations=("rho*cp*dT/dt-div(k*grad(T))=0", "n·k*grad(T)+h*T=h*T_bulk"),
        )

        def simulate(spec):
            return _run_wall(problem, spec, native_dir)

    else:
        raise ValueError(f"thermal case must be one of {CASE_NAMES}")
    return problem, simulate
