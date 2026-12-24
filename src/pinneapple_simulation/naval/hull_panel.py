"""Civilian ship side-shell panel structural FEA under hydrostatic service load.

Models one rectangular steel plating bay between idealized simply supported
frames/stiffeners, not a full hull, impact, collapse, fatigue, or class survey.
The interchangeable PINNeAPPle SolidFEM and native CalculiX paths share the
same actual hexahedral geometry, supports and consistently integrated loads.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from pinneapple_simulation.numerical_solvers.solid_fem import HexMesh, SolidFEM, box_mesh, von_mises


@dataclass(frozen=True)
class HullPanel:
    """Submerged rectangular plating bay in SI: x horizontal, y up, z normal.

    Depth is measured at the top edge. Water pressure pushes the outer +z
    face inward. All four edges restrain normal displacement, with two
    mid-surface in-plane anchors only to remove rigid-body motions.
    """

    length_m: float = 1.2
    height_m: float = 0.6
    thickness_m: float = 0.02
    depth_top_m: float = 2.0
    water_density_kg_m3: float = 1025.0
    gravity_m_s2: float = 9.80665
    young_modulus_pa: float = 210e9
    poisson: float = 0.3
    cells: tuple[int, int, int] = (12, 8, 2)

    def __post_init__(self):
        lengths = (
            self.length_m,
            self.height_m,
            self.thickness_m,
            self.water_density_kg_m3,
            self.gravity_m_s2,
            self.young_modulus_pa,
        )
        if not all(math.isfinite(v) and v > 0 for v in lengths):
            raise ValueError(
                "dimensions, density, gravity and Young's modulus must be positive finite"
            )
        if not math.isfinite(self.depth_top_m) or self.depth_top_m < 0:
            raise ValueError("panel top must be submerged or at the waterline")
        if not math.isfinite(self.poisson) or not -1 < self.poisson < 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5)")
        if len(self.cells) != 3 or any(type(v) is not int or v < 2 or v % 2 for v in self.cells):
            raise ValueError("use even cell counts >=2 to retain centre and anchor nodes")
        if math.prod(self.cells) > 6000:
            raise ValueError("panel mesh exceeds the demonstrated local solve budget")
        if self.thickness_m >= min(self.length_m, self.height_m):
            raise ValueError("plate thickness must be smaller than both spans")

    def pressure_pa(self, y):
        """Unflooded interior approximation, gauge pressure at active outer face."""
        return (
            self.water_density_kg_m3
            * self.gravity_m_s2
            * (self.depth_top_m + self.height_m / 2 - np.asarray(y))
        )


@dataclass
class HullPanelResult:
    mesh: HexMesh
    displacement_m: np.ndarray
    stress_pa: np.ndarray
    von_mises_pa: np.ndarray
    nodal_force_n: np.ndarray
    support_reaction_n: np.ndarray
    support_mask: np.ndarray
    summary: dict
    provenance: dict

    def to_upd(self):
        from pinneapple_data.physical_sample import PhysicalSample

        return PhysicalSample(
            state={
                "displacement": self.displacement_m.copy(),
                "stress": self.stress_pa.copy(),
                "von_mises": self.von_mises_pa.copy(),
                "applied_force": self.nodal_force_n.copy(),
                "support_reaction": self.support_reaction_n.copy(),
            },
            geometry=self.mesh,
            domain={"type": "mesh", "location": "node", "n_nodes": len(self.mesh.nodes)},
            schema={
                "units": {
                    "displacement": "m",
                    "stress": "Pa",
                    "von_mises": "Pa",
                    "applied_force": "N",
                    "support_reaction": "N",
                },
                "stress_components": ("xx", "yy", "zz", "xy", "yz", "zx"),
            },
            provenance=self.provenance,
        )

    def save(self, directory: str | Path):
        """Retain normalized field data and JSON evidence in a NEW directory."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        data = root / "fields.npz"
        np.savez_compressed(
            data,
            coordinates_m=self.mesh.nodes,
            elements=self.mesh.elements,
            displacement_m=self.displacement_m,
            stress_pa=self.stress_pa,
            von_mises_pa=self.von_mises_pa,
            nodal_force_n=self.nodal_force_n,
            support_reaction_n=self.support_reaction_n,
            support_mask=self.support_mask,
        )
        metadata = root / "evidence.json"
        md = {
            "summary": self.summary,
            "provenance": self.provenance,
            "array_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            "fields": {
                "coordinates_m": "m",
                "elements": "zero_based_C3D8_connectivity",
                "displacement_m": "m",
                "stress_pa": "Pa: xx yy zz xy yz zx",
                "von_mises_pa": "Pa",
                "nodal_force_n": "N",
                "support_reaction_n": "N",
                "support_mask": "constrained_nodal_dof",
            },
        }
        metadata.write_text(json.dumps(md, indent=2, sort_keys=True) + "\n")
        return {"fields": data, "evidence": metadata}


def navier_centre_deflection(panel: HullPanel, odd_terms: int = 61) -> float:
    """Independent linear Kirchhoff-Love simply-supported plate centre result.

    Hydrostatic pressure is affine over y: its mean uniform component
    contributes at the centre while its antisymmetric component vanishes
    there by symmetry. This is thin-plate theory, not exact 3-D elasticity.
    """
    if type(odd_terms) is not int or not 1 <= odd_terms <= 400:
        raise ValueError("odd_terms must be a positive bounded integer")
    a, b, t = panel.length_m, panel.height_m, panel.thickness_m
    rigidity = panel.young_modulus_pa * t**3 / (12 * (1 - panel.poisson**2))
    m, n = np.meshgrid(
        np.arange(1, 2 * odd_terms, 2, dtype=float),
        np.arange(1, 2 * odd_terms, 2, dtype=float),
        indexing="ij",
    )
    terms = (
        np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2) / (m * n * ((m / a) ** 2 + (n / b) ** 2) ** 2)
    )
    return float(16 * panel.pressure_pa(0.0) / (math.pi**6 * rigidity) * terms.sum())


def _setup(panel):
    mesh = box_mesh(panel.length_m, panel.height_m, panel.thickness_m, *panel.cells)
    # Q1 surface integration at 2x2 Gauss points. Hydrostatic pressure
    # varies with y, so sharing total force equally over nodes is incorrect.
    quads = mesh.boundary_faces()
    q = quads[
        np.all(
            np.isclose(
                mesh.nodes[quads, 2], panel.thickness_m / 2, rtol=0, atol=1e-10 * panel.thickness_m
            ),
            axis=1,
        )
    ]
    force = np.zeros((len(mesh.nodes), 3))
    if not len(q):
        raise ValueError("outer face missing")
    coords = mesh.nodes[q]
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    for u in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        for v in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            N = (1 + signs[:, 0] * u) * (1 + signs[:, 1] * v) / 4
            du = signs[:, 0] * (1 + signs[:, 1] * v) / 4
            dv = signs[:, 1] * (1 + signs[:, 0] * u) / 4
            pt = np.einsum("a,fai->fi", N, coords)
            d1 = np.einsum("a,fai->fi", du, coords)
            d2 = np.einsum("a,fai->fi", dv, coords)
            jac = np.linalg.norm(np.cross(d1, d2), axis=1)
            load = -panel.pressure_pa(pt[:, 1]) * jac
            np.add.at(force[:, 2], q, load[:, None] * N[None, :])
    a, b = panel.length_m, panel.height_m
    expected_fz = -float(panel.pressure_pa(0)) * a * b
    expected_mx = panel.water_density_kg_m3 * panel.gravity_m_s2 * a * b**3 / 12
    if not np.isclose(force[:, 2].sum(), expected_fz, rtol=1e-12, atol=0):
        raise ValueError("inconsistent integrated pressure force")
    if not np.isclose(np.dot(mesh.nodes[:, 1], force[:, 2]), expected_mx, rtol=1e-11, atol=0):
        raise ValueError("inconsistent hydrostatic load moment")
    tol = min(a, b, panel.thickness_m) * 1e-8
    x, y, z = mesh.nodes.T
    edge = np.flatnonzero(
        np.isclose(x, 0, atol=tol, rtol=0)
        | np.isclose(x, a, atol=tol, rtol=0)
        | np.isclose(np.abs(y), b / 2, atol=tol, rtol=0)
    )

    def find(point):
        ids = np.flatnonzero(np.all(np.isclose(mesh.nodes, point, atol=tol, rtol=0), axis=1))
        if len(ids) != 1:
            raise ValueError("missing unique centre/anchor node")
        return int(ids[0])

    anchor_a = find((0, -b / 2, 0))
    anchor_b = find((a, -b / 2, 0))
    center = find((a / 2, 0, 0))
    support = np.zeros_like(force, dtype=bool)
    support[edge, 2] = True
    support[anchor_a, :2] = True
    support[anchor_b, 1] = True
    return mesh, force, support, center


def _solid(panel, mesh, loads, support):
    model = SolidFEM(mesh, E=panel.young_modulus_pa, nu=panel.poisson, incompatible=True)
    for d in range(3):
        model.fix(np.flatnonzero(support[:, d]), (d,))
    for i in np.flatnonzero(np.any(loads != 0, axis=1)):
        model.load_nodes([i], loads[i])
    result = model.solve()
    return (
        result.u,
        result.stress,
        np.where(support, result.reactions, 0),
        {
            "solver": "PINNeAPPle SolidFEM",
            "element": "C3D8I",
            "native_external": False,
            "stress_recovery": "element Gauss-point extrapolated and nodally averaged",
        },
    )


def _ccx_run(panel, mesh, loads, support, workdir, timeout_s):
    from pinneapple_simulation.external_solvers.calculix.native import run_study
    from pinneapple_simulation.external_solvers.calculix.study import FEModel, Material, Static

    model = FEModel.from_hexmesh(mesh, element="C3D8I")
    model.material = Material("panel", panel.young_modulus_pa, panel.poisson)
    model.title = "civil ship hydrostatic plating bay"
    fix = [(np.flatnonzero(support[:, d]), (d + 1,)) for d in range(3)]
    load = [([int(i)], tuple(loads[i])) for i in np.flatnonzero(np.any(loads != 0, axis=1))]
    result = run_study(model, Static(fix=fix, loads=load), workdir, units="SI", timeout=timeout_s)
    ids = np.arange(1, len(mesh.nodes) + 1, dtype=int)
    actual = result.frd.node_ids
    if len(actual) != len(ids) or set(actual) != set(ids):
        raise ValueError("native node ID set differs from panel mesh")
    lookup = {int(v): i for i, v in enumerate(actual)}
    if not np.allclose(
        result.frd.coordinates[[lookup[i] for i in ids]], mesh.nodes, rtol=1e-5, atol=1e-8
    ):
        raise ValueError("native node coordinates differ from panel mesh")
    disp = result.field("DISP")
    stress = result.field("STRESS")
    force = result.field("FORC")

    def ordered(f, names):
        if any(n not in f.components for n in names):
            raise ValueError(f"{f.name} lacks required components {names}; received {f.components}")
        return f.aligned(ids)[:, [f.components.index(n) for n in names]]

    u = ordered(disp, ("D1", "D2", "D3"))
    s = ordered(stress, ("SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"))
    native_force = ordered(force, ("F1", "F2", "F3"))
    # FORC represents the internal nodal force: at constrained DOFs the
    # net support reaction excludes imposed surface-traction nodal loads.
    reaction = np.where(support, native_force - loads, 0)
    return (
        u,
        s,
        reaction,
        {
            "solver": "CalculiX",
            "element": "C3D8I",
            "native_external": True,
            "stress_recovery": "native FRD nodal extrapolated/averaged",
            "native_manifest": result.manifest,
        },
    )


def solve_hull_panel(
    panel: HullPanel,
    *,
    backend: Literal["solidfem", "calculix"] = "solidfem",
    native_workdir: str | Path | None = None,
    timeout_s: float = 120,
) -> HullPanelResult:
    """Solve one civilian service-load panel; no implicit solver substitution."""
    if backend not in {"solidfem", "calculix"}:
        raise ValueError("choose explicit SolidFEM or CalculiX backend")
    if native_workdir is not None and backend != "calculix":
        raise ValueError("native_workdir only applies to CalculiX")
    mesh, loads, support, center = _setup(panel)
    if backend == "solidfem":
        u, s, reaction, provenance = _solid(panel, mesh, loads, support)
    elif native_workdir is not None:
        u, s, reaction, provenance = _ccx_run(
            panel, mesh, loads, support, native_workdir, timeout_s
        )
    else:
        with tempfile.TemporaryDirectory(prefix="pinneapple-hull-panel-") as tmp:
            u, s, reaction, provenance = _ccx_run(
                panel, mesh, loads, support, Path(tmp) / "run", timeout_s
            )
    if not all(np.isfinite(v).all() for v in (u, s, reaction)):
        raise ValueError("nonfinite structural result")
    net = loads.sum(0) + reaction.sum(0)
    equilibrium = float(np.linalg.norm(net) / np.linalg.norm(loads.sum(0)))
    if equilibrium > 2e-4:
        raise ValueError(f"panel force equilibrium not satisfied: {equilibrium}")
    vm = von_mises(s)
    center_w = float(-u[center, 2])
    thinness = panel.thickness_m / min(panel.length_m, panel.height_m)
    geometric_ratio = float(np.max(np.linalg.norm(u, axis=1)) / panel.thickness_m)
    analytic = (
        navier_centre_deflection(panel) if thinness <= 0.05 and geometric_ratio < 0.1 else None
    )
    summary = {
        "center_normal_deflection_m": center_w,
        "navier_thin_plate_deflection_m": analytic,
        "relative_center_error_vs_thin_plate": abs(center_w - analytic) / analytic
        if analytic
        else None,
        "thin_plate_reference_scope": "Navier, centre, small-deflection Kirchhoff-Love approximation",
        "force_equilibrium_relative": equilibrium,
        "total_pressure_force_n": loads.sum(0).tolist(),
        "total_support_reaction_n": reaction.sum(0).tolist(),
        "pressure_top_pa": float(panel.pressure_pa(panel.height_m / 2)),
        "pressure_bottom_pa": float(panel.pressure_pa(-panel.height_m / 2)),
        "max_nodal_von_mises_pa": float(vm.max()),
        "max_displacement_over_thickness": geometric_ratio,
        "small_deflection_indicator": geometric_ratio < 0.1,
        "scope": "one simply-supported rectangular plating bay, linear isotropic elasticity",
        "qualification": "not_qualified",
    }
    provenance.update(
        input=asdict(panel),
        case="civil_hull_panel_hydrostatic_service",
        source_mesh="structured hexahedral panel",
        pressure_basis="affine hydrostatic gauge pressure, consistent 2x2 Gauss traction",
        si_units=True,
        scientifically_validated=False,
    )
    return HullPanelResult(mesh, u, s, vm, loads, reaction, support, summary, provenance)


def compare_hull_panel(panel: HullPanel, *, native_workdir: str | Path | None = None):
    """Run both independent implementations on identical nodes and forces."""
    internal = solve_hull_panel(panel)
    ccx = solve_hull_panel(panel, backend="calculix", native_workdir=native_workdir)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    return {
        "solidfem": internal,
        "calculix": ccx,
        "comparison": {
            "displacement_relative_l2": rel(internal.displacement_m, ccx.displacement_m),
            "nodal_stress_relative_l2": rel(internal.stress_pa, ccx.stress_pa),
            "center_relative_difference": abs(
                internal.summary["center_normal_deflection_m"]
                - ccx.summary["center_normal_deflection_m"]
            )
            / ccx.summary["center_normal_deflection_m"],
            "identical_nodal_loads": bool(
                np.array_equal(internal.nodal_force_n, ccx.nodal_force_n)
            ),
            "qualification": "not_qualified",
        },
    }


def hull_panel_lpm_problem(*, backend: Literal["solidfem", "calculix"] = "solidfem"):
    """Define a narrow declared civilian plating family for native LPM data."""

    import pinneapple as pp

    if backend not in {"solidfem", "calculix"}:
        raise ValueError("invalid panel backend")
    return pp.lpm.problem(
        "civil_hull_panel",
        dim=3,
        fields={"ux": "m", "uy": "m", "uz": "m", "von_mises": "Pa"},
        geometry_params={
            "length_m": (1.0, 1.3),
            "height_m": (0.5, 0.7),
            "thickness_m": (0.02, 0.028),
        },
        operating_params={
            "depth_top_m": (1.0, 3.0),
            "water_density_kg_m3": (1000.0, 1030.0),
            "young_modulus_pa": (190e9, 210e9),
            "poisson": (0.28, 0.32),
        },
        field_scale=(1e-5, 1e-5, 3e-4, 1e7),
        characteristic_length_m=1.3,
        reference={
            "name": f"{backend} C3D8I linear elastic FEA",
            "implements": "solver",
            "provenance": "PINNeAPPle civil hull panel, parameterized hydrostatic service load",
            "licence": "Apache-2.0",
            "assumptions": [
                "simply supported rectangular plating bay",
                "small displacement, linear isotropic elasticity",
                "hydrostatic gauge pressure",
                "numerical reference, not class certification or field data",
            ],
        },
        title="Civil ship hydrostatic plating panel",
        domain="structural mechanics",
    )


def hull_panel_lpm_case(
    spec, *, cells=(12, 8, 2), backend: Literal["solidfem", "calculix"] = "solidfem"
):
    """Native pp.lpm.case callback: surface face centroids, normals, nodal targets.

    The geometry cloud is actual solved geometry. Query points are nodal
    coordinates; no remeshing/interpolation or invented labels. Mesh counts
    remain fixed across generated cases so arrays have consistent shapes.
    """
    import pinneapple as pp

    problem = hull_panel_lpm_problem(backend=backend)
    problem.validate_parameters(spec)
    panel = HullPanel(**spec.geometry, **spec.operating, cells=cells)
    result = solve_hull_panel(panel, backend=backend)
    if not result.summary["small_deflection_indicator"]:
        raise ValueError("linear panel reference left the declared small-deflection range")
    q = result.mesh.boundary_faces()
    p = result.mesh.nodes[q]
    points = p.mean(axis=1)
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    target = np.column_stack((result.displacement_m, result.von_mises_pa))
    return pp.lpm.case(spec, points=points, normals=normals, query=result.mesh.nodes, target=target)
