"""Evidence-bound transfer from a SolidCraft mesh to existing CAE and data APIs."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .solidcraft_recipe import sha256


def load_checked_mesh(evidence_path: Path):
    """Load the immutable, checked volume mesh in metres; reject changed artifacts."""
    evidence_path = Path(evidence_path).resolve()
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    required = ("volume_mesh", "element_quality", "volume_agreement", "mesh_artifact")
    if (evidence.get("status") != "mesh_checked" or evidence.get("geometry_units") != "m"
            or any(evidence.get("checks", {}).get(name) is not True for name in required)):
        raise ValueError("Mesh checks and explicit SI geometry units are required")
    artifact = evidence["artifacts"]["msh"]
    path = (evidence_path.parent / artifact["path"]).resolve()
    if not path.is_relative_to(evidence_path.parent) or path.suffix != ".msh":
        raise ValueError("Invalid mesh artifact path")
    if sha256(path) != artifact["sha256"]:
        raise ValueError("Mesh artifact digest mismatch")
    from pinneapple_data.cae.io import read_meshio

    mesh = read_meshio(path.name, path.read_bytes())
    if mesh.dim != 3 or mesh.n_cells != evidence["n_elements"]:
        raise ValueError("Re-imported mesh differs from the checked volume mesh")
    mesh.source["length_unit"] = "m"
    return mesh


def calculix_model(evidence_path: Path, *, young_pa: float, poisson: float, density_kg_m3: float):
    """Transfer a checked linear tetrahedral mesh to the native CalculiX FEModel.

    No material defaults, boundary conditions, loads or solve are invented.
    The caller must define a Static/Heat step and qualify the native results.
    """
    import numpy as np
    from pinneapple_simulation.external_solvers.calculix.study import FEModel, Material

    if (not all(math.isfinite(v) for v in (young_pa, poisson, density_kg_m3))
            or young_pa <= 0 or density_kg_m3 <= 0 or not -1 < poisson < 0.5):
        raise ValueError("Explicit physically admissible SI isotropic material properties required")
    mesh = load_checked_mesh(evidence_path)
    if not mesh.blocks or any(block.type != "tetra" for block in mesh.blocks):
        raise ValueError("Only linear tetrahedral volume meshes (C3D4) are supported by this bridge")
    conn = np.concatenate([block.conn for block in mesh.blocks], axis=0)
    points = np.asarray(mesh.points, float)
    if not np.isfinite(points).all() or conn.min() < 0 or conn.max() >= len(points):
        raise ValueError("Nonfinite points or invalid mesh connectivity")
    nodes, ids = np.unique(conn, return_inverse=True)
    conn = ids.reshape(conn.shape)
    points = points[nodes]
    tets = points[conn]
    jacobian = np.linalg.det(tets[:, 1:] - tets[:, :1])
    if not np.isfinite(jacobian).all() or np.any(jacobian <= 0):
        raise ValueError("CalculiX transfer requires positively oriented nondegenerate tetrahedra")
    return FEModel(points, conn, "C3D4", Material(E=young_pa, nu=poisson, density=density_kg_m3),
                   title="SolidCraft qualified geometry")


def geometry_bundle(evidence_path: Path, output: Path, *, license: str):
    """Build a geometry-only PhysicsDataBundle and run its actual schema gates.

    This is not a training dataset: it has no validated solver target fields.
    """
    from pinneapple_data.schema import run_gates
    from pinneapple_data.schema.cae import bundle_from_mesh

    mesh = load_checked_mesh(evidence_path)
    # Preserve geometry only: mesh-quality arrays are not supervised physics fields.
    mesh.point_data.clear()
    mesh.cell_data.clear()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    bundle = bundle_from_mesh(
        mesh, source="SolidCraft CAD via qualified PINNeAPPle mesh", license=license,
        title="SolidCraft geometry (no physics labels)", kind="dataset",
        inputs=[str(Path(evidence_path).resolve())],
        geometry_units="m", notes="Geometry only. No solver execution, physical validation, or labels.")
    required = ("integrity", "units", "location", "provenance")
    # A structured-grid frame gate is explicitly not applicable to an unstructured mesh.
    report = run_gates(bundle, gates=(*required, "frame"))
    (output / "gates.txt").write_text(report.summary(), encoding="utf-8")
    if any(report.get(name) is None or report.get(name).passed is not True for name in required):
        raise RuntimeError("Geometry bundle gates did not all pass; see gates.txt")
    report.apply(bundle)
    bundle.save(output)
    return bundle, report
