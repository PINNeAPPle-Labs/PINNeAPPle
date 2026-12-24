"""Native civilian hydrostatic plating-panel reference for LPM campaigns."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from pinneapple_simulation.naval.hull_panel import (
    HullPanel,
    hull_panel_lpm_problem,
    solve_hull_panel,
)

CASE_NAMES = ("civil_hull_panel",)
CELLS = (12, 8, 2)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(case_name, native_dir):
    """Use the existing declared family and preserve each actual native run."""
    if case_name not in CASE_NAMES:
        raise KeyError(case_name)
    problem = hull_panel_lpm_problem(backend="calculix")
    native_dir = Path(native_dir)

    def solve_case(spec):
        import pinneapple as pp

        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("invalid native case label")
        out = native_dir / spec.label
        out.mkdir(parents=True, exist_ok=False)
        panel = HullPanel(**spec.geometry, **spec.operating, cells=CELLS)
        result = solve_hull_panel(panel, backend="calculix", native_workdir=out / "ccx")
        if not result.summary["small_deflection_indicator"]:
            raise ValueError(
                "linear panel reference outside declared small-deflection range"
            )
        # Same native geometry-to-case protocol as hull_panel_lpm_case,
        # using this already solved result (no duplicate simulation).
        q = result.mesh.boundary_faces()
        p = result.mesh.nodes[q]
        points = p.mean(axis=1)
        normals = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        target = np.column_stack((result.displacement_m, result.von_mises_pa))
        result.save(out / "panel")
        archive = out / "lpm_fields.npz"
        np.savez_compressed(
            archive,
            points_m=points,
            normals=normals,
            query_m=result.mesh.nodes,
            query_node_ids=np.arange(1, len(result.mesh.nodes) + 1),
            target=target,
            field_names=np.asarray(problem.field_names),
        )
        manifest = result.provenance["native_manifest"]
        provenance = {
            "solver": "CalculiX",
            "version": manifest["solver_version"],
            "solver_version": manifest["solver_version"],
            "backend": manifest["backend"],
            "scope": result.summary["scope"],
            "design": spec.as_dict(),
            "units": "SI",
            "status": manifest["status"],
            "mesh": {"cells": CELLS},
            "native_input_sha256": {
                "ccx/" + k: v for k, v in manifest["input_sha256"].items()
            },
            "native_output_sha256": {
                "ccx/" + k: v for k, v in manifest["artifact_sha256"].items()
            },
            "native_manifest": "ccx/run.json",
            "native_manifest_sha256": _sha(out / "ccx/run.json"),
            "lpm_fields": "lpm_fields.npz",
            "lpm_fields_sha256": _sha(archive),
            "physical_evidence": result.summary,
            "query_source": "actual undeformed matched native node IDs; no interpolation",
        }
        provenance["file_sha256"] = {
            str(p.relative_to(out)): _sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        }
        (out / "provenance.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False) + "\n"
        )
        return pp.lpm.case(
            spec, points=points, normals=normals, query=result.mesh.nodes, target=target
        )

    return problem, solve_case
