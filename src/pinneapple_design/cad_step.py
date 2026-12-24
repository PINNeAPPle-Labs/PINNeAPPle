"""Geometric and thermal screening on an imported single-solid STEP."""

import json
import shutil
import subprocess
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from .cad_channel import command


def conduct(root, source, axis="auto", cold=300.0, hot=350.0, conductivity=16.0):
    import cadquery as cq
    import meshio

    from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_file, sha256_json

    root = Path(root)
    source = Path(source)
    if source.suffix.lower() not in (".step", ".stp") or source.stat().st_size > 100_000_000:
        raise ValueError("Expected STEP or STP up to 100 MB")
    with source.open("rb") as f:
        if not f.read(256).lstrip().startswith(b"ISO-10303-21;"):
            raise ValueError("Expected STEP Part 21")
    if axis not in ("auto", "x", "y", "z") or not (
        0 < cold < hot <= 5000 and 0 < conductivity <= 1e5
    ):
        raise ValueError("Invalid thermal conditions or axis")
    root.mkdir(parents=True, exist_ok=False)
    path = root / "part.step"
    shutil.copyfile(source, path)
    spec = dict(
        step=sha256_file(path),
        axis=axis,
        cold_K=cold,
        hot_K=hot,
        k_W_mK=conductivity,
        code=sha256_file(__file__),
    )
    ledger = EvidenceLedger()
    digest = sha256_json(spec)
    report = dict(
        inputs=spec, scope="Single solid, imposed terminal temperatures, other surfaces adiabatic"
    )
    try:
        with ledger.run("mesh", inputs_sha256=digest, tool="Gmsh") as e:
            solids = cq.importers.importStep(str(path)).solids().vals()
            if len(solids) != 1 or not solids[0].isValid():
                raise ValueError(
                    "Expected one valid solid. Assembly contacts require explicit modelling."
                )
            s = solids[0]
            bb = s.BoundingBox()
            span = max(bb.xlen, bb.ylen, bb.zlen)
            with (root / "gmsh.log").open("w") as log:
                subprocess.run(
                    [
                        "gmsh",
                        "part.step",
                        "-3",
                        "-format",
                        "msh2",
                        "-o",
                        "part.msh",
                        "-clmax",
                        str(span / 36),
                        "-setnumber",
                        "Mesh.MinimumCirclePoints",
                        "36",
                        "-algo",
                        "del2d",
                    ],
                    cwd=root,
                    stdout=log,
                    stderr=log,
                    timeout=180,
                    check=True,
                )
                with redirect_stdout(log):
                    mesh = meshio.read(root / "part.msh")
            xyz = mesh.points / 1000
            tet = mesh.get_cells_type("tetra")
            if not 1 <= len(tet) <= 400000:
                raise ValueError("Expected 1..400000 tetrahedra")
            v = xyz[tet]
            det = np.linalg.det(v[:, 1:] - v[:, :1])
            err = float(abs(det.sum() / 6 * 1e9 / s.Volume() - 1))
            e.outputs = report["mesh"] = dict(
                tetrahedra=len(tet), relative_volume_error=err, volume_mm3=s.Volume()
            )
            e.passed = bool(np.all(det > 0) and err < 0.02)
            if not e.passed:
                raise ValueError("Check mesh orientation and volume")
        with ledger.run("thermal", inputs_sha256=digest, tool="CalculiX") as e:
            faces = mesh.get_cells_type("triangle")
            normals = []
            for face in s.Faces():
                if face.geomType() != "PLANE":
                    continue
                normal = np.array(face.normalAt().toTuple())
                if normal[np.argmax(abs(normal))] < 0:
                    normal = -normal
                if not any(abs(np.dot(normal, v)) > 1 - 1.0e-9 for v in normals):
                    normals.append(normal)
            if axis != "auto":
                normals = [np.eye(3)["xyz".index(axis)]]
            for normal in sorted(normals, key=lambda v: -np.ptp(xyz @ v)):
                coord = xyz @ normal
                sets = []
                for x in (coord.min(), coord.max()):
                    mask = np.all(abs(coord[faces] - x) < 1e-8 * span / 1000, axis=1)
                    sets.append(np.unique(faces[mask]))
                if all(len(group) >= 3 for group in sets):
                    break
            else:
                raise ValueError("No opposing planar terminal faces. Supply another axis or model.")
            report["normal"] = normal.tolist()
            lines = ["*HEADING", "Conduction SI", "*NODE"]
            lines.extend(f"{i + 1},{x:.11g},{y:.11g},{z:.11g}" for i, (x, y, z) in enumerate(xyz))
            lines.append("*ELEMENT,TYPE=DC3D4,ELSET=BODY")
            lines.extend(f"{i + 1}," + ",".join(map(str, row + 1)) for i, row in enumerate(tet))
            lines.extend(
                [
                    "*NSET,NSET=NALL,GENERATE",
                    f"1,{len(xyz)},1",
                    "*SOLID SECTION,ELSET=BODY,MATERIAL=MAT",
                    "*MATERIAL,NAME=MAT",
                    "*CONDUCTIVITY",
                    str(conductivity),
                    "*STEP",
                    "*HEAT TRANSFER,STEADY STATE",
                    "1.,1.",
                    "*BOUNDARY",
                ]
            )
            for nodes, temp in zip(sets, [cold, hot], strict=True):
                lines.extend(f"{i + 1},11,11,{temp}" for i in nodes)
            lines += ["*NODE PRINT,NSET=NALL", "NT,RFL", "*END STEP"]
            (root / "heat.inp").write_text("\n".join(lines) + "\n")
            command(root, "ccx", "heat")
            rows = [line.split() for line in (root / "heat.dat").read_text().splitlines()]
            data = [
                (int(row[0]) - 1, float(row[1]))
                for row in rows
                if len(row) == 2 and row[0].isdigit()
            ]
            n = len(xyz)
            if len(data) != 2 * n:
                raise ValueError("Incomplete nodal temperature or reaction flux")

            def ordered(block):
                mapping = dict(block)
                if len(mapping) != n or min(mapping) != 0 or max(mapping) != n - 1:
                    raise ValueError("Duplicate or missing CalculiX node IDs")
                values = np.array([mapping[i] for i in range(n)])
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite CalculiX result")
                return values

            t, r = ordered(data[:n]), ordered(data[n:])
            power = [float(r[idx].sum()) for idx in sets]
            balance = abs(sum(power)) / max(abs(power[1]), 1e-15)
            np.savetxt(
                root / "field.csv",
                np.column_stack([xyz, t, r]),
                delimiter=",",
                header="x_m,y_m,z_m,T_K,reaction_W",
            )
            meshio.write_points_cells(
                root / "thermal.vtu", xyz, [("tetra", tet)], point_data={"T_K": t, "reaction_W": r}
            )
            e.outputs = report["solution"] = dict(
                heat_W=power[1],
                cold_W=power[0],
                energy_error=balance,
                min_K=float(t.min()),
                max_K=float(t.max()),
                terminals=[len(i) for i in sets],
            )
            e.passed = (
                balance < 0.001
                and power[1] > 0
                and t.min() >= cold - 0.01
                and t.max() <= hot + 0.01
            )
    finally:
        report["admitted"] = ledger.admits(["mesh", "thermal"], inputs_sha256=digest)
        (root / "report.json").write_text(json.dumps(report, indent=2))
        (root / "ledger.json").write_text(json.dumps(ledger.to_dict(), indent=2))
    return report
