"""Export native crash trajectories as time-dependent VTK meshes."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .lsdyna import check_trajectory


def export_crash_vtk(time, coordinates, displacement, cells, destination, *,
                     point_fields=None, cell_fields=None):
    """Export every state without decimation; cells use zero-based meshio connectivity.

    point_fields maps names to (T,N,...) arrays; cell_fields maps names to
    lists of (T,E,...) arrays in cell-block order. Supply deletion masks as
    cell fields; no elements are silently removed.
    """
    import meshio
    t = np.asarray(time)
    x = np.asarray(coordinates)
    u = np.asarray(displacement)
    positions = check_trajectory(t, x, u)
    blocks = [(kind, np.asarray(conn)) for kind, conn in cells]
    if not blocks or any(c.ndim != 2 or c.dtype.kind not in "iu" or
                         not c.size or c.min() < 0 or c.max() >= len(x)
                         for _, c in blocks):
        raise ValueError("Invalid connectivity")
    pf = {k: np.asarray(v) for k, v in (point_fields or {}).items()}
    cf = {k: [np.asarray(v) for v in vs] for k, vs in (cell_fields or {}).items()}
    if any(v.shape[:2] != (len(t), len(x)) for v in pf.values()):
        raise ValueError("Invalid point field shape")
    for vs in cf.values():
        if len(vs) != len(blocks) or any(v.shape[:2] != (len(t), len(c))
                                        for v, (_, c) in zip(vs, blocks, strict=True)):
            raise ValueError("Invalid cell field shape")
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    root = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    collection = ET.SubElement(root, "Collection")
    for i, stamp in enumerate(t):
        name = f"state_{i:06d}.vtu"
        data = {k: v[i] for k, v in pf.items()}
        data.update(displacement=u[i], displacement_magnitude=np.linalg.norm(u[i], axis=1))
        meshio.write(dest / name, meshio.Mesh(positions[i], blocks, point_data=data,
                     cell_data={k: [v[i] for v in vs] for k, vs in cf.items()}))
        ET.SubElement(collection, "DataSet", timestep=str(float(stamp)), group="", part="0", file=name)
    ET.ElementTree(root).write(dest / "crash.pvd", encoding="utf-8", xml_declaration=True)
    return dest / "crash.pvd"


def export_d3plot_shells(source: str, destination: str) -> str:
    """Studio-discoverable shell-only d3plot to transient VTK export.

    Reject mixed solid/beam/thick-shell models rather than silently dropping
    them. Triangular shells encoded with repeated final node are preserved.
    """
    from lasso.dyna import ArrayType, D3plot
    arrays = D3plot(source).arrays
    for key in ("element_solid_node_indexes", "element_beam_node_indexes",
                "element_tshell_node_indexes"):
        enum = getattr(ArrayType, key, None)
        if enum is not None and enum in arrays and arrays[enum].size:
            raise ValueError("Mixed topology requires explicit export_crash_vtk mapping")
    conn = np.asarray(arrays[ArrayType.element_shell_node_indexes])
    if conn.ndim != 2 or conn.shape[1] != 4:
        raise ValueError("Expected four-index shell connectivity")
    tri = conn[:, 2] == conn[:, 3]
    blocks = []
    masks = []
    for kind, mask, width in (("triangle", tri, 3), ("quad", ~tri, 4)):
        if mask.any():
            blocks.append((kind, conn[mask, :width]))
            masks.append(mask)
    fields = {}
    alive = getattr(ArrayType, "element_shell_is_alive", None)
    if alive is not None and alive in arrays:
        fields["is_alive"] = [arrays[alive][:, m].astype(np.uint8) for m in masks]
    return str(export_crash_vtk(arrays[ArrayType.global_timesteps],
               arrays[ArrayType.node_coordinates], arrays[ArrayType.node_displacement],
               blocks, destination, cell_fields=fields))
