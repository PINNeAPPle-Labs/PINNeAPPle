"""Read ZOZO PPF contact frames without importing its GPU runtime."""

from collections.abc import Sequence
from numbers import Integral
from typing import Protocol

import numpy as np

from ..cae.model import CellBlock, Mesh
from .bundle import PhysicsDataBundle
from .cae import bundle_from_mesh


class VertexReader(Protocol):
    def vertex(self, n: int) -> tuple[np.ndarray, int] | None: ...


def bundle_from_ppf(
    reader: VertexReader,
    frame: int,
    reference: Mesh,
    *,
    vertex_ids: Sequence[int] | np.ndarray,
    length_unit: str,
    license: str,
    inputs: Sequence[str] = (),
) -> PhysicsDataBundle:
    """Read session.get in solver order and return displacement on one reference mesh.

    vertex_ids[i] is the session vertex corresponding to reference node i.
    Supply both coordinates in the same unit and world frame. Static colliders
    omitted from the solver buffer must also be excluded from this mapping.
    """
    if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0:
        raise ValueError("Expected a nonnegative frame index")
    if length_unit not in ("m", "cm", "mm"):
        raise ValueError("Declare length_unit as m, cm or mm")
    points = np.asarray(reference.points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all()):
        raise ValueError("Expected finite (N, 3) reference points")
    ids = np.asarray(vertex_ids)
    if (ids.shape != (len(points),) or ids.dtype.kind not in "iu"
            or ids.min() < 0 or len(np.unique(ids)) != len(ids)):
        raise ValueError("Expected one distinct nonnegative vertex index per node")
    if reference.poly is not None or not reference.blocks:
        raise ValueError("Provide finite element connectivity")
    blocks = []
    for block in reference.blocks:
        width = {"line": 2, "triangle": 3, "tetra": 4}.get(block.type)
        conn = np.asarray(block.conn)
        if (width is None or conn.ndim != 2 or conn.shape[1] != width
                or not len(conn) or conn.dtype.kind not in "iu"
                or conn.min() < 0 or conn.max() >= len(points)
                or np.any(np.diff(np.sort(conn, axis=1), axis=1) == 0)):
            raise ValueError("Invalid line, triangle or tetra connectivity")
        blocks.append(CellBlock(type=block.type, conn=conn.copy()))

    result = reader.vertex(int(frame))
    if result is None:
        raise FileNotFoundError(f"PPF frame {frame} unavailable")
    vertices, actual = result
    vertices = np.asarray(vertices)
    if (actual != frame or vertices.ndim != 2 or vertices.shape[1] != 3
            or vertices.dtype.kind not in "fiu" or ids.max() >= len(vertices)):
        raise ValueError("Unexpected PPF frame or vertex buffer")
    displacement = vertices[ids] - points
    if not np.isfinite(displacement).all():
        raise ValueError("Nonfinite PPF displacement")
    mesh = Mesh(
        points=points.copy(), blocks=blocks, point_data={"DISP": displacement},
        units={"DISP": length_unit},
        source={"format": "ppf-contact-solver", "frame": int(frame),
                "components": {"DISP": ["x", "y", "z"]}},
    )
    return bundle_from_mesh(
        mesh, source="ppf-contact-solver", license=license, inputs=inputs,
        title=f"PPF contact frame {frame}", geometry_units=length_unit,
        url="https://github.com/st-tech/ppf-contact-solver",
        notes="Nodal displacement from supplied reference positions in world coordinates.",
    )
