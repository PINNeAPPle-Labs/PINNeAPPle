"""Cell geometry from static planar polyhedra in native OpenFOAM face order.

Unlike equal face-vertex/box bounding estimators, an oriented tetrahedral
integral produces the volume-weighted centroid of a planar-faced polyhedron.
Reject warped, open or degenerate cells. Supports native ASCII and the
existing little-endian 32/64-bit binary mesh primitives.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import binary_reader as reader


def _read(path):
    data = path.read_bytes()
    hdr = reader.read_header(data)
    if hdr.fmt == "binary":
        if not re.search(rb'arch\s+"LSB;label=32;scalar=64"\s*;', data[:hdr.body_start]):
            raise ValueError(f"{path.name}: unsupported binary mesh architecture")
        return data, hdr, None
    if hdr.fmt != "ascii":
        raise ValueError(f"{path.name}: unsupported mesh format")
    raw = re.sub(rb"/\*.*?\*/|//[^\n]*", b"", data, flags=re.S)
    hdr = reader.read_header(raw)
    body = re.fullmatch(rb"\s*(\d+)\s*\((.*)\)\s*;?\s*", raw[hdr.body_start:], re.S)
    if body is None:
        raise ValueError(f"{path.name}: malformed ASCII mesh list")
    return raw, hdr, (int(body.group(1)), body.group(2))


def _labels(path):
    data, _, body = _read(path)
    if body is None:
        return reader.read_label_list(data, str(path))
    count, raw = body
    tokens = raw.split()
    if len(tokens) != count:
        raise ValueError("incorrect mesh label count")
    return np.asarray([int(x) for x in tokens], dtype=np.int64)


def _points(path):
    data, _, body = _read(path)
    if body is None:
        return reader.read_vector_field_points(data, str(path))
    count, raw = body
    vectors = list(re.finditer(rb"\(([^()]*)\)", raw))
    if len(vectors) != count or re.sub(rb"\(([^()]*)\)", b"", raw).strip():
        raise ValueError("malformed point list")
    return np.asarray([[float(x) for x in m.group(1).split()] for m in vectors])


def _faces(path):
    data, hdr, body = _read(path)
    if body is None:
        if hdr.klass != "faceCompactList":
            raise ValueError("unsupported binary face list type")
        return reader.read_face_compact_list(data, str(path))
    count, raw = body
    faces = list(re.finditer(rb"(\d+)\s*\(([^()]*)\)", raw))
    if len(faces) != count or re.sub(rb"(\d+)\s*\(([^()]*)\)", b"", raw).strip():
        raise ValueError("malformed face list")
    indices = []
    offsets = [0]
    for face in faces:
        labels = [int(x) for x in face.group(2).split()]
        if len(labels) != int(face.group(1)):
            raise ValueError("malformed face size")
        indices.extend(labels)
        offsets.append(len(indices))
    return np.asarray(offsets, dtype=np.int64), np.asarray(indices, dtype=np.int64)


def planar_cell_geometry(mesh: Path, expected_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Return actual-order geometric centres and volumes, for planar faces.

    Each oriented polygon is triangulated around its vertex mean, then its
    owner/neighbour receives signed volumes/moments with opposite winding.
    A per-cell reference keeps integration numerically stable at offsets.
    No axis-aligned box or approximate vertex-centroid substitution.
    """
    pts = _points(mesh / "points")
    offsets, indices = _faces(mesh / "faces")
    owner, nei = _labels(mesh / "owner"), _labels(mesh / "neighbour")
    n = expected_cells
    if (pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all() or
        len(offsets) != len(owner) + 1 or len(nei) > len(owner) or
        not len(owner) or offsets[0] != 0 or offsets[-1] != len(indices) or
        np.any(np.diff(offsets) < 3) or np.any(indices < 0) or np.any(indices >= len(pts)) or
        np.any(owner < 0) or np.any(owner >= n) or np.any(nei < 0) or np.any(nei >= n) or
        np.any(owner[:len(nei)] == nei)):
        raise ValueError("malformed mesh connectivity or point coordinates")

    # Triangulate each face around its arithmetic vertex mean. Orient
    # triangles as native owner face winding; neighbour reverses sign.
    counts = np.diff(offsets)
    fids = np.repeat(np.arange(len(owner)), counts)
    vertices = pts[indices]
    centre_face = np.add.reduceat(vertices, offsets[:-1], axis=0) / counts[:, None]
    next_idx = np.arange(len(indices)) + 1
    next_idx[offsets[1:] - 1] = offsets[:-1]
    v0 = centre_face[fids]
    v1, v2 = vertices, vertices[next_idx]
    triangle_areas = np.cross(v1 - v0, v2 - v0) / 2
    area_vectors = np.add.reduceat(triangle_areas, offsets[:-1], axis=0)
    areas = np.linalg.norm(area_vectors, axis=1)
    face_size = np.maximum.reduceat(np.linalg.norm(v1 - v0, axis=1), offsets[:-1])
    if np.any(face_size <= 0) or np.any(areas <= 1e-14 * face_size**2):
        raise ValueError("degenerate face")
    normals = area_vectors / areas[:, None]
    distance = np.abs(np.einsum("ij,ij->i", v1 - v0, normals[fids]))
    if np.any(distance > 1e-8 * face_size[fids]):
        raise ValueError("warped native mesh face: exact planar centroid not supported")

    # Reference point per cell, area closure and characteristic surface.
    ref = np.zeros((n, 3))
    c_count = np.zeros(n)
    net_area = np.zeros((n, 3))
    sum_area = np.zeros(n)
    np.add.at(ref, owner, centre_face)
    np.add.at(ref, nei, centre_face[:len(nei)])
    np.add.at(c_count, owner, 1)
    np.add.at(c_count, nei, 1)
    np.add.at(net_area, owner, area_vectors)
    np.add.at(net_area, nei, -area_vectors[:len(nei)])
    np.add.at(sum_area, owner, areas)
    np.add.at(sum_area, nei, areas[:len(nei)])
    if np.any(c_count < 4) or np.any(np.linalg.norm(net_area, axis=1) > 1e-8 * sum_area):
        raise ValueError("open or degenerate cells in native mesh")
    ref /= c_count[:, None]

    volumes = np.zeros(n)
    moments = np.zeros((n, 3))
    for cells, length, sign in ((owner[fids], len(fids), 1),
                                (nei[fids[fids < len(nei)]], int(offsets[len(nei)]), -1)):
        if not length:
            continue
        r = ref[cells]
        a, b, c = v0[:length] - r, v1[:length] - r, v2[:length] - r
        vol = sign * np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
        np.add.at(volumes, cells, vol)
        np.add.at(moments, cells, vol[:, None] * (a + b + c) / 4)
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError("nonpositive or invalid signed native cell volumes")
    centres = ref + moments / volumes[:, None]
    if not np.isfinite(centres).all():
        raise ValueError("nonfinite native cell centres")
    return centres, volumes
