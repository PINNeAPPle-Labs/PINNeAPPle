"""A 3D scene for any geometry: surfaces with materials and per-vertex fields, streamlines, slice planes.

Build it from an STL/OBJ file, a ``pinneapple_data.cae`` mesh (any CFD/FEA result), plain arrays or an existing list of
parts, map a field onto it (CFD faces, FEA nodes, sensor points), then export it (glTF with the fields as vertex
attributes, OpenUSD, STL), render it in Blender (:mod:`.blender`) or open it in the browser (:mod:`.web`).

    from pinneapple_tools.visualization.studio import Scene
    sc = Scene.from_file("part.stl")
    sc.map_field("cp", points, cp)              # nearest-neighbour inverse-distance mapping onto the vertices
    sc.save("part.glb")                          # .glb / .usda / .stl

Coordinates are engineering axes with z up (metres or the model's unit). ``axes="aircraft"`` keeps the convention of
``pinneapple_design.aero`` (x aft, y right, z up) for its viewers.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# sRGB colours (converted to linear on export), PBR parameters
MATERIALS: Dict[str, Dict[str, Any]] = {
    "paint": {"color": [0.93, 0.94, 0.95], "metallic": 0.0, "roughness": 0.28, "clearcoat": 1.0},
    "metal": {"color": [0.72, 0.74, 0.77], "metallic": 0.85, "roughness": 0.32},
    "aluminium": {"color": [0.80, 0.81, 0.83], "metallic": 1.0, "roughness": 0.3},
    "copper": {"color": [0.85, 0.50, 0.32], "metallic": 1.0, "roughness": 0.3},
    "steel": {"color": [0.60, 0.61, 0.63], "metallic": 1.0, "roughness": 0.4},
    "plastic": {"color": [0.15, 0.17, 0.2], "metallic": 0.0, "roughness": 0.55},
    "pcb": {"color": [0.05, 0.32, 0.16], "metallic": 0.0, "roughness": 0.5},
    "concrete": {"color": [0.62, 0.62, 0.60], "metallic": 0.0, "roughness": 0.9, "shader": "concrete"},
    "glass": {"color": [0.02, 0.035, 0.05], "metallic": 0.0, "roughness": 0.02, "clearcoat": 1.0},
    "grey": {"color": [0.62, 0.65, 0.69], "metallic": 0.0, "roughness": 0.6},
    # industrial plant (see .pbr: "shader" is the procedural recipe Blender runs at render time; the numbers are
    # what glTF, USD and the browser viewer get, so an entry renders better and exports the same)
    "brushed_steel": {"color": [0.72, 0.73, 0.74], "metallic": 1.0, "roughness": 0.22,
                      "shader": "brushed_metal"},
    "stainless_steel": {"color": [0.80, 0.82, 0.84], "metallic": 1.0, "roughness": 0.08, "clearcoat": 0.2,
                        "shader": "brushed_metal", "streak": 140.0},
    "galvanized_steel": {"color": [0.62, 0.64, 0.64], "metallic": 0.85, "roughness": 0.42,
                         "shader": "galvanized"},
    "cast_iron": {"color": [0.20, 0.20, 0.21], "metallic": 0.75, "roughness": 0.62, "shader": "cast_metal"},
    "painted_steel": {"color": [0.06, 0.22, 0.55], "metallic": 0.10, "roughness": 0.55,
                      "shader": "painted_metal", "wear": 0.14},
    "oxidized_steel": {"color": [0.42, 0.43, 0.44], "metallic": 0.90, "roughness": 0.45,
                       "rust_color": [0.34, 0.17, 0.08], "shader": "oxidized_metal"},
    "rubber": {"color": [0.05, 0.05, 0.055], "metallic": 0.0, "roughness": 0.85, "shader": "rubber"},
    "industrial_glass": {"color": [0.02, 0.035, 0.05], "metallic": 0.0, "roughness": 0.03, "transmission": 0.9,
                         "clearcoat": 1.0},
    # a part with a manufacturing history (see .manufacture): the same body, two kinds of skin
    "as_cast": {"color": [0.26, 0.26, 0.27], "metallic": 0.35, "roughness": 0.72, "shader": "as_cast"},
    "machined": {"color": [0.78, 0.79, 0.80], "metallic": 1.0, "roughness": 0.16, "shader": "machined"},
    "heat_tint": {"color": [0.70, 0.71, 0.72], "metallic": 1.0, "roughness": 0.40, "shader": "heat_tint"},
    "bore": {"color": [0.015, 0.015, 0.017], "metallic": 0.0, "roughness": 0.92},
    "raw_weld": {"color": [0.55, 0.56, 0.57], "metallic": 1.0, "roughness": 0.45, "shader": "cast_metal"},
    # spacecraft and lunar surface (vehicle CAD, lunar presets)
    "white_paint": {"color": [0.88, 0.88, 0.86], "metallic": 0.0, "roughness": 0.45},
    "anodized_black": {"color": [0.06, 0.06, 0.065], "metallic": 0.6, "roughness": 0.45},
    "wheel_metal": {"color": [0.70, 0.71, 0.72], "metallic": 1.0, "roughness": 0.42},
    "solar_cell": {"color": [0.05, 0.07, 0.16], "metallic": 0.35, "roughness": 0.12},
    "radiator": {"color": [0.92, 0.93, 0.93], "metallic": 0.0, "roughness": 0.25},
    "mli_gold": {"color": [0.86, 0.66, 0.30], "metallic": 1.0, "roughness": 0.32},
    "mli_silver": {"color": [0.80, 0.80, 0.82], "metallic": 1.0, "roughness": 0.28},
    "lens": {"color": [0.02, 0.03, 0.05], "metallic": 0.0, "roughness": 0.04, "clearcoat": 1.0},
    "led": {"color": [1.0, 0.97, 0.88], "metallic": 0.0, "roughness": 0.3, "emissive": [1.0, 0.95, 0.85]},
    "regolith": {"color": [0.45, 0.44, 0.42], "metallic": 0.0, "roughness": 0.97},
    "rock": {"color": [0.50, 0.49, 0.47], "metallic": 0.0, "roughness": 0.9},
}

AXES = {   # engineering axes -> glTF (y up); Blender's importer maps glTF back to z up
    "as_is": np.eye(3),                                                          # coordinates written unchanged
    "z_up": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),        # (x, y, z) -> (x, z, -y)
    "aircraft": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),     # (x aft, y right, z up) -> (y, z, x)
}


@dataclass
class Surface:
    """One triangulated surface. ``fields``: name -> one value per vertex. ``uv``: optional texture coordinates
    (per face corner, or per vertex); when absent they come from :func:`box_uvs`, so a material with a map needs
    no unwrap step."""
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    material: str = "grey"
    fields: Dict[str, np.ndarray] = field(default_factory=dict)
    group: str = ""                         # free tag ("propeller" parts spin in the aero viewer)
    uv: Optional[np.ndarray] = None

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, np.int64).reshape(-1, 3)
        if self.uv is not None:
            self.uv = np.asarray(self.uv, float).reshape(-1, 2)


#: the two coordinates that a triangle's dominant axis is projected on: x -> (y, z), y -> (x, z), z -> (x, y)
_UV_AXES = ((1, 2), (0, 2), (0, 1))


def box_uvs(vertices, faces) -> np.ndarray:
    """Texture coordinates by box projection, one pair per face corner (three per triangle): each triangle is
    projected on the plane of its dominant normal axis and the extents of that pair mapped to 0..1. No unwrap step and
    no external tool, and the same numbers everywhere -- which is what lets a map baked in Blender line up in glTF and
    in the browser viewer. Every face gets the whole square, so a seam falls exactly where the projection changes
    instead of being averaged across it. An island per axis is what a box-shaped part wants; a closed or strongly
    curved body overlaps its islands and is better served by :func:`~.bake.unwrap_scene`."""
    V = np.asarray(vertices, float).reshape(-1, 3)
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    if len(V) == 0 or len(F) == 0:
        return np.zeros((3 * len(F), 2))
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    axis = np.argmax(np.abs(n), axis=1)
    uv = np.zeros((3 * len(F), 2))
    for ax, (i, j) in enumerate(_UV_AXES):
        which = np.nonzero(axis == ax)[0]
        if not len(which):
            continue
        P = V[:, [i, j]]
        lo, hi = P.min(0), P.max(0)
        span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
        uv[which[:, None] * 3 + np.arange(3)] = ((P - lo) / span)[F[which]]
    return uv


def loop_uvs(s) -> np.ndarray:
    """The UVs a surface carries, one pair per face corner (three per triangle, in the order of ``faces.ravel()``): its
    own ``uv`` -- given per corner, or per vertex, in which case it is expanded -- or :func:`box_uvs` of its geometry.
    A bake stores the layout it used here (:func:`~.bake.unwrap_scene`), so the render and the exports follow it."""
    uv = getattr(s, "uv", None)
    if uv is not None:
        uv = np.asarray(uv, float).reshape(-1, 2)
        if len(uv) == len(s.faces) * 3:
            return uv
        if len(uv) == len(s.vertices):
            return uv[np.asarray(s.faces, np.int64).ravel()]
    return box_uvs(s.vertices, s.faces)


surface_uvs = loop_uvs      # the name this had while the UVs were per vertex


@dataclass
class Lines:
    """Polylines (e.g. streamlines), each with optional per-point values (e.g. speed). ``cmap``: "jet" or the
    diverging "coolwarm" / "bwr"; ``color_range`` (default: 1st..99th percentile, symmetric for a diverging map);
    ``alpha`` < 1 and ``radius`` (tube radius; default from the scene size) for soft translucent wisps."""
    points: List[np.ndarray]
    values: Optional[List[np.ndarray]] = None
    name: str = "streamlines"
    label: str = ""
    cmap: str = "jet"
    alpha: float = 1.0
    radius: Optional[float] = None
    color_range: Optional[Tuple[float, float]] = None


@dataclass
class Slice:
    """A rectangular plane with a value grid: ``origin`` + s*``u`` + t*``v`` for s, t in [0, 1]. ``grid[j, i]``:
    row j along v, column i along u; NaN = no value (inside a body)."""
    name: str
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    grid: np.ndarray
    label: str = ""
    group: str = ""                     # slices sharing a group are positions of one stack (viewer slider)


@dataclass
class Scene:
    surfaces: List[Surface] = field(default_factory=list)
    lines: List[Lines] = field(default_factory=list)
    slices: List[Slice] = field(default_factory=list)
    axes: str = "z_up"
    title: str = "PINNeAPPle scene"
    view: str = "iso"                                         # the preset the viewer opens on: iso/front/side/top
    labels: Dict[str, str] = field(default_factory=dict)     # field name -> label with unit (for colour bars)
    labels_en: Dict[str, str] = field(default_factory=dict)  # the same labels in English (a bilingual view)
    lighting: Optional[Dict[str, Any]] = None                 # a lighting preset for the browser viewer (see .lighting)
    materials: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # extra / overriding entries of MATERIALS
    animation: Any = None                                     # an .animation.Animation (tracks, arrows, HUD per frame)
    unit: float = 1.0                                         # metres per coordinate unit; see .scale and render(units=)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_arrays(cls, vertices, faces, name: str = "body", material: str = "grey", **kw) -> "Scene":
        return cls([Surface(name, vertices, faces, material)], **kw)

    @classmethod
    def from_file(cls, path: str, material: str = "grey", **kw) -> "Scene":
        """STL (binary or ASCII, one surface per solid), OBJ, glTF/GLB (fields from float vertex attributes ``_NAME``),
        VTK PolyData .vtp (needs the ``vtk`` package), or any mesh/result ``pinneapple_data.cae`` reads (OpenFOAM
        case directory or zip, Gmsh, VTK .vtk/.vtu, CalculiX .frd, Abaqus .inp ...)."""
        ext = os.path.splitext(path)[1].lower()
        if ext in (".glb", ".gltf"):
            return cls(read_gltf(path, kw.get("axes", "z_up")), **kw)
        if ext == ".vtp":
            return cls([read_vtp(path, material)], **kw)
        if ext == ".stl":
            return cls([Surface(n, V, F, material) for n, V, F in read_stl(path)], **kw)
        if ext == ".obj":
            V, F = read_obj(path)
            return cls([Surface(os.path.splitext(os.path.basename(path))[0], V, F, material)], **kw)
        from pinneapple_data.cae import read_any
        if os.path.isdir(path):
            files = {}
            for root, _, fs in os.walk(path):
                for f in fs:
                    p = os.path.join(root, f)
                    files[os.path.relpath(p, path).replace(os.sep, "/")] = open(p, "rb").read()
        else:
            from pinneapple_data.cae.upload import expand
            files = expand([(os.path.basename(path), open(path, "rb").read())])
        return cls.from_mesh(read_any(files, fields=True), material=material, **kw)

    @classmethod
    def from_mesh(cls, mesh, fields: Optional[Dict[str, Any]] = None, material: str = "grey", name: str = "body",
                  **kw) -> "Scene":
        """The boundary surface of a ``pinneapple_data.cae`` mesh (volume or surface elements, polyhedral OpenFOAM
        meshes) with its cell or point fields on the vertices: vectors as magnitude, 6-component tensors as von
        Mises. ``fields`` defaults to the mesh's own (``mesh.cell_data`` / ``mesh.point_data``)."""
        from pinneapple_data.cae.compare import surface
        s = surface(mesh, max_tris=2_000_000)
        if s is None:
            raise ValueError("no surface in this mesh")
        V = np.asarray(s["points"], float).reshape(-1, 3)
        F = np.asarray(s["tris"], np.int64).reshape(-1, 3)
        surf = Surface(name, V, F, material)
        tri_cell = np.asarray(s["tri_cell"])
        cells = np.asarray(s["cells"])
        vidx = np.asarray(s["vertex_index"])
        fl = fields if fields is not None else _mesh_fields(mesh)
        for k, (where, a) in fl.items():
            a = scalar_of(np.asarray(a, float))
            if where == "point" and len(a) == mesh.n_points:
                surf.fields[k] = a[vidx]
            elif where == "cell" and len(a) == mesh.n_cells:
                per_tri = a[cells][tri_cell]                     # cell value -> its triangles -> mean at vertices
                acc, cnt = np.zeros(len(V)), np.zeros(len(V))
                for j in range(3):
                    np.add.at(acc, F[:, j], per_tri)
                    np.add.at(cnt, F[:, j], 1)
                surf.fields[k] = acc / np.maximum(cnt, 1)
        return cls([surf], **kw)

    @classmethod
    def from_parts(cls, parts: Sequence[Any], axes: str = "aircraft", **kw) -> "Scene":
        """From objects with name/vertices/faces/material (e.g. ``pinneapple_design.aero`` parts)."""
        return cls([Surface(p.name, p.vertices, p.faces, p.material, group=getattr(p, "group", ""))
                    for p in parts], axes=axes, **kw)

    # ------------------------------------------------------------------ fields
    def map_field(self, name: str, points, values, *, k: int = 4, mirror_y: bool = False,
                  surfaces: Optional[Sequence[str]] = None, label: str = "") -> "Scene":
        """Put ``values`` known at ``points`` (CFD wall faces, FEA nodes, sensors) on every vertex by inverse-distance
        weighting of the ``k`` nearest. ``mirror_y``: the data covers y >= 0 only (half model with a symmetry plane)."""
        from scipy.spatial import cKDTree
        P = np.asarray(points, float).reshape(-1, 3)
        vals = np.asarray(values, float).ravel()
        tree = cKDTree(P)
        kk = min(k, len(P))
        for s in self.surfaces:
            if surfaces is not None and s.name not in surfaces:
                continue
            q = s.vertices.copy()
            if mirror_y:
                q[:, 1] = np.abs(q[:, 1])
            d, i = tree.query(q, k=kk)
            if kk == 1:
                d, i = d[:, None], i[:, None]
            w = 1 / (d + 1e-9 * max(1.0, float(np.ptp(P)))) ** 2
            s.fields[name] = (vals[i] * w).sum(1) / w.sum(1)
        if label:
            self.labels[name] = label
        return self

    def field_names(self) -> List[str]:
        return list(dict.fromkeys(k for s in self.surfaces for k in s.fields))

    def field_range(self, name: str, pct: Tuple[float, float] = (1, 99)) -> Tuple[float, float]:
        a = np.concatenate([s.fields[name] for s in self.surfaces if name in s.fields])
        return float(np.nanpercentile(a, pct[0])), float(np.nanpercentile(a, pct[1]))

    def add_lines(self, points, values=None, name: str = "streamlines", label: str = "", cmap: str = "jet",
                  alpha: float = 1.0, radius: Optional[float] = None,
                  color_range: Optional[Tuple[float, float]] = None) -> "Scene":
        self.lines.append(Lines([np.asarray(p, float) for p in points],
                                None if values is None else [np.asarray(v, float) for v in values], name, label,
                                cmap, alpha, radius, color_range))
        return self

    def add_slice(self, name, origin, u, v, grid, label: str = "", group: str = "") -> "Scene":
        """``group``: slices with the same group form a stack the browser viewer steps through with a slider."""
        self.slices.append(Slice(name, np.asarray(origin, float), np.asarray(u, float), np.asarray(v, float),
                                 np.asarray(grid, float), label, group))
        return self

    def set_lighting(self, preset="lunar_south_pole") -> "Scene":
        """Use a preset of :mod:`.lighting` (e.g. ``"lunar_south_pole"``) in the browser viewer."""
        from .lighting import threejs_config
        self.lighting = threejs_config(preset)
        return self

    def unknown_materials(self) -> List[str]:
        """Material names of the surfaces found neither in ``MATERIALS`` nor in ``self.materials`` (they export as
        plain grey)."""
        return sorted({s.material for s in self.surfaces} - set(MATERIALS) - set(self.materials))

    def n_faces(self) -> int:
        return int(sum(len(s.faces) for s in self.surfaces))

    def decimate(self, max_faces: int, keep: Sequence[str] = ()) -> "Scene":
        """Reduce the surfaces (in place) to about ``max_faces`` triangles in total, each in proportion to its size,
        by vertex clustering; fields are averaged over the merged vertices. Small parts and the surfaces named in
        ``keep`` (e.g. those carrying an animated per-vertex field) are left alone."""
        total = self.n_faces()
        if total <= max_faces:
            return self
        for i, srf in enumerate(self.surfaces):
            if srf.name in keep:
                continue
            target = max(200, int(len(srf.faces) * max_faces / total))
            if len(srf.faces) > target:
                self.surfaces[i] = decimate_surface(srf, target)
        return self

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        V = np.concatenate([s.vertices for s in self.surfaces])
        return V.min(0), V.max(0)

    # ------------------------------------------------------------------ export
    def save(self, path: str) -> str:
        """By extension: .glb (fields as vertex attributes ``_NAME``), .usda, .stl, .json (lines and slices)."""
        ext = os.path.splitext(path)[1].lower()
        data = {".glb": self.to_glb, ".usda": lambda: self.to_usda().encode(), ".stl": self.to_stl,
                ".json": lambda: json.dumps(self.extras()).encode()}[ext]()
        with open(path, "wb") as f:
            f.write(data)
        return path

    def to_glb(self, materials: Optional[Dict[str, Dict[str, Any]]] = None) -> bytes:
        return write_glb(self.surfaces, AXES[self.axes], {**MATERIALS, **self.materials, **(materials or {})},
                         generator="PINNeAPPle pinneapple_tools.visualization.studio")

    def to_usda(self, materials: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        return write_usda(self.surfaces, {**MATERIALS, **self.materials, **(materials or {})}, self.title)

    def to_stl(self) -> bytes:
        return write_stl(self.surfaces, self.title)

    def extras(self) -> Dict[str, Any]:
        """Lines, slices and the animation as JSON (scene axes, same as the surfaces), with the field labels and,
        when the surfaces have two or more groups, those groups as layers."""
        r = lambda a, nd=4: np.round(np.asarray(a, float), nd).tolist()  # noqa: E731
        groups = list(dict.fromkeys(sf.group for sf in self.surfaces if sf.group))
        return {"axes": self.axes, "title": self.title, "labels": self.labels,
                **({"labels_en": self.labels_en} if self.labels_en else {}), "fields": self.field_names(),
                **({"lighting": self.lighting} if self.lighting else {}),
                # layers the viewer can switch on and off: the surfaces (glTF node indices) of each group
                **({"groups": [{"name": g, "surfaces": [i for i, sf in enumerate(self.surfaces) if sf.group == g]}
                               for g in groups]} if len(groups) > 1 else {}),
                "lines": [{"name": L.name, "label": L.label, "points": [r(p) for p in L.points],
                           "values": None if L.values is None else [r(v) for v in L.values],
                           "cmap": getattr(L, "cmap", "jet"), "alpha": float(getattr(L, "alpha", 1.0)),
                           "radius": None if getattr(L, "radius", None) is None else float(L.radius),
                           "range": None if getattr(L, "color_range", None) is None else [float(x) for x in L.color_range]}
                          for L in self.lines],
                "slices": [{"name": s.name, "label": s.label, "group": s.group or s.name, "origin": r(s.origin), "u": r(s.u), "v": r(s.v),
                            "grid": [[None if not np.isfinite(t) else round(float(t), 5) for t in row] for row in s.grid]}
                           for s in self.slices],
                **({"animation": self.animation.to_dict(surfaces=self.surfaces)} if self.animation is not None else {})}


# ---------------------------------------------------------------------- helpers
def _cluster(V: np.ndarray, F: np.ndarray, h: float):
    lo = V.min(0)
    key = np.floor((V - lo) / h).astype(np.int64)
    _, cid = np.unique(key, axis=0, return_inverse=True)
    cid = cid.ravel()
    G = cid[F]
    ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
    G = G[ok]
    if len(G):
        G = G[np.unique(np.sort(G, axis=1), axis=0, return_index=True)[1]]   # drop duplicate triangles
    return cid, G


def decimate_surface(srf: "Surface", target_faces: int) -> "Surface":
    """Vertex clustering on a uniform grid whose cell size is searched (bisection) to land near ``target_faces``.
    Fast and robust for display; thin features below the cell size may close up."""
    V, F = srf.vertices, srf.faces
    ext = float(np.max(V.max(0) - V.min(0))) or 1.0
    a, b = ext * 1e-6, ext                                       # cell size bracket: many faces .. few faces
    best = None
    for _ in range(30):
        h = np.sqrt(a * b)
        cid, G = _cluster(V, F, h)
        if best is None or abs(len(G) - target_faces) < abs(len(best[1]) - target_faces):
            best = (cid, G)
        if len(G) > target_faces:
            a = h
        else:
            b = h
        if abs(len(G) - target_faces) <= 0.05 * target_faces or b / a < 1.001:
            break
    cid, G = best
    used, inv = np.unique(G, return_inverse=True)
    n = cid.max() + 1
    cnt = np.bincount(cid, minlength=n).astype(float)
    mean = lambda x: (np.stack([np.bincount(cid, x[:, k], n) for k in range(x.shape[1])], 1) / cnt[:, None])  # noqa: E731
    out = Surface(srf.name, mean(V)[used], inv.reshape(-1, 3), srf.material, group=srf.group)
    for k, f in srf.fields.items():
        out.fields[k] = mean(np.asarray(f, float)[:, None])[used, 0]
    return out


def scalar_of(a: np.ndarray) -> np.ndarray:
    """One value per entry: itself, the magnitude of a vector, the von Mises stress of a 6-component tensor
    (xx, yy, zz, xy, yz, zx)."""
    a = np.asarray(a, float)
    if a.ndim == 1:
        return a
    if a.shape[1] == 6:
        xx, yy, zz, xy, yz, zx = a.T
        return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy ** 2 + yz ** 2 + zx ** 2))
    return np.linalg.norm(a, axis=1)


# ------------------------------------------------------------- annotation geometry: a marker, a ray, a measurement plane
def sphere_surface(centre, radius: float, *, name: str = "marker", material: str = "led",
                   n_lat: int = 16, n_lon: int = 24) -> Surface:
    """A :class:`Surface` sphere: a source, a sensor, a probe location. ``led`` emits, so it reads against a dark
    stage without a light of its own."""
    c, r = np.asarray(centre, float).reshape(3), float(radius)
    th = np.linspace(0.0, np.pi, n_lat + 1)
    ph = np.linspace(0.0, 2.0 * np.pi, n_lon + 1)
    T, P = np.meshgrid(th, ph, indexing="ij")
    V = c + r * np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], axis=-1).reshape(-1, 3)
    idx = np.arange((n_lat + 1) * (n_lon + 1)).reshape(n_lat + 1, n_lon + 1)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    F = np.concatenate([np.c_[a, idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()],
                        np.c_[a, b, idx[1:, 1:].ravel()]])
    return Surface(name, V, F, material)


def rod_surface(a, b, radius: float, *, name: str = "rod", material: str = "metal", n: int = 16) -> Surface:
    """A :class:`Surface` cylinder from ``a`` to ``b``: a ray, a beam axis, a support."""
    a, b = np.asarray(a, float).reshape(3), np.asarray(b, float).reshape(3)
    d = b - a
    L = float(np.linalg.norm(d))
    d = d / (L or 1.0)
    u = np.cross(d, [0.0, 0.0, 1.0])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([1.0, 0.0, 0.0])
    v = np.cross(d, u)
    ph = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = radius * (np.outer(np.cos(ph), u) + np.outer(np.sin(ph), v))
    V = np.r_[a + ring, b + ring, a[None], b[None]]
    F = []
    for j in range(n):
        k = (j + 1) % n
        F += [[j, k, n + k], [j, n + k, n + j], [2 * n, k, j], [2 * n + 1, n + j, n + k]]
    return Surface(name, V, np.array(F), material)


def disc_surface(centre, radius: float, *, normal=(0.0, 0.0, 1.0), name: str = "plane", material: str = "glass",
                 n: int = 48) -> Surface:
    """A :class:`Surface` disc of ``radius`` about ``centre``: a measurement plane, a quiet zone, an aperture. Give
    it a material with ``alpha`` in ``Scene.materials`` to draw the plane translucent."""
    c = np.asarray(centre, float).reshape(3)
    nv = np.asarray(normal, float).reshape(3)
    nv = nv / np.linalg.norm(nv)
    u = np.cross(nv, [0.0, 0.0, 1.0])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([1.0, 0.0, 0.0])
    v = np.cross(nv, u)
    ph = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    V = np.r_[c[None], c + radius * (np.outer(np.cos(ph), u) + np.outer(np.sin(ph), v))]
    F = np.array([[0, 1 + j, 1 + (j + 1) % n] for j in range(n)])
    return Surface(name, V, F, material)



def _mesh_fields(mesh) -> Dict[str, Tuple[str, np.ndarray]]:
    out = {}
    for where, d in (("point", getattr(mesh, "point_data", None)), ("cell", getattr(mesh, "cell_data", None))):
        for k, v in (d or {}).items():
            out.setdefault(k, (where, v))
    return out


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.zeros_like(V, dtype=float)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def read_stl(path: str) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """(name, vertices, faces) per solid; duplicate vertices merged."""
    raw = open(path, "rb").read()
    solids: List[Tuple[str, np.ndarray]] = []
    if len(raw) >= 84 and 84 + 50 * struct.unpack("<I", raw[80:84])[0] == len(raw):
        n = struct.unpack("<I", raw[80:84])[0]
        rec = np.frombuffer(raw, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n, offset=84)
        name = raw[:80].decode("latin-1").strip().replace("solid", "").strip() or os.path.splitext(os.path.basename(path))[0]
        solids.append((name, rec["v"].astype(float)))
    else:
        name, tri, cur = "body", [], []
        for line in raw.decode("latin-1").splitlines():
            t = line.split()
            if not t:
                continue
            if t[0] == "solid":
                name, tri = (" ".join(t[1:]) or "body"), []
            elif t[0] == "vertex":
                cur.append([float(x) for x in t[1:4]])
                if len(cur) == 3:
                    tri.append(cur)
                    cur = []
            elif t[0] == "endsolid":
                solids.append((name, np.array(tri, float).reshape(-1, 3, 3)))
                tri = []
        if tri:
            solids.append((name, np.array(tri, float).reshape(-1, 3, 3)))
    out = []
    for name, T in solids:
        P = T.reshape(-1, 3)
        key = np.round(P / (np.ptp(P) + 1e-30) * 1e7).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        out.append((name, P[first], inv.reshape(-1, 3)))
    return out


def read_obj(path: str) -> Tuple[np.ndarray, np.ndarray]:
    V, F = [], []
    for line in open(path, encoding="latin-1"):
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            V.append([float(x) for x in t[1:4]])
        elif t[0] == "f":
            idx = [int(s.split("/")[0]) for s in t[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            F += [[idx[0], idx[j], idx[j + 1]] for j in range(1, len(idx) - 1)]
    return np.array(V, float), np.array(F, np.int64)


_GL_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_GL_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_gltf(path: str, axes: str = "z_up") -> List[Surface]:
    """Triangle meshes of a .glb/.gltf (embedded, data-URI or external buffers), node transforms applied, converted
    from glTF's y-up to the scene ``axes``. Float vertex attributes starting with ``_`` become fields (their original
    names when the file was written by this module). The material names are kept as written, so a scene saved and
    read back renders with its own ``Scene.materials``; a name found in neither that nor ``MATERIALS`` renders grey
    (:meth:`Scene.unknown_materials` lists it)."""
    import base64
    raw = open(path, "rb").read()
    if raw[:4] == b"glTF":
        jl = struct.unpack("<I", raw[12:16])[0]
        gl = json.loads(raw[20:20 + jl])
        rest = raw[20 + jl:]
        glb_bin = rest[8:8 + struct.unpack("<I", rest[:4])[0]] if len(rest) >= 8 else b""
    else:
        gl, glb_bin = json.loads(raw), b""
    buffers = []
    for b in gl.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(glb_bin)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append(open(os.path.join(os.path.dirname(path), uri), "rb").read())

    def accessor(i):
        a = gl["accessors"][i]
        v = gl["bufferViews"][a["bufferView"]]
        dt, nc = np.dtype(_GL_DTYPE[a["componentType"]]), _GL_NCOMP[a["type"]]
        off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", 0)
        buf = buffers[v["buffer"]]
        if stride and stride != dt.itemsize * nc:
            out = np.empty((a["count"], nc), dt)
            for k in range(a["count"]):
                out[k] = np.frombuffer(buf, dt, nc, off + k * stride)
            return out
        return np.frombuffer(buf, dt, a["count"] * nc, off).reshape(a["count"], nc)

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        if "scale" in node:
            M = np.diag(list(node["scale"]) + [1.0]) @ M
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            Rm = np.eye(4)
            Rm[:3, :3] = R
            M = Rm @ M
        if "translation" in node:
            T = np.eye(4)
            T[:3, 3] = node["translation"]
            M = T @ M
        return M

    to_scene = AXES[axes].T                                     # inverse of the (orthogonal) export mapping
    mats = gl.get("materials", [])
    out: List[Surface] = []

    def walk(ni, parent):
        node = gl["nodes"][ni]
        M = parent @ local(node)
        if "mesh" in node:
            mesh = gl["meshes"][node["mesh"]]
            for pi, prim in enumerate(mesh["primitives"]):
                if prim.get("mode", 4) != 4:
                    continue                                    # triangles only
                P = accessor(prim["attributes"]["POSITION"]).astype(float)
                P = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3] @ to_scene.T
                F = (accessor(prim["indices"]).ravel() if "indices" in prim else np.arange(len(P))).reshape(-1, 3)
                mname = mats[prim["material"]].get("name", "grey") if "material" in prim and mats else "grey"
                nm = mesh.get("name") or node.get("name") or f"mesh{len(out)}"
                srf = Surface(nm if len(mesh["primitives"]) == 1 else f"{nm}_{pi}", P, F.astype(np.int64), mname)
                if "TEXCOORD_0" in prim["attributes"]:      # the layout a baked map was written against
                    uv = accessor(prim["attributes"]["TEXCOORD_0"]).astype(float)
                    uv[:, 1] = 1.0 - uv[:, 1]               # glTF's origin is the top left, ours the bottom
                    srf.uv = uv
                names = prim.get("extras", {}).get("fields", {})
                for k, ai in prim["attributes"].items():
                    if k.startswith("_"):
                        a = accessor(ai)
                        if a.shape[1] == 1 and a.dtype.kind == "f":
                            srf.fields[names.get(k, k[1:].lower())] = a[:, 0].astype(float)
                out.append(srf)
        for c in node.get("children", []):
            walk(c, M)

    sc = gl.get("scenes", [{"nodes": list(range(len(gl.get("nodes", []))))}])[gl.get("scene", 0)]
    for ni in sc.get("nodes", []):
        walk(ni, np.eye(4))
    if not out:
        raise ValueError(f"no triangle meshes in {path}")
    return out


def read_vtp(path: str, material: str = "grey") -> Surface:
    """VTK PolyData (.vtp) with its point and cell data (vectors as magnitude). Needs ``pip install vtk``."""
    try:
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkFiltersCore import vtkTriangleFilter
        from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    except ImportError as e:
        raise ImportError("reading .vtp needs the vtk package: pip install vtk") from e
    r = vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    t = vtkTriangleFilter()
    t.SetInputConnection(r.GetOutputPort())
    t.Update()
    pd = t.GetOutput()
    V = vtk_to_numpy(pd.GetPoints().GetData()).astype(float)
    F = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    srf = Surface(os.path.splitext(os.path.basename(path))[0], V, F, material)
    pdata = pd.GetPointData()
    for i in range(pdata.GetNumberOfArrays()):
        a = pdata.GetArray(i)
        if a is not None and a.GetName():
            srf.fields[a.GetName()] = scalar_of(vtk_to_numpy(a))
    cdata = pd.GetCellData()
    for i in range(cdata.GetNumberOfArrays()):
        a = cdata.GetArray(i)
        if a is None or not a.GetName() or a.GetName() in srf.fields:
            continue
        per_tri = scalar_of(vtk_to_numpy(a))
        acc, cnt = np.zeros(len(V)), np.zeros(len(V))
        for j in range(3):
            np.add.at(acc, F[:, j], per_tri)
            np.add.at(cnt, F[:, j], 1)
        srf.fields[a.GetName()] = acc / np.maximum(cnt, 1)
    return srf


def write_glb(surfaces, T: np.ndarray, materials: Dict[str, Dict[str, Any]], generator: str = "PINNeAPPle",
              groups: Optional[Dict[str, List[int]]] = None,
              colors: Optional[Dict[str, np.ndarray]] = None) -> bytes:
    """glTF 2.0 binary with PBR materials (clearcoat, transmission, emissive). Every per-vertex field becomes a
    float attribute ``_NAME`` (upper case; three.js reads it back as ``_name``). ``groups``: node name -> indices of
    surfaces to parent under one node (e.g. a propeller that spins). ``colors``: surface name -> (V, 3) RGB,
    **linear**, written as ``COLOR_0`` vertex colours -- the slot Unreal's importer reads (a ``_NAME`` attribute is
    ignored by it); see :mod:`.unreal`."""
    mats = list(dict.fromkeys(s.material for s in surfaces))
    buf = bytearray()
    views, accessors, meshes, nodes = [], [], [], []
    images, textures = [], []
    tex_of: Dict[str, int] = {}
    need_uv = any(materials.get(m, {}).get(k) for m in mats
                  for k in ("base_color_map", "normal_map", "roughness_map"))

    def add_bytes(data: bytes) -> int:
        nonlocal buf
        while len(buf) % 4:
            buf += b"\0"
        off = len(buf)
        buf += data
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data)})
        return len(views) - 1

    def texture(path: str) -> int:
        """A texture for the image at ``path``, embedded in the GLB (a viewer then needs no side-car files)."""
        key = os.path.expanduser(str(path))
        if key in tex_of:
            return tex_of[key]
        with open(key, "rb") as fh:
            data = fh.read()
        ext = os.path.splitext(key)[1].lower()
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")
        images.append({"bufferView": add_bytes(data), "mimeType": mime})
        textures.append({"sampler": 0, "source": len(images) - 1})
        tex_of[key] = len(textures) - 1
        return tex_of[key]

    def add(arr: np.ndarray, target: int, comp: int, typ: str, minmax=False):
        nonlocal buf
        while len(buf) % 4:
            buf += b"\0"
        off = len(buf)
        data = arr.tobytes()
        buf += data
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    for s in surfaces:
        V = (s.vertices @ T.T).astype(np.float32)
        N = (vertex_normals(s.vertices, s.faces) @ T.T).astype(np.float32)
        loops = s.faces.ravel()
        names = {}
        color_attr = None
        if colors is not None and s.name in colors and colors[s.name] is not None:
            C = np.asarray(colors[s.name], np.float32)[:, :3]
            if C.shape[0] != len(V):
                raise ValueError(f"surface '{s.name}': colors has {C.shape[0]} entries for {len(V)} vertices")
            color_attr = np.clip(C, 0.0, 1.0)
        if need_uv:
            # glTF indexes one UV per vertex, so a per-corner layout splits the vertices at the seams: same
            # positions, same normals, same field values, one copy per corner that disagrees with its neighbour
            UV = loop_uvs(s).astype(np.float32)
            UV[:, 1] = 1.0 - UV[:, 1]              # glTF puts the image origin at the top left, Blender at the bottom
            attrs = {"POSITION": add(V[loops], 34962, 5126, "VEC3", True),
                     "NORMAL": add(N[loops], 34962, 5126, "VEC3"),
                     "TEXCOORD_0": add(UV, 34962, 5126, "VEC2")}
            for an, vals in getattr(s, "fields", {}).items():
                key = "_" + an.upper().lstrip("_")
                attrs[key] = add(np.asarray(vals, np.float32)[loops], 34962, 5126, "SCALAR")
                names[key] = an
            if color_attr is not None:
                attrs["COLOR_0"] = add(color_attr[loops], 34962, 5126, "VEC3")
            idx = add(np.arange(len(loops), dtype=np.uint32), 34963, 5125, "SCALAR")
        else:
            attrs = {"POSITION": add(V, 34962, 5126, "VEC3", True), "NORMAL": add(N, 34962, 5126, "VEC3")}
            for an, vals in getattr(s, "fields", {}).items():
                key = "_" + an.upper().lstrip("_")
                attrs[key] = add(np.asarray(vals, np.float32), 34962, 5126, "SCALAR")
                names[key] = an
            if color_attr is not None:
                attrs["COLOR_0"] = add(color_attr, 34962, 5126, "VEC3")
            idx = add(s.faces.astype(np.uint32).ravel(), 34963, 5125, "SCALAR")
        prim = {"attributes": attrs, "indices": idx, "material": mats.index(s.material)}
        if names:
            prim["extras"] = {"fields": names}                  # original field names (attributes are upper case)
        meshes.append({"name": s.name, "primitives": [prim]})
        nodes.append({"name": s.name, "mesh": len(meshes) - 1})
    materials_out = []
    for m in mats:
        st = materials.get(m, MATERIALS["grey"])
        # glTF colours are linear; the tables are sRGB unless a material says "linear": True
        lin = [round(c if st.get("linear") else c ** 2.2, 5) for c in st["color"]]
        mat = {"name": m, "pbrMetallicRoughness": {"baseColorFactor": lin + [st.get("alpha", 1.0)],
                                                   "metallicFactor": st.get("metallic", 0.0),
                                                   "roughnessFactor": st.get("roughness", 0.5)}}
        ext = {}
        if st.get("base_color_map"):
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": texture(st["base_color_map"])}
        if st.get("normal_map"):
            mat["normalTexture"] = {"index": texture(st["normal_map"])}
        if st.get("clearcoat"):
            ext["KHR_materials_clearcoat"] = {"clearcoatFactor": st["clearcoat"], "clearcoatRoughnessFactor": 0.05}
        if st.get("transmission"):
            ext["KHR_materials_transmission"] = {"transmissionFactor": st["transmission"]}
            mat["alphaMode"] = "BLEND"
        if st.get("emissive"):
            mat["emissiveFactor"] = [round(c ** 2.2, 5) for c in st["emissive"]]
            ext["KHR_materials_emissive_strength"] = {"emissiveStrength": 4.0}
        if ext:
            mat["extensions"] = ext
        if st.get("double_sided"):
            mat["doubleSided"] = True
        materials_out.append(mat)
    children = {i for ix in (groups or {}).values() for i in ix}
    top = [i for i in range(len(nodes)) if i not in children]
    for gname, ix in (groups or {}).items():
        if ix:
            nodes.append({"name": gname, "children": list(ix)})
            top.append(len(nodes) - 1)
    gltf = {"asset": {"version": "2.0", "generator": generator},
            "scene": 0, "scenes": [{"nodes": top}], "nodes": nodes, "meshes": meshes, "materials": materials_out,
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(buf)}],
            "extensionsUsed": ["KHR_materials_clearcoat", "KHR_materials_transmission", "KHR_materials_emissive_strength"]}
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    while len(buf) % 4:
        buf += b"\0"
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)
    return out


def write_usda(surfaces, materials: Dict[str, Dict[str, Any]], title: str = "scene", root: str = "Scene") -> str:
    """OpenUSD text: one Mesh per surface with UsdPreviewSurface materials; z up, metres (Omniverse, usdview).
    Per-vertex fields become ``primvars:<name>`` (float, vertex interpolation)."""
    L = ['#usda 1.0', '(', f'    doc = "{title}: PINNeAPPle"', '    metersPerUnit = 1', '    upAxis = "Z"',
         f'    defaultPrim = "{root}"', ')', '', f'def Xform "{root}"', '{', '    def Scope "Looks"', '    {']
    for m in dict.fromkeys(s.material for s in surfaces):
        st = materials.get(m, MATERIALS["grey"])
        c = [round(v ** 2.2, 5) for v in st["color"]]                     # UsdPreviewSurface colours are linear
        tex = st.get("base_color_map")
        diffuse = (f'color3f inputs:diffuseColor.connect = </{root}/Looks/{m}/baseColorTexture.outputs:rgb>'
                   if tex else f'color3f inputs:diffuseColor = ({c[0]}, {c[1]}, {c[2]})')
        L += [f'        def Material "{m}"', '        {',
              f'            token outputs:surface.connect = </{root}/Looks/{m}/Surface.outputs:surface>',
              '            def Shader "Surface"', '            {', '                uniform token info:id = "UsdPreviewSurface"',
              f'                {diffuse}',
              f'                float inputs:metallic = {st.get("metallic", 0.0)}', f'                float inputs:roughness = {st.get("roughness", 0.5)}',
              f'                float inputs:clearcoat = {st.get("clearcoat", 0.0)}', f'                float inputs:opacity = {st.get("alpha", 1.0)}',
              '                token outputs:surface', '            }']
        if tex:                                                            # the base colour map, read by st
            L += ['            def Shader "stReader"', '            {',
                  '                uniform token info:id = "UsdPrimvarReader_float2"',
                  '                token inputs:varname = "st"', '                float2 outputs:result', '            }',
                  '            def Shader "baseColorTexture"', '            {',
                  '                uniform token info:id = "UsdUVTexture"',
                  f'                asset inputs:file = @{os.path.abspath(os.path.expanduser(str(tex)))}@',
                  f'                float2 inputs:st.connect = </{root}/Looks/{m}/stReader.outputs:result>',
                  '                token inputs:sourceColorSpace = "sRGB"', '                float3 outputs:rgb', '            }']
        L += ['        }']
    L += ['    }']
    for s in surfaces:
        nm = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in s.name) or "mesh"
        if nm[0].isdigit():
            nm = "m_" + nm
        pts = ", ".join(f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in s.vertices)
        N = vertex_normals(s.vertices, s.faces)
        nrm = ", ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in N)
        L += [f'    def Mesh "{nm}"', '    {', f'        int[] faceVertexCounts = [{", ".join(["3"] * len(s.faces))}]',
              f'        int[] faceVertexIndices = [{", ".join(map(str, s.faces.ravel()))}]',
              f'        point3f[] points = [{pts}]', f'        normal3f[] normals = [{nrm}] (', '            interpolation = "vertex"', '        )']
        for k, vals in getattr(s, "fields", {}).items():
            pv = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in k)
            L += [f'        float[] primvars:{pv} = [{", ".join(f"{v:.6g}" for v in np.asarray(vals, float))}] (',
                  '            interpolation = "vertex"', '        )']
        if any((materials.get(s.material, {}) or {}).get(k) for k in ("base_color_map", "normal_map", "roughness_map")):
            st_uv = "".join(f"({u:.5f}, {v:.5f})" for u, v in loop_uvs(s))
            L += [f'        texCoord2f[] primvars:st = [{st_uv}] (', '            interpolation = "faceVarying"', '        )']
        L += ['        uniform token subdivisionScheme = "none"', f'        rel material:binding = </{root}/Looks/{s.material}>', '    }']
    L += ['}', '']
    return "\n".join(L)


def write_stl(surfaces, solid: str = "scene") -> bytes:
    """Binary STL of all surfaces."""
    tris = np.concatenate([s.vertices[s.faces] for s in surfaces]).astype(np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tris
    return solid.encode().ljust(80, b" ")[:80] + struct.pack("<I", len(tris)) + rec.tobytes()
