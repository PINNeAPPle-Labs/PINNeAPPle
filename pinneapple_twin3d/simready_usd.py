"""Optional OpenUSD SimReady -> Twin3D importer.

This is a visual-mesh importer with explicit, separately retained physics
metadata. It does not interpret visual triangles as certified CAE meshes.
Requires `usd-core` (pxr). Unsupported primvars, skeletons and materials
are retained in the original USD package, not silently reinterpreted.

The conversion keeps three things apart, in three files:

* ``geometry.glb`` -- the **visual** mesh, for the browser viewer. Nothing in it is labelled collision or CAE.
* ``physics_metadata.json`` -- the typed ``UsdPhysics`` record (units, colliders, mass/inertia, materials, joints),
  read from the USD stage, never derived from the GLB.
* ``simready_import_report.json`` -- provenance: the retained source USD, its SHA-256, the licence and the
  attribution the licence requires, and which USD prims are the physics-authoritative geometry.

:func:`physics_geometry_source` is the only supported way back to collision / CAE geometry, and it refuses a GLB
or a visual LOD with :class:`VisualGeometryError`.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .scene import Scene

CC_BY_4_0 = "CC-BY-4.0"
CC_BY_4_0_URL = "https://creativecommons.org/licenses/by/4.0/"
IMPORT_REPORT = "simready_import_report.json"
PHYSICS_METADATA = "physics_metadata.json"
VISUAL_ONLY = "visual-only"
_LOD_NAME = re.compile(r"(^|[_-])lod\d*$")


class VisualGeometryError(ValueError):
    """Raised when a visual artefact (GLB, LOD file) is offered where physics-authoritative geometry is required."""


def _pxr():
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
    except ImportError as exc:
        raise ImportError("OpenUSD import requires usd-core: pip install usd-core") from exc
    return Usd, UsdGeom, UsdPhysics


def inspect_usd(path: str | Path) -> dict:
    """Read stage geometry and physics schema inventory without conversion."""
    Usd, UsdGeom, UsdPhysics = _pxr()
    path = Path(path).resolve()
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"Cannot open USD stage: {path}")
    meshes, bodies, collisions = [], [], []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            meshes.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collisions.append(str(prim.GetPath()))
    return {
        "stage": str(path), "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meshes": meshes, "rigid_bodies": bodies, "colliders": collisions,
        "warnings": ["USD schemas not explicitly mapped are preserved in the source stage"],
    }


def _triangulate(counts, indices):
    """Fan-triangulate polygon faces. Concave faces require external triangulation."""
    # a soma tem de fechar antes de triangular: sem isso, uma contagem maior que os índices estoura IndexError
    # dentro do laço em vez de dizer o que está errado
    if sum(int(c) for c in counts) != len(indices):
        raise ValueError("USD faceVertexCounts do not match faceVertexIndices")
    triangles = []
    offset = 0
    for count in counts:
        count = int(count)
        face = indices[offset:offset + count]
        offset += count
        for j in range(1, count - 1):
            triangles.append((face[0], face[j], face[j + 1]))
    return np.asarray(triangles, dtype=np.uint32).reshape(-1, 3)


def import_usd_scene(
    usd_path: str | Path, *, title: str | None = None,
    max_triangles: int = 2_000_000,
) -> tuple[Scene, dict]:
    """Convert static UsdGeom.Mesh prims into a Twin3D scene.

    Stage transforms are baked into visual vertices, and the original USD
    remains authoritative. Physics API presence is recorded as provenance,
    not fabricated as simulation-ready numerical properties.
    """
    Usd, UsdGeom, UsdPhysics = _pxr()
    usd_path = Path(usd_path).resolve()
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise ValueError(f"Cannot open USD stage: {usd_path}")
    scene = Scene(title or usd_path.stem, length_unit="m", source=str(usd_path))
    cache = UsdGeom.XformCache()
    scale = float(UsdGeom.GetStageMetersPerUnit(stage))
    report = {"format": "pinneapple.simready.import/1", "source_usd": str(usd_path), "meters_per_unit": scale,
              "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
              # the browser geometry is a visual rendering of the asset; it is not collision or CAE geometry
              "geometry_role": VISUAL_ONLY,
              "parts": [],
              "limitations": ["Static visual meshes only", "Fan triangulation assumes convex polygons",
                              "Physics schemas inventoried but not numerically validated",
                              "USD material and texture bindings remain in original package",
                              "The exported GLB carries no physics: collision / CAE geometry is the source USD"]}
    total = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if points is None or counts is None or indices is None:
            continue
        vertices = np.asarray(points, dtype=np.float64)
        faces = _triangulate(counts, indices)
        if not len(vertices) or not len(faces):
            continue
        total += len(faces)
        if total > max_triangles:
            raise ValueError("Triangle budget exceeded; choose a smaller asset or raise max_triangles")
        transform = cache.GetLocalToWorldTransform(prim)
        # Gf.Matrix4d.Transform applies USD's row-vector convention correctly.
        vertices = np.asarray([tuple(transform.Transform(tuple_to_vec(v))) for v in vertices],
                              dtype=np.float64) * scale
        name = str(prim.GetPath()).strip("/").replace("/", "__")
        scene.add_part(name, vertices.astype(np.float32), faces, group="SimReady")
        report["parts"].append({
            "name": name, "usd_prim": str(prim.GetPath()),
            "triangles": len(faces),
            "role": VISUAL_ONLY,
            "has_collision_api": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
            "has_rigid_body_api": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
        })
    if not scene.parts:
        raise ValueError("USD stage contains no supported polygon meshes")
    return scene, report


def tuple_to_vec(x):
    from pxr import Gf
    return Gf.Vec3d(float(x[0]), float(x[1]), float(x[2]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def licence_url(license_id: str) -> str:
    """The canonical URL of a Creative Commons id (``CC-BY-NC-4.0`` -> ``.../licenses/by-nc/4.0/``), or ``""``.

    Only Creative Commons ids are mapped; for any other licence the id is carried as written and no URL is
    invented."""
    match = re.fullmatch(r"CC[- ](BY(?:[- ](?:NC|SA|ND))*)[- ](\d+\.\d+)", license_id.strip().upper().replace(" ", "-"))
    if not match:
        return ""
    flags = match.group(1).lower().replace("-", "-")
    return f"https://creativecommons.org/licenses/{flags}/{match.group(2)}/"


def attribution_text(asset_id: str = "", *, vendor: str = "", license: str = CC_BY_4_0,
                     source_url: str = "", revision: str = "") -> str:
    """The attribution a licence requires, as one line to ship next to the converted geometry.

    CC BY 4.0 needs the creator, the licence and a link; the pinned revision is added so a reader can go back to
    the exact bytes this conversion used. Nothing is invented: a vendor and a source the caller does not know stay
    out of the line."""
    line = f"Asset {asset_id!r}" if asset_id else "Asset"
    if vendor:
        line += f" by {vendor}"
    url = licence_url(license)
    line += f", licensed under {license}" + (f" ({url})" if url else "")
    if source_url:
        line += f", sourced from {source_url}" + (f" at revision {revision}" if revision else "")
    return line + "."


def visual_geometry_guard(*paths: str | Path) -> None:
    """Refuse visual artefacts where physics-authoritative geometry is expected.

    ``geometry.glb`` and the ``geometry_lodN.glb`` files are renderings: the decimation drops exactly the detail a
    collision or CAE mesh needs, and the GLB has no prim path to bind a ``UsdPhysics`` schema to. Raises
    :class:`VisualGeometryError`; returns ``None`` when every path is a USD layer."""
    for path in paths:
        candidate = Path(path)
        if candidate.name.lower().endswith((".glb", ".gltf")) or _LOD_NAME.search(candidate.stem.lower()):
            raise VisualGeometryError(
                f"{candidate.name} is visual geometry: a render mesh is never collision or CAE input. "
                "Use the source USD prim reported in simready_import_report.json")


def _provenance(usd_path: Path) -> dict:
    """The ``pinneapple_provenance.json`` the catalog download writes next to the package, if present."""
    for depth, parent in enumerate([usd_path.parent, *usd_path.parents]):
        if depth > 3:  # the package root is at most a few levels above the layer, never the whole file system
            break
        candidate = parent / "pinneapple_provenance.json"
        if candidate.is_file():
            try:
                return {**json.loads(candidate.read_text(encoding="utf-8")), "provenance_file": str(candidate)}
            except json.JSONDecodeError:
                return {"provenance_file": str(candidate), "error": "provenance file is not valid JSON"}
    return {}


def _package_identity(usd_path: Path) -> dict:
    """The nearest packaging manifest above the layer: the asset's own name, vendor and licence.

    An asset may carry a licence of its own, different from the dataset's; that is the one to publish with the
    conversion. Only the fields the manifest declares are returned -- nothing is defaulted here."""
    from .simready_package import read_package
    seen = 0
    for parent in [usd_path.parent, *usd_path.parents]:
        if seen > 3:
            break
        seen += 1
        package = read_package(parent)
        if package.manifest is None:
            continue
        return {"name": package.name, "version": package.version, "vendor": package.vendor,
                "license": package.license, "manifest": str(package.manifest)}
    return {}


def export_simready_twin(
    usd_path: str | Path, destination: str | Path, *,
    with_viewer: bool = True, max_triangles: int = 2_000_000,
    license: str | None = None, attribution: str | None = None, asset_id: str | None = None,
    source_url: str | None = None, write_physics: bool = True,
) -> dict:
    """Write browser geometry, the physics metadata and an import report alongside the retained source.

    The original USD is not copied and not modified: the report records its path, size and SHA-256, and the hash is
    re-checked after the export, so a reader can tell whether the file the visual copy came from is still the one on
    disk. Licence and attribution come from the arguments, else the catalogue provenance file, else the asset's own
    packaging manifest; they are carried into the report, ``scene.json`` and the return value."""
    usd_path = Path(usd_path).resolve()
    before = (usd_path.stat().st_size, _sha256(usd_path))
    scene, report = import_usd_scene(usd_path, max_triangles=max_triangles)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    scene.export(str(destination), with_viewer=with_viewer)

    provenance = _provenance(usd_path)
    identity = _package_identity(usd_path)
    license_id = license or provenance.get("license") or identity.get("license") or ""
    asset = asset_id or provenance.get("asset_id") or identity.get("name") or usd_path.stem
    vendor = provenance.get("vendor") or identity.get("vendor") or ""
    url = source_url or provenance.get("source_url") or ""
    revision = provenance.get("revision") or ""
    attribution = attribution or (attribution_text(asset, vendor=vendor, license=license_id or CC_BY_4_0,
                                                   source_url=url, revision=revision) if license_id or url else "")

    physics = None
    if write_physics:
        try:
            from .simready_package import read_physics
            physics = read_physics(usd_path).to_dict()
            (destination / PHYSICS_METADATA).write_text(json.dumps(physics, indent=2) + "\n", encoding="utf-8")
        except (ImportError, ValueError) as exc:  # recorded, never a silent gap
            report.setdefault("warnings", []).append(f"physics metadata not written: {exc}")
    after = (usd_path.stat().st_size, _sha256(usd_path))
    report.update({
        "source_sha256": before[1], "source_bytes": before[0],
        "source_retained": after == before,
        "provenance": provenance,
        "package": identity,
        "license": {"id": license_id, "url": licence_url(license_id),
                    "attribution": attribution},
        "physics_metadata": PHYSICS_METADATA if physics is not None else None,
        "physics_authoritative": {
            "source_usd": str(usd_path),
            "source_sha256": before[1],
            "collision_prims": [c["prim"] for c in (physics or {}).get("colliders", [])],
            "note": "collision and CAE geometry is the collider prims of the retained source USD; the GLB is a "
                    "visual rendering and cannot stand in for them",
        },
    })
    if not report["source_retained"]:
        report.setdefault("warnings", []).append("the source USD changed during the export; the visual copy may "
                                                 "no longer match it")
    (destination / IMPORT_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # scene.json says which geometry is visual, so a viewer or a solver cannot pick the wrong one by accident
    scene_path = destination / "scene.json"
    manifest = json.loads(scene_path.read_text(encoding="utf-8"))
    manifest["simready"] = {
        "import_report": IMPORT_REPORT, "physics_metadata": report["physics_metadata"],
        "source_usd": str(usd_path), "source_sha256": before[1], "geometry_role": VISUAL_ONLY,
        "physics_authoritative": report["physics_authoritative"],
        "license": report["license"], "visual_lod_is_not_physics": True,
    }
    scene_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return report


def physics_geometry_source(destination: str | Path, *, artifact: str | Path | None = None,
                            prim: str | None = None) -> dict:
    """Where the physics-authoritative geometry of a converted SimReady asset is: the retained source USD prim.

    ``artifact`` is what the caller intends to use as collision / CAE geometry. ``None`` means the retained source;
    a GLB or a ``geometry_lodN.glb`` raises :class:`VisualGeometryError`. ``prim`` narrows it to one collider and
    must name a prim with ``UsdPhysics.CollisionAPI``; a visual mesh prim is refused."""
    destination = Path(destination)
    report_path = destination / IMPORT_REPORT
    if not report_path.is_file():
        raise FileNotFoundError(f"{destination} has no {IMPORT_REPORT}; convert the asset first")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if artifact is not None:
        visual_geometry_guard(artifact)
    source = Path(report["physics_authoritative"]["source_usd"])
    colliders = list(report["physics_authoritative"]["collision_prims"])
    if not source.is_file():
        raise FileNotFoundError(f"the retained source USD is gone: {source}")
    if prim is not None and prim not in colliders:
        raise VisualGeometryError(
            f"{prim} is not a collider of the source stage (colliders: {colliders or 'none'}); a visual prim never "
            "becomes collision or CAE geometry")
    if not colliders:
        raise ValueError("the source stage declares no UsdPhysics.CollisionAPI prim: this asset has no "
                         "physics-authoritative geometry, and the visual mesh is not a substitute for one")
    if prim is None and len(colliders) > 1:
        raise ValueError(f"the asset has {len(colliders)} colliders {colliders}; name one with prim=")
    return {"source_usd": str(source), "prim": prim or colliders[0],
            "collision_prims": colliders, "geometry_role": VISUAL_ONLY,
            "source_sha256": report.get("source_sha256"),
            "source_unchanged": _sha256(source) == report.get("source_sha256"),
            "visual_artifact": str(destination / "geometry.glb")}


__all__ = ["CC_BY_4_0", "CC_BY_4_0_URL", "IMPORT_REPORT", "PHYSICS_METADATA", "VISUAL_ONLY", "VisualGeometryError",
           "attribution_text", "licence_url",
           "export_simready_twin", "import_usd_scene", "inspect_usd", "physics_geometry_source",
           "visual_geometry_guard"]
