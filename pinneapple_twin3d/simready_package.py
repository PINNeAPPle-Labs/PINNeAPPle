"""SimReady package ingestion: packaging manifest, dependency closure, typed physics metadata, validation evidence.

An NVIDIA SimReady asset is a folder. ``com.nvidia.simready.packaging.json`` declares the package (name, version,
vendor, licence) and its assets (USD layers, thumbnail, documentation, textures); the USD layers carry geometry,
the ``UsdPhysics`` schemas (units, colliders, mass and inertia, materials, joints) and -- in NVIDIA's own packages
-- ``physx*``, ``omni*`` and vendor-namespaced attributes that no published schema defines.

This module reads that folder without downloading anything and without flattening it:

* :func:`read_package` parses the manifest. A missing, duplicated or escaping asset is a *finding* in the report,
  never an exception; every manifest key the parser does not map is kept verbatim under ``unknown``.
* :func:`resolve_closure` walks the USD layers -- sublayers, references, payloads and asset-valued attributes such
  as texture files -- and checks that each file the package points at is present and inside the package.
* :func:`read_physics` maps units, collision shapes, mass/inertia, materials and joints into explicit typed
  records; applied schemas and namespaced attributes it does not map are preserved in ``unknown_schemas`` and
  ``unmapped_attributes`` instead of being dropped.
* :func:`validate_package` runs the official OpenUSD validators, probes for the official SimReady validator and
  records the evidence. It never claims compliance: ``compliance_claimed`` is always ``False``.

Nothing here turns visual geometry into simulation geometry: :func:`pinneapple_twin3d.simready_usd.
physics_geometry_source` is the only way back to collision / CAE geometry and it always returns the source USD prim.

``pxr`` (``pip install usd-core``) is needed for the closure and the physics mapping. Without it those two report
``unavailable`` with the reason and the manifest level still works.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .simready import PACKAGE_MANIFEST as MANIFEST_NAME

USD_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")
TEXTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".exr", ".tga", ".tif", ".tiff", ".hdr", ".bmp", ".ktx2", ".dds")
SIMREADY_VALIDATOR_ENV = "PINNEAPPLE_SIMREADY_VALIDATOR"

#: manifest keys this module maps; anything else is preserved under ``SimReadyPackage.unknown``
_PACKAGE_KEYS = {"name", "version", "description", "vendor", "license", "license_url", "author", "authors",
                 "release_date", "keywords", "tags", "id", "title", "thumbnail", "documentation"}
_METADATA_KEYS = {"asset_type", "simready", "capabilities", "category", "tags", "support_level"}
_TOP_KEYS = {"package", "assets", "metadata"}

#: applied API schemas mapped into typed records; every other schema is preserved verbatim
_MAPPED_SCHEMAS = {
    "PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI",
    "PhysicsMaterialAPI", "PhysicsArticulationRootAPI", "PhysicsFilteredPairsAPI", "PhysicsLimitAPI",
    "PhysicsDriveAPI", "MaterialBindingAPI", "CollectionAPI", "SkelRootAPI", "SkelBindingAPI",
}
#: attribute namespaces mapped into typed records (or into the visual/mesh data); the rest are preserved
_MAPPED_PREFIXES = {"physics", "xformOp", "primvars", "material", "inputs", "outputs", "info", "instance",
                    "collection", "token", "apiSchemas", "elementType", "familyName", "subLayers", "specifier"}
_NAMESPACED_SKIP = {"usd", "sdf", "sdr", "skel", "clip", "purpose", "visibility", "kind", "prepend",
                    "limit"}  # limit:* is mapped into JointInfo and kept in unknown_schemas

#: USD joint schemas and the name this module gives them
_JOINT_TYPES = (("PhysicsFixedJoint", "fixed"), ("PhysicsRevoluteJoint", "revolute"),
                ("PhysicsPrismaticJoint", "prismatic"), ("PhysicsSphericalJoint", "spherical"),
                ("PhysicsDistanceJoint", "distance"), ("PhysicsJoint", "joint"))


def _finding(code: str, severity: str, message: str, path: str | Path | None = None) -> Finding:
    return Finding(code, severity, message, "" if path is None else str(path))


@dataclass(frozen=True)
class Finding:
    """One thing worth reporting about a package: ``error`` breaks the closure, ``warning`` is suspicious,
    ``info`` is a fact the reader should know (an unsupported reference, an unmapped schema)."""

    code: str
    severity: str
    message: str
    path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PackageAsset:
    """One file declared by the manifest, resolved against the package root."""

    role: str
    path: str  # as written in the manifest
    kind: str  # "usd" | "texture" | "other" | "unsupported"
    exists: bool
    size_bytes: int | None
    resolved: str  # normalised package-relative path, or the absolute path when it escapes the root

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimReadyPackage:
    """The parsed ``com.nvidia.simready.packaging.json`` of one asset folder."""

    root: Path
    manifest: Path | None = None
    name: str = ""
    version: str = ""
    vendor: str = ""
    license: str = ""
    description: str = ""
    assets: list[PackageAsset] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    unknown: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    @property
    def usd_assets(self) -> list[PackageAsset]:
        return [a for a in self.assets if a.kind == "usd" and a.exists]

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def to_dict(self) -> dict:
        return {
            "root": str(self.root),
            "manifest": None if self.manifest is None else str(self.manifest),
            "name": self.name, "version": self.version, "vendor": self.vendor, "license": self.license,
            "description": self.description,
            "assets": [a.to_dict() for a in self.assets],
            "metadata": _jsonable(self.metadata),
            # the parts of the manifest this module does not read, kept as written (dotted key -> value)
            "unknown": _jsonable(self.unknown),
            "raw": _jsonable(self.raw),
            "findings": [f.to_dict() for f in self.findings],
            "ok": self.ok,
        }


# -- JSON helpers ----------------------------------------------------------
def _jsonable(value: Any) -> Any:
    """USD and JSON values as plain JSON data; anything else as its string form (never silently dropped)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if hasattr(value, "GetReal") and hasattr(value, "GetImaginary"):  # Gf.Quat*
        return {"real": _jsonable(value.GetReal()), "imaginary": _jsonable(value.GetImaginary())}
    if type(value).__name__ == "AssetPath":
        return value.path
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    try:
        return [_jsonable(v) for v in value]  # Vt arrays, Gf vectors and matrices
    except TypeError:
        return str(value)


def _kind(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in USD_SUFFIXES:
        return "usd"
    if suffix in TEXTURE_SUFFIXES:
        return "texture"
    return "other"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# -- 1. the packaging manifest --------------------------------------------
def _flatten_assets(key: str, value: Any, out: list[tuple[str, Any]]) -> None:
    """``{"usd": ["a.usd", "b.usd"], "thumbnail": "t.png"}`` -> ``[("usd", "a.usd"), ...]``; anything that is not
    a path string is kept, so the report can say what it could not read instead of losing it."""
    if isinstance(value, Mapping):
        for sub_key, sub_value in value.items():
            _flatten_assets(f"{key}.{sub_key}" if key else str(sub_key), sub_value, out)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _flatten_assets(key, item, out)
        return
    out.append((key or "asset", value))


def read_package(path: str | Path) -> SimReadyPackage:
    """Parse a SimReady asset folder (or the manifest file itself). Never raises for a broken package."""
    path = Path(path).expanduser()
    findings: list[Finding] = []
    if path.is_dir():
        root, manifest = path, path / MANIFEST_NAME
        if not manifest.is_file():
            candidates = sorted(path.glob("*packaging*.json"))
            manifest = candidates[0] if candidates else manifest
    else:
        root, manifest = path.parent, path
    if not manifest.is_file():
        findings.append(_finding("manifest_missing", "error",
                                 f"no {MANIFEST_NAME} (or any *packaging*.json) in {root}", root))
        return SimReadyPackage(root=root, manifest=None, findings=findings)
    try:
        raw = json.loads(manifest.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        findings.append(_finding("invalid_manifest", "error", f"{manifest.name}: not valid JSON: {exc}", manifest))
        return SimReadyPackage(root=root, manifest=manifest, findings=findings)
    if not isinstance(raw, dict):
        findings.append(_finding("invalid_manifest", "error",
                                 f"{manifest.name}: the document is a {type(raw).__name__}, not an object", manifest))
        return SimReadyPackage(root=root, manifest=manifest, findings=findings)

    package = raw.get("package") if isinstance(raw.get("package"), Mapping) else {}
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {}
    unknowns: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in _TOP_KEYS:
            unknowns[key] = value
    for key, value in package.items():
        if key not in _PACKAGE_KEYS:
            unknowns[f"package.{key}"] = value
    for key, value in metadata.items():
        if key not in _METADATA_KEYS:
            unknowns[f"metadata.{key}"] = value

    readable = lambda v: str(v) if isinstance(v, (str, int, float)) else ""  # noqa: E731
    assets = _read_assets(root, raw.get("assets", {}), unknowns, findings)
    return SimReadyPackage(
        root=root, manifest=manifest,
        name=readable(package.get("name")), version=readable(package.get("version")),
        vendor=readable(package.get("vendor")), license=readable(package.get("license")),
        description=readable(package.get("description")),
        assets=assets, metadata=dict(metadata), unknown=unknowns, raw=raw, findings=findings,
    )


def _read_assets(root: Path, declared: Any, unknowns: dict, findings: list[Finding]) -> list[PackageAsset]:
    entries: list[tuple[str, Any]] = []
    if isinstance(declared, Mapping):
        for role, value in declared.items():
            _flatten_assets(str(role), value, entries)
    elif declared:
        findings.append(_finding("invalid_manifest", "warning",
                                 "the 'assets' block is not an object; nothing could be resolved", root))
        unknowns["assets"] = declared
        return []
    assets: list[PackageAsset] = []
    seen: dict[str, list[tuple[str, str]]] = {}
    root_resolved = root.resolve()
    for role, value in entries:
        if not isinstance(value, str) or not value:
            # a non-path asset entry (a nested object, a count, a boolean): preserved, not interpreted
            unknowns[f"assets.{role}"] = value
            findings.append(_finding("unsupported_asset_entry", "info",
                                     f"asset '{role}' is not a path and was preserved as written", root))
            continue
        candidate = Path(value)
        unsafe = candidate.is_absolute() or ".." in candidate.parts
        resolved_path = (root / candidate)
        inside = True
        try:
            resolved_path.resolve().relative_to(root_resolved)
        except ValueError:
            inside = False
        if unsafe or not inside:
            findings.append(_finding("unsafe_path", "error",
                                     f"asset '{role}' points outside the package: {value}", root))
            assets.append(PackageAsset(role, value, "unsupported", resolved_path.is_file(), None, str(resolved_path)))
            continue
        normalised = os.path.normpath(str(candidate))
        exists = resolved_path.exists()
        assets.append(PackageAsset(role, value, _kind(value), exists,
                                   resolved_path.stat().st_size if resolved_path.is_file() else None, normalised))
        if not exists:
            findings.append(_finding("missing_asset", "error",
                                     f"asset '{role}' is declared but not in the package: {normalised}", root))
        seen.setdefault(normalised, []).append((role, value))
    for normalised, holders in seen.items():
        if len(holders) > 1:
            spellings = ", ".join(f"{role}={value!r}" for role, value in holders)
            findings.append(_finding("duplicate_asset", "warning",
                                     f"{normalised} is declared {len(holders)} times ({spellings})", root))
    return assets


# -- 2. the dependency closure --------------------------------------------
@dataclass
class DependencyClosure:
    """Every file the package's USD layers point at, and what is wrong with the closure."""

    root: Path
    layers: list[str] = field(default_factory=list)
    textures: list[str] = field(default_factory=list)
    other: list[str] = field(default_factory=list)
    edges: dict = field(default_factory=dict)  # parent (package-relative, or "<manifest>") -> children
    findings: list[Finding] = field(default_factory=list)
    walked: bool = True
    unavailable: str | None = None  # why the USD part could not be walked

    @property
    def complete(self) -> bool:
        """True only when the walk happened and nothing in the closure is an error."""
        return self.walked and not any(f.severity == "error" for f in self.findings)

    def to_dict(self) -> dict:
        return {
            "root": str(self.root), "layers": self.layers, "textures": self.textures, "other": self.other,
            "edges": self.edges, "findings": [f.to_dict() for f in self.findings],
            "walked": self.walked, "unavailable": self.unavailable, "complete": self.complete,
            "counts": {"layers": len(self.layers), "textures": len(self.textures), "other": len(self.other)},
        }


def _pxr_sdf():
    try:
        from pxr import Sdf
    except ImportError as exc:
        raise ImportError("the SimReady dependency closure needs OpenUSD: pip install usd-core") from exc
    return Sdf


def _iter_prim_specs(prims) -> Iterator:
    for prim in prims:
        yield prim
        yield from _iter_prim_specs(prim.nameChildren)


def _asset_strings(value: Any) -> Iterator[str]:
    if value is None:
        return
    if type(value).__name__ == "AssetPath":
        if value.path:
            yield str(value.path)
        return
    for item in value:
        yield from _asset_strings(item)


def _layer_dependencies(layer, Sdf) -> list[str]:
    """Authored asset paths of one layer: sublayers, references/payloads and asset-valued attributes."""
    deps: list[str] = []
    for getter in ("subLayerPaths", "GetCompositionAssetDependencies", "GetExternalReferences"):
        try:
            value = getattr(layer, getter)
            value = value() if callable(value) else value
            deps.extend(str(x) for x in value)
        except Exception:  # noqa: BLE001 - a layer feature this build lacks must not stop the walk
            continue
    is_asset = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    for prim in _iter_prim_specs(layer.rootPrims):
        for prop in prim.properties:
            # relationships have no typeName; only attribute specs can hold an asset path
            if getattr(prop, "typeName", None) not in is_asset:
                continue
            deps.extend(_asset_strings(prop.default))
    ordered: list[str] = []
    for dep in deps:
        if dep not in ordered:
            ordered.append(dep)
    return ordered


def _anchor(layer, dep: str) -> Path | None:
    """A layer dependency anchored to the file that authored it; ``None`` for a non-file reference."""
    if "://" in dep or dep.startswith("anon:") or "[" in dep:  # URI, in-memory or usdz-internal
        return None
    path = Path(dep)
    if path.is_absolute():
        return Path(os.path.normpath(str(path)))
    base = getattr(layer, "realPath", "") or layer.identifier
    return Path(os.path.normpath(str(Path(base).parent / path)))


def _spelling(layer, dep: str) -> str:
    """How a layer names a dependency, normalised against the layer itself.

    OpenUSD's composition API reports some dependencies already resolved to an absolute path; without this the
    same file would look like two references and every package would report a duplicate."""
    anchored = _anchor(layer, dep)
    if anchored is None:
        return dep
    base = Path(getattr(layer, "realPath", "") or layer.identifier).parent
    try:
        return os.path.normpath(os.path.relpath(str(anchored), str(base)))
    except ValueError:  # different drive on Windows
        return str(anchored)


def resolve_closure(package: SimReadyPackage, *, max_layers: int = 500,
                    hash_limit_bytes: int = 64 << 20) -> DependencyClosure:
    """Walk the package's USD layers and verify that every referenced file is present and inside the package.

    The walk includes sublayers, references, payloads and asset-valued attributes (textures, clip files), so a
    texture the manifest never mentions is still part of the closure. Findings, not exceptions: a missing file, a
    file outside the package, two files with identical content, a file named two ways and a layer that will not
    open are all reported."""
    try:
        Sdf = _pxr_sdf()
    except ImportError as exc:
        declared = [a.resolved for a in package.usd_assets]
        return DependencyClosure(root=package.root, layers=declared, findings=list(package.findings),
                                 walked=False, unavailable=str(exc))
    root_resolved = package.root.resolve()
    closure = DependencyClosure(root=package.root, findings=list(package.findings))
    queue: list[tuple[Path, str]] = []
    for asset in package.usd_assets:
        queue.append((package.root / asset.resolved, "<manifest>"))
        closure.edges.setdefault("<manifest>", []).append(asset.resolved)
    seen: dict[Path, str] = {}
    spellings: dict[Path, set[str]] = {}
    files: dict[Path, tuple[str, str]] = {}  # resolved file -> (parent, spelling) for the duplicate checks
    for asset in package.assets:  # declared files count for the duplicate check even when no layer reaches them
        if asset.exists and not asset.path.startswith("/") and ".." not in Path(asset.resolved).parts:
            files.setdefault(Path(os.path.normpath(str(package.root / asset.resolved))), ("<manifest>", asset.resolved))
    while queue:
        path, parent = queue.pop(0)
        if len(seen) >= max_layers:
            closure.findings.append(_finding("closure_truncated", "error",
                                             f"stopped after {max_layers} layers; raise max_layers to walk it all",
                                             path))
            break
        normalised = Path(os.path.normpath(str(path)))
        if normalised in seen:
            continue
        try:
            path.resolve().relative_to(root_resolved)
            inside = True
        except ValueError:
            inside = False
        if not inside:
            closure.findings.append(_finding("outside_package", "warning",
                                             f"a layer reaches outside the package: {normalised}", normalised))
        seen[normalised] = parent
        files.setdefault(normalised, (parent, _rel(package.root, normalised)))
        layer = Sdf.Layer.FindOrOpen(str(normalised))
        if layer is None:
            closure.findings.append(_finding("unreadable_layer", "error",
                                             f"OpenUSD cannot open this layer: {normalised}", normalised))
            closure.layers.append(_rel(package.root, normalised))
            continue
        closure.layers.append(_rel(package.root, normalised))
        parent_rel = _rel(package.root, normalised)
        for dep in _layer_dependencies(layer, Sdf):
            target = _anchor(layer, dep)
            if target is None:
                closure.findings.append(_finding(
                    "unsupported_reference", "info",
                    f"{parent_rel} references {dep!r} (URI or package-internal; not checked)", normalised))
                closure.other.append(dep)
                continue
            relative = _rel(package.root, target)
            closure.edges.setdefault(parent_rel, []).append(relative)
            kind = _kind(str(target))
            bucket = closure.textures if kind == "texture" else closure.other if kind != "usd" else None
            if bucket is not None and relative not in bucket:
                bucket.append(relative)
            if not target.exists():
                closure.findings.append(_finding("missing_asset", "error",
                                                 f"{parent_rel} references a file that is not there: {relative}",
                                                 target))
                continue
            spellings.setdefault(target, set()).add(_spelling(layer, dep))
            files.setdefault(Path(os.path.normpath(str(target))), (parent_rel, relative))
            if kind == "usd":
                queue.append((target, parent_rel))
    for path, names in spellings.items():
        if len(names) > 1:
            closure.findings.append(_finding(
                "duplicate_asset", "warning",
                f"{_rel(package.root, path)} is named {len(names)} ways inside the package: "
                + ", ".join(sorted(repr(n) for n in names)), path))
    by_content: dict[str, list[str]] = {}
    for path, (_, relative) in files.items():
        if not path.is_file() or path.stat().st_size > hash_limit_bytes:
            continue
        by_content.setdefault(_sha256(path), []).append(relative)
    for digest, same in by_content.items():
        if len(same) > 1:
            closure.findings.append(_finding(
                "duplicate_asset", "warning",
                f"{len(same)} files hold identical bytes ({digest[:12]}...): {', '.join(sorted(same))}"))
    closure.layers = _unique(closure.layers)
    closure.textures = _unique(closure.textures)
    closure.other = _unique(closure.other)
    return closure


def _unique(items: list[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def _rel(root: Path, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


# -- 3. typed physics metadata --------------------------------------------
@dataclass(frozen=True)
class StageUnits:
    """The stage's units, with the two conversions every numeric physics value needs."""

    meters_per_unit: float = 1.0
    kilograms_per_unit: float = 1.0
    up_axis: str = "Y"

    def to_meters(self, value):
        return None if value is None else float(value) * self.meters_per_unit

    def to_kg(self, value):
        return None if value is None else float(value) * self.kilograms_per_unit

    def vec_to_meters(self, value):
        return None if value is None else tuple(float(v) * self.meters_per_unit for v in value)


@dataclass(frozen=True)
class ColliderInfo:
    prim: str
    approximation: str | None
    enabled: bool
    material: str | None  # target of ``material:binding:physics``

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BodyInfo:
    prim: str
    mass_kg: float | None
    density_kg_m3: float | None
    center_of_mass_m: tuple | None
    diagonal_inertia_kg_m2: tuple | None
    principal_axes: tuple | None
    kinematic: bool
    velocity_m_s: tuple | None
    angular_velocity_deg_s: tuple | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class JointInfo:
    prim: str
    joint_type: str
    body0: str | None
    body1: str | None
    axis: str | None
    dof: str | None
    lower_limit: float | None
    upper_limit: float | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MaterialInfo:
    prim: str
    static_friction: float | None
    dynamic_friction: float | None
    restitution: float | None
    density_kg_m3: float | None
    bound_to: tuple = ()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PhysicsMetadata:
    """What a SimReady stage says about physics, typed and unit-converted, plus everything left unmapped."""

    source: str
    units: StageUnits
    colliders: list[ColliderInfo] = field(default_factory=list)
    bodies: list[BodyInfo] = field(default_factory=list)
    joints: list[JointInfo] = field(default_factory=list)
    materials: list[MaterialInfo] = field(default_factory=list)
    physics_scene: dict | None = None
    unknown_schemas: dict = field(default_factory=dict)  # prim -> applied schemas this module does not map
    unmapped_attributes: dict = field(default_factory=dict)  # prim -> name -> verbatim value
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source, "units": asdict(self.units),
            "colliders": [c.to_dict() for c in self.colliders],
            "bodies": [b.to_dict() for b in self.bodies],
            "joints": [j.to_dict() for j in self.joints],
            "materials": [m.to_dict() for m in self.materials],
            "physics_scene": _jsonable(self.physics_scene),
            # kept verbatim: no published schema covers these, so they are reported, not reinterpreted
            "unknown_schemas": _jsonable(self.unknown_schemas),
            "unmapped_attributes": _jsonable(self.unmapped_attributes),
            "findings": [f.to_dict() for f in self.findings],
        }

    def collider_for(self, prim: str) -> ColliderInfo | None:
        return next((c for c in self.colliders if c.prim == prim), None)

    def apply_to_scene(self, scene, *, names: Mapping[str, str] | None = None) -> list[str]:
        """Write the mapped bodies, colliders and materials onto a Twin3D :class:`~pinneapple_twin3d.Scene`.

        ``names`` maps a USD prim path to the part name the scene holds (default: the convention
        :func:`pinneapple_twin3d.simready_usd.import_usd_scene` uses, ``/World/body`` -> ``World__body``). Mass,
        centre of mass, kinematic, collider flag, approximation and the bound physics material all go through
        ``Scene.add_physics``, so ``Scene.export(usd=True)`` writes a stage OpenUSD itself reads as the same bodies.
        ``joints`` have no Twin3D equivalent and are reported as not applied; neither is anything invented."""
        from .scene import PhysicsMaterial
        materials = {m.prim: m for m in self.materials}
        default_name = lambda prim: prim.strip("/").replace("/", "__")  # noqa: E731
        part_names = {p.name for p in scene.parts}
        body_index = {b.prim: b for b in self.bodies}
        collider_index = {c.prim: c for c in self.colliders}
        applied: list[str] = []
        for prim in dict.fromkeys([*body_index, *collider_index]):
            part = (names or {}).get(prim) or default_name(prim)
            if part not in part_names:
                self.findings.append(_finding("no_visual_part", "info",
                                              f"{prim} has no mesh in the converted scene; its physics was not "
                                              f"applied to '{part}'", prim))
                continue
            body = body_index.get(prim)
            collider = collider_index.get(prim)
            approximation = (collider.approximation if collider is not None else None) or "convexHull"
            if approximation not in scene._APPROX:
                self.findings.append(_finding("approximation_not_supported", "warning",
                                              f"{prim}: approximation {approximation!r} is not a Twin3D one; "
                                              "convexHull written instead", prim))
                approximation = "convexHull"
            material = None
            material_info = materials.get(collider.material) if collider is not None else None
            if material_info is not None:
                material = PhysicsMaterial(
                    name=material_info.prim.strip("/").replace("/", "_"),
                    static_friction=material_info.static_friction if material_info.static_friction is not None else 0.5,
                    dynamic_friction=material_info.dynamic_friction if material_info.dynamic_friction is not None
                    else 0.5,
                    restitution=material_info.restitution if material_info.restitution is not None else 0.0,
                    density=material_info.density_kg_m3,
                )
            scene.add_physics(
                part, rigid_body=body is not None, collider=collider is not None,
                kinematic=bool(body.kinematic) if body else False,
                mass=body.mass_kg if body else None,
                density=(body.density_kg_m3 if body else None),
                center_of_mass=body.center_of_mass_m if body and body.center_of_mass_m else None,
                approximation=approximation, material=material,
                velocity=body.velocity_m_s if body else None,
                angular_velocity=body.angular_velocity_deg_s if body else None,
            )
            applied.append(part)
        if self.joints:
            self.findings.append(_finding(
                "joints_not_applied", "info",
                f"{len(self.joints)} joint(s) stay in the source USD: a Twin3D scene has no joint, and they are "
                "not approximated by one"))
        return applied


def _attr(api, name: str):
    getter = getattr(api, name, None)
    if getter is None:
        return None
    try:
        attribute = getter()
    except Exception:  # noqa: BLE001 - an optional schema attribute this build does not expose
        return None
    if attribute is None or not attribute.HasAuthoredValue():
        return None
    return attribute.Get()


def _vec(value) -> tuple | None:
    return None if value is None else tuple(float(v) for v in value)


def _quat_or_vec(value) -> tuple | None:
    """``physics:principalAxes`` is a quaternion; vectors stay vectors. Both become a JSON tuple."""
    if value is None:
        return None
    if hasattr(value, "GetReal"):
        return (float(value.GetReal()), *(float(c) for c in value.GetImaginary()))
    return _vec(value)


def read_physics(source: str | Path | Any) -> PhysicsMetadata:
    """Map a stage's ``UsdPhysics`` data into typed, unit-converted records.

    ``source`` is a USD file or an already open ``Usd.Stage``. Values are converted with the stage's
    ``metersPerUnit`` / ``kilogramsPerUnit``, so ``mass_kg`` and ``center_of_mass_m`` are SI whatever the stage
    authored. Joint limits stay in the degrees the USD joint authored them in (``degrees`` in the record name is
    the only claim made). Schemas and attributes that are not mapped are preserved."""
    try:
        from pxr import Usd, UsdPhysics, UsdShade  # noqa: F401
    except ImportError as exc:
        raise ImportError("reading SimReady physics metadata needs OpenUSD: pip install usd-core") from exc
    stage = _open_stage(source, Usd)
    units = StageUnits(
        meters_per_unit=float(_stage_number(Usd, stage, "metersPerUnit", "GetStageMetersPerUnit") or 1.0),
        kilograms_per_unit=float(_stage_number(Usd, stage, "kilogramsPerUnit", "GetStageKilogramsPerUnit") or 1.0),
        up_axis=str(_up_axis(stage)),
    )
    if units.meters_per_unit <= 0:
        units = StageUnits(abs(units.meters_per_unit) or 1.0, units.kilograms_per_unit, units.up_axis)
    meta = PhysicsMetadata(source=_stage_name(stage), units=units)
    known_schemas = {name for name in dir(UsdPhysics) if name.endswith("API")}
    joint_types = dict(_JOINT_TYPES)
    bound_to: dict[str, list[str]] = {}  # physics material prim -> colliders that bind it
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        _collect_unknowns(prim, path, known_schemas, meta)
        target = _physics_material_target(prim)
        if target is not None:
            bound_to.setdefault(target, []).append(path)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            meta.colliders.append(ColliderInfo(
                prim=path,
                approximation=_attr(UsdPhysics.MeshCollisionAPI(prim), "GetApproximationAttr"),
                enabled=bool(_attr(UsdPhysics.CollisionAPI(prim), "GetCollisionEnabledAttr") is not False),
                material=target,
            ))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            meta.bodies.append(_body(prim, path, units, UsdPhysics))
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            meta.materials.append(_material(prim, path, units, UsdPhysics, bound_to.get(path, [])))
        joint_type = joint_types.get(prim.GetTypeName())
        if joint_type:
            meta.joints.append(_joint(prim, path, joint_type, UsdPhysics))
        if prim.GetTypeName() == "PhysicsScene":
            meta.physics_scene = _physics_scene(prim)
    _check_physics(meta, stage)
    return meta


def _open_stage(source, Usd):
    if isinstance(source, (str, os.PathLike)):
        stage = Usd.Stage.Open(os.fspath(source))
        if stage is None:
            raise ValueError(f"cannot open USD stage: {source}")
        return stage
    return source


def _stage_name(stage) -> str:
    try:
        return str(stage.GetRootLayer().realPath or stage.GetRootLayer().identifier)
    except Exception:  # noqa: BLE001
        return ""


def _stage_number(Usd, stage, key: str, getter: str) -> float | None:
    try:
        fn = getattr(Usd, getter, None)
        if fn is not None:
            return float(fn(stage))
        value = stage.GetMetadata(key)
        return None if value is None else float(value)
    except Exception:  # noqa: BLE001
        return None


def _up_axis(stage) -> str:
    try:
        from pxr import UsdGeom
        return str(UsdGeom.GetStageUpAxis(stage))
    except Exception:  # noqa: BLE001
        return str(stage.GetMetadata("upAxis") or "Y")


def _physics_material_target(prim) -> str | None:
    rel = prim.GetRelationship("material:binding:physics")
    if rel is None:
        return None
    targets = rel.GetTargets()
    return str(targets[0]) if targets else None


def _authored_schemas(prim) -> list[str]:
    """Every api schema a prim names, registered or not.

    ``GetAppliedSchemas()`` only lists schemas this build of OpenUSD knows, and NVIDIA's own packages author
    ``PhysxSchema:*`` schemas that plain ``usd-core`` does not register -- reading the authored ``apiSchemas``
    metadata as well is what keeps them from being dropped."""
    names = [str(s) for s in prim.GetAppliedSchemas()]
    authored = prim.GetMetadata("apiSchemas")
    # Sdf.TokenListOp: prependedItems / explicitItems / appendedItems are the lists the composition keeps
    for attribute in ("prependedItems", "explicitItems", "appendedItems", "addedItems"):
        try:
            names.extend(str(s) for s in (getattr(authored, attribute, None) or []))
        except Exception:  # noqa: BLE001 - a metadata flavour this build does not expose
            continue
    ordered: list[str] = []
    for name in names:
        if name not in ordered:
            ordered.append(name)
    return ordered


def _is_known_schema(schema: str, known_schemas: set[str]) -> bool:
    """Know a schema by its name, or by the name in front of an instance name (``PhysicsLimitAPI:rotY``).

    ``PhysxSchema:PhysicsRigidBodyAPI`` is *not* known by this rule: only the tail of its name matches a physics
    schema, and the namespace in front of it belongs to a runtime this library does not have."""
    if schema in known_schemas or schema in _MAPPED_SCHEMAS:
        return True
    base = schema.rsplit(":", 1)[0] if ":" in schema else schema
    return base in known_schemas or base in _MAPPED_SCHEMAS


def _collect_unknowns(prim, path: str, known_schemas: set[str], meta: PhysicsMetadata) -> None:
    schemas = [s for s in _authored_schemas(prim) if not _is_known_schema(s, known_schemas)]
    if schemas:
        meta.unknown_schemas[path] = schemas
    extras: dict[str, Any] = {}
    for attribute in prim.GetAttributes():
        name = attribute.GetName()
        prefix = name.split(":", 1)[0] if ":" in name else ""
        if not prefix or prefix in _MAPPED_PREFIXES or prefix in _NAMESPACED_SKIP:
            continue
        # a vendor-namespaced attribute (physxRigidBody:*, omni:*, simready:*): preserved, not interpreted
        extras[name] = _jsonable(attribute.Get())
    if extras:
        meta.unmapped_attributes[path] = extras


def _body(prim, path: str, units: StageUnits, UsdPhysics) -> BodyInfo:
    api = UsdPhysics.RigidBodyAPI(prim)
    mass_api = UsdPhysics.MassAPI(prim)
    return BodyInfo(
        prim=path,
        mass_kg=None if not mass_api else units.to_kg(_attr(mass_api, "GetMassAttr")),
        density_kg_m3=None if not mass_api else units.to_kg(_attr(mass_api, "GetDensityAttr")),
        center_of_mass_m=units.vec_to_meters(_attr(mass_api, "GetCenterOfMassAttr")) if mass_api else None,
        diagonal_inertia_kg_m2=(None if not mass_api else _inertia(units, _attr(mass_api, "GetDiagonalInertiaAttr"))),
        principal_axes=_quat_or_vec(_attr(mass_api, "GetPrincipalAxesAttr")) if mass_api else None,
        kinematic=bool(_attr(api, "GetKinematicEnabledAttr") is True),
        velocity_m_s=units.vec_to_meters(_attr(api, "GetVelocityAttr")),
        angular_velocity_deg_s=_vec(_attr(api, "GetAngularVelocityAttr")),
    )


def _inertia(units: StageUnits, value) -> tuple | None:
    """Inertia scales with mass x length^2: the diagonal inertia in kg m^2."""
    if value is None:
        return None
    factor = units.kilograms_per_unit * units.meters_per_unit ** 2
    return tuple(float(v) * factor for v in value)


def _material(prim, path: str, units: StageUnits, UsdPhysics, bound_to: list[str]) -> MaterialInfo:
    api = UsdPhysics.MaterialAPI(prim)
    return MaterialInfo(
        prim=path,
        static_friction=_optional_float(_attr(api, "GetStaticFrictionAttr")),
        dynamic_friction=_optional_float(_attr(api, "GetDynamicFrictionAttr")),
        restitution=_optional_float(_attr(api, "GetRestitutionAttr")),
        density_kg_m3=units.to_kg(_attr(api, "GetDensityAttr")),
        bound_to=tuple(bound_to),
    )


def _optional_float(value) -> float | None:
    return None if value is None else float(value)


def _joint(prim, path: str, joint_type: str, UsdPhysics) -> JointInfo:
    joint = UsdPhysics.Joint(prim)
    axis = None
    dof = None
    if joint_type in ("revolute", "prismatic"):
        axis = _attr(UsdPhysics.RevoluteJoint(prim) if joint_type == "revolute"
                     else UsdPhysics.PrismaticJoint(prim), "GetAxisAttr")
        axis = None if axis is None else str(axis)
        base = "rot" if joint_type == "revolute" else "trans"
        dof = f"{base}{axis or 'X'}"
    lower = upper = None
    if dof is not None:
        limit = UsdPhysics.LimitAPI(prim, dof)
        if limit:
            lower = _optional_float(_attr(limit, "GetLowAttr"))
            upper = _optional_float(_attr(limit, "GetHighAttr"))
    bodies = []
    for rel_name in ("GetBody0Rel", "GetBody1Rel"):
        getter = getattr(joint, rel_name, None)
        rel = None if getter is None else getter()
        targets = [] if rel is None else rel.GetTargets()
        bodies.append(str(targets[0]) if targets else None)
    return JointInfo(prim=path, joint_type=joint_type, body0=bodies[0], body1=bodies[1], axis=axis, dof=dof,
                     lower_limit=lower, upper_limit=upper)


def _physics_scene(prim) -> dict:
    direction = prim.GetAttribute("physics:gravityDirection")
    magnitude = prim.GetAttribute("physics:gravityMagnitude")
    direction = None if direction is None or not direction.HasAuthoredValue() else _vec(direction.Get())
    magnitude = (None if magnitude is None or not magnitude.HasAuthoredValue() else float(magnitude.Get()))
    gravity = None
    if direction is not None and magnitude is not None:
        norm = float(np.linalg.norm(direction)) or 1.0
        gravity = tuple(float(c) / norm * magnitude for c in direction)
    return {"prim": str(prim.GetPath()), "gravity_direction": direction,
            "gravity_magnitude": magnitude, "gravity_m_s2": gravity}


def _check_physics(meta: PhysicsMetadata, stage) -> None:
    """Our own checks on the mapped data: reported as findings, never as a compliance verdict."""
    for body in meta.bodies:
        if body.mass_kg is not None and body.mass_kg <= 0:
            meta.findings.append(_finding("invalid_mass", "error",
                                          f"{body.prim}: mass is {body.mass_kg} kg", body.prim))
        if body.density_kg_m3 is not None and body.density_kg_m3 <= 0:
            meta.findings.append(_finding("invalid_density", "error",
                                          f"{body.prim}: density is {body.density_kg_m3} kg/m^3", body.prim))
        if body.mass_kg is None and body.density_kg_m3 is None:
            meta.findings.append(_finding("mass_not_authored", "info",
                                          f"{body.prim}: neither mass nor density is authored; an engine would "
                                          "derive it from the collision volume", body.prim))
    prims = {str(p.GetPath()) for p in stage.Traverse()}
    for joint in meta.joints:
        for body in (joint.body0, joint.body1):
            if body and body != "" and body not in prims:
                meta.findings.append(_finding("joint_body_missing", "error",
                                              f"{joint.prim}: joint target {body} does not exist", joint.prim))
        if joint.prim and joint.body0 and joint.body1 and joint.body0 == joint.body1:
            meta.findings.append(_finding("joint_self_reference", "warning",
                                          f"{joint.prim}: body0 and body1 are the same prim", joint.prim))
    for collider in meta.colliders:
        if collider.approximation is None:
            meta.findings.append(_finding("approximation_not_authored", "info",
                                          f"{collider.prim}: no physics:approximation; an engine will pick one",
                                          collider.prim))
        if collider.material is not None and collider.material not in prims:
            meta.findings.append(_finding("material_missing", "error",
                                          f"{collider.prim}: bound physics material {collider.material} does not "
                                          "exist", collider.prim))
    if meta.unknown_schemas:
        names = sorted({s for schemas in meta.unknown_schemas.values() for s in schemas})
        meta.findings.append(_finding("unknown_schema_preserved", "info",
                                      f"applied schemas not mapped, kept verbatim in unknown_schemas: "
                                      f"{', '.join(names)}"))


# -- 4. validation evidence ------------------------------------------------
@dataclass
class ValidationEvidence:
    """What was actually run on a package, and what was not. ``compliance_claimed`` is always ``False``."""

    package: dict
    closure: dict | None = None
    physics: dict | None = None
    openusd: dict = field(default_factory=dict)
    simready: dict = field(default_factory=dict)
    checks: list[dict] = field(default_factory=list)
    compliance_claimed: bool = False
    note: str = ("PINNeAPPle runs the official OpenUSD validators and its own structural checks. A SimReady "
                 "profile passes only when the official SimReady validator ran and reported no error; nothing "
                 "here is a statement of SimReady compliance.")

    def to_dict(self) -> dict:
        return asdict(self)


def openusd_validation(stage) -> dict:
    """The validators OpenUSD itself registers (``pxr.UsdValidation``), or the legacy ``UsdUtils.ComplianceChecker``
    on builds without it. Same contract as ``pinneapple_tools.nvidia.omniverse.usd_validators``."""
    try:
        from pxr import UsdValidation
    except ImportError:
        UsdValidation = None
    if UsdValidation is not None:
        try:
            registry = UsdValidation.ValidationRegistry()
            validators = registry.GetOrLoadAllValidators()
            errors = UsdValidation.ValidationContext(validators).Validate(stage)
            return {"run": True, "engine": "pxr.UsdValidation",
                    "validators": sorted(v.GetMetadata().name for v in validators),
                    "errors": [{"validator": e.GetValidator().GetMetadata().name if e.GetValidator() else "",
                                "type": str(e.GetType()).rsplit(".", 1)[-1], "message": e.GetMessage()}
                               for e in errors]}
        except Exception as exc:  # noqa: BLE001 - a validator may fail on a stage it cannot read
            return {"run": False, "engine": "pxr.UsdValidation", "why": f"{type(exc).__name__}: {exc}"}
    try:  # pragma: no cover - older USD builds
        from pxr import UsdUtils
        checker = UsdUtils.ComplianceChecker(rootPackageOnly=False, skipVariants=False)
        checker.CheckCompliance(stage.GetRootLayer().realPath)
        return {"run": True, "engine": "UsdUtils.ComplianceChecker", "validators": [],
                "errors": [{"validator": "ComplianceChecker", "type": "Error", "message": m}
                           for m in checker.GetErrors()]}
    except Exception as exc:  # noqa: BLE001
        return {"run": False, "why": f"{type(exc).__name__}: {exc}"}


def simready_validator_available(env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """Is an official SimReady validator installed here? Returns ``(available, how_or_why_not)``.

    The official profiles ship with NVIDIA's Omniverse Kit ``omni.simready`` extension; there is no pip package.
    A standalone validator CLI can be pointed at with ``PINNEAPPLE_SIMREADY_VALIDATOR``."""
    environ = os.environ if env is None else env
    cli = environ.get(SIMREADY_VALIDATOR_ENV)
    if cli:
        found = shutil.which(cli) or (cli if Path(cli).is_file() else None)
        if found:
            return True, f"CLI {found} (${SIMREADY_VALIDATOR_ENV})"
        return False, f"${SIMREADY_VALIDATOR_ENV}={cli!r} is not an executable file"
    for module in ("omni.simready", "omni.kit.app", "simready"):
        try:
            if importlib.util.find_spec(module) is not None:
                return True, f"python module {module}"
        except (ImportError, ValueError, ModuleNotFoundError):
            continue
    return False, ("no SimReady Foundation validator in this environment: the official profiles ship with the "
                   "NVIDIA Omniverse Kit omni.simready extension (no pip package); a standalone validator CLI can "
                   f"be named with ${SIMREADY_VALIDATOR_ENV}")


def run_simready_profile(stage_path: str | Path, cli: str | None = None, *, timeout: int = 600) -> dict:
    """Run the official SimReady validator on ``stage_path`` when one is installed, and record what it said.

    Without a validator this returns ``{"run": False, "reason": ...}`` -- an honest "not available here", never a
    pass. A validator that exits non-zero is a failure, and the exit code and output are kept as the evidence."""
    available, how = simready_validator_available()
    if not available:
        return {"run": False, "reason": how, "compliant": None}
    command = (cli or os.environ[SIMREADY_VALIDATOR_ENV]).split()
    try:
        result = subprocess.run([*command, str(stage_path)], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"run": False, "reason": f"{type(exc).__name__}: {exc}", "compliant": None}
    return {"run": True, "validator": how, "returncode": result.returncode,
            "compliant": result.returncode == 0,
            "stdout": result.stdout[-8000:], "stderr": result.stderr[-8000:]}


def validate_package(package: SimReadyPackage, *, closure: DependencyClosure | None = None,
                     physics: PhysicsMetadata | None = None, evidence_path: str | Path | None = None,
                     run_profile: bool = True, timeout: int = 600) -> ValidationEvidence:
    """Validate one package and (optionally) persist the evidence next to it.

    Three separate verdicts, never merged into a compliance claim: ``openusd`` (official OpenUSD validators, really
    run here), ``simready`` (the official profile, run only if a validator is installed) and ``checks`` (our own
    structural checks on manifest, closure and physics). ``physics`` is read from the package's first USD layer when
    it is not given."""
    closure = resolve_closure(package) if closure is None else closure
    openusd: dict = {"run": False, "why": "the package has no USD layer to validate"}
    physics_note = None
    if package.usd_assets:
        from pxr import Usd
        layer_path = package.root / package.usd_assets[0].resolved
        stage = Usd.Stage.Open(str(layer_path))
        if stage is None:
            openusd = {"run": False, "why": f"{package.usd_assets[0].resolved} does not open"}
        else:
            openusd = openusd_validation(stage)
        if physics is None:
            try:
                physics = read_physics(layer_path)
            except (ImportError, ValueError) as exc:
                physics_note = f"physics metadata not read: {exc}"
    profiles = run_simready_profile(package.root / package.usd_assets[0].resolved, timeout=timeout) \
        if (run_profile and package.usd_assets) else {"run": False, "reason": "no USD layer in the package"}
    evidence = ValidationEvidence(
        package=package.to_dict(), closure=closure.to_dict(),
        physics=None if physics is None else physics.to_dict(),
        openusd=_jsonable(openusd), simready=_jsonable(profiles),
        checks=_structural_checks(package, closure, physics),
    )
    if physics_note is not None:
        evidence.checks.append({"check": "physics metadata read", "ok": False, "detail": physics_note})
    if evidence_path is not None:
        write_evidence(evidence, evidence_path)
    return evidence


def _structural_checks(package: SimReadyPackage, closure: DependencyClosure,
                       physics: PhysicsMetadata | None) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    add("manifest present", package.manifest is not None,
        "com.nvidia.simready.packaging.json found" if package.manifest else "no packaging manifest")
    add("package has a USD layer", bool(package.usd_assets),
        f"{len(package.usd_assets)} USD asset(s)" if package.usd_assets else "the manifest declares no USD asset")
    errors = [f for f in closure.findings if f.severity == "error"]
    add("dependency closure complete", closure.complete,
        "every referenced file is present and inside the package" if closure.complete
        else f"{len(errors)} error(s): " + "; ".join(f"{f.code}: {f.message}" for f in errors[:5]))
    add("original assets retained", all(a.exists for a in package.assets if a.kind in ("usd", "texture")),
        "the declared USD layers and textures are on disk")
    add("license declared", bool(package.license),
        package.license or "the manifest declares no licence; check the package metadata before redistribution")
    if physics is not None:
        physical_errors = [f for f in physics.findings if f.severity == "error"]
        add("physics metadata consistent", not physical_errors,
            "no error in the mapped physics data" if not physical_errors
            else "; ".join(f.message for f in physical_errors[:5]))
        add("collision geometry declared", bool(physics.colliders),
            f"{len(physics.colliders)} collider(s)" if physics.colliders else
            "no UsdPhysics.CollisionAPI: this asset is visual only")
    return checks


def write_evidence(evidence: ValidationEvidence, path: str | Path) -> Path:
    """Persist the evidence as JSON, so the next reader sees what ran and on which bytes."""
    path = Path(path)
    if path.is_dir() or path.suffix == "":
        path = path / "simready_validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = evidence.to_dict()
    payload["assets_sha256"] = {
        a["resolved"]: _sha256(Path(evidence.package["root"]) / a["resolved"])
        for a in evidence.package["assets"] if a["exists"] and a["kind"] in ("usd", "texture")
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def inspect_package(path: str | Path, *, evidence_dir: str | Path | None = None, validate: bool = True,
                    max_layers: int = 500) -> dict:
    """Manifest + closure + physics metadata (+ validation evidence) for one asset folder, as one report."""
    package = read_package(path)
    closure = resolve_closure(package, max_layers=max_layers)
    physics = None
    if package.usd_assets:
        try:
            physics = read_physics(package.root / package.usd_assets[0].resolved)
        except (ImportError, ValueError) as exc:
            closure.findings.append(_finding("physics_unavailable", "warning", f"physics metadata not read: {exc}"))
    evidence = (validate_package(package, closure=closure, physics=physics,
                                 evidence_path=(Path(evidence_dir) if evidence_dir else None))
                if validate else None)
    return {
        "package": package.to_dict(), "closure": closure.to_dict(),
        "physics": None if physics is None else physics.to_dict(),
        "validation": None if evidence is None else evidence.to_dict(),
        "ok": package.ok and closure.complete,
    }


__all__ = [
    "MANIFEST_NAME", "SIMREADY_VALIDATOR_ENV", "BodyInfo", "ColliderInfo", "DependencyClosure", "Finding",
    "JointInfo", "MaterialInfo", "PackageAsset", "PhysicsMetadata", "SimReadyPackage", "StageUnits",
    "ValidationEvidence", "inspect_package", "openusd_validation", "read_package", "read_physics",
    "resolve_closure", "run_simready_profile", "simready_validator_available", "validate_package",
    "write_evidence",
]
