"""Native conjugate heat-transfer execution on explicit static regions.

Reuses strict OpenFOAM staging, native command execution and volume-field
extraction, plus the existing CHT mapped-boundary and mesh-verdict parsers.
This accepts audited prepared native cases, not uploaded arbitrary files or
a generic PDE translator. Fluid and solid region samples remain distinct.
"""
from __future__ import annotations

import hashlib
import math
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from pinneapple_systems.process_components.cht_execution import mesh_verdict
from pinneapple_systems.process_components.cht_interfaces import read_boundary

from ..generic_contract import SimulationError
from .ascii_surface_flux import _blocks, _entry, _read_boundary_patches, _scalar_list
from .binary_reader import read_header
from .native_case import (
    _MESH_FILES,
    _NAME,
    NativeField,
    NativeOpenFOAMResult,
    _native_times,
    _read_vol,
    _run,
    _stage_inputs,
    _validate_control,
)
from .planar_mesh import _faces, _labels, _points, planar_cell_geometry


@dataclass(frozen=True)
class ScalarPatchRequest:
    """Explicit volume-scalar or integrated-surface-scalar patch request."""

    field: str
    patch: str
    kind: Literal["volScalarField", "surfaceScalarField"]
    dimensions: tuple[float, ...]

    def __post_init__(self):
        if not _NAME.fullmatch(self.field) or not _NAME.fullmatch(self.patch):
            raise ValueError("field and patch must have simple OpenFOAM names")
        if self.kind not in {"volScalarField", "surfaceScalarField"}:
            raise ValueError("unsupported patch scalar type")
        if len(self.dimensions) != 7 or not all(math.isfinite(v) for v in self.dimensions):
            raise ValueError("seven finite SI dimension exponents required")


@dataclass(frozen=True)
class RegionRequest:
    name: str
    kind: Literal["fluid", "solid"]
    fields: tuple[NativeField, ...]
    patches: tuple[ScalarPatchRequest, ...] = ()

    def __post_init__(self):
        if not _NAME.fullmatch(self.name) or self.kind not in {"fluid", "solid"}:
            raise ValueError("invalid explicit region name or kind")
        if not self.fields or len({f.name for f in self.fields}) != len(self.fields):
            raise ValueError("each region requires unique volume fields")
        if len({(p.field, p.patch) for p in self.patches}) != len(self.patches):
            raise ValueError("duplicate patch requests")


@dataclass(frozen=True)
class MultiRegionCHTConfig:
    """Fresh transient CHT case with existing region meshes or zoned blockMesh.

    Every declared region must be requested with its native fluid/solid kind.
    CHT SIMPLE is not implicitly fit into this transient termination contract.
    """

    regions: tuple[RegionRequest, ...]
    end_time: float
    mesh: Literal["split_cell_zones", "existing"] = "split_cell_zones"
    sample_times: Literal["latest", "all"] = "latest"
    timeout_s: float = 180
    max_cells: int = 250_000
    solver: Literal["chtMultiRegionFoam"] = "chtMultiRegionFoam"

    def __post_init__(self):
        if self.solver != "chtMultiRegionFoam":
            raise ValueError("only transient chtMultiRegionFoam is verified")
        if self.mesh not in {"split_cell_zones", "existing"} or self.sample_times not in {"latest", "all"}:
            raise ValueError("invalid static-mesh/output configuration")
        if len({r.name for r in self.regions}) != len(self.regions) or {r.kind for r in self.regions} != {"fluid", "solid"}:
            raise ValueError("CHT requires distinct named fluid and solid regions")
        if not math.isfinite(self.end_time) or self.end_time <= 0 or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("time limit and end time must be positive finite values")
        if type(self.max_cells) is not int or self.max_cells <= 0:
            raise ValueError("max_cells must be a positive integer")


@dataclass
class ScalarPatchSeries:
    """Native patch values in face order; no mass/volumetric-flux conversion."""
    values: np.ndarray
    face_centres: np.ndarray
    area: np.ndarray
    dimensions: tuple[float, ...]
    sources: tuple[str, ...]


@dataclass
class MultiRegionCHTResult:
    times: np.ndarray
    regions: dict[str, NativeOpenFOAMResult]
    patches: dict[str, dict[tuple[str, str], ScalarPatchSeries]]
    interfaces: tuple[dict, ...]
    completed: bool
    provenance: dict
    logs: dict[str, str] = field(repr=False)


def _strip(path: Path) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


def _region_names(case):
    raw = _strip(case / "constant/regionProperties")
    match = re.search(r"\bregions\s*\((.*?)\)\s*;", raw, re.S)
    # The non-greedy match ends only at the outer closing paren with ';'.
    if not match:
        raise ValueError("regionProperties must declare a literal regions list")
    result = {}
    items = list(re.finditer(r"\b(fluid|solid)\s*\(([^()]*)\)", match.group(1)))
    if re.sub(r"\b(fluid|solid)\s*\(([^()]*)\)", "", match.group(1)).strip():
        raise ValueError("unsupported regionProperties syntax")
    for item in items:
        for name in item.group(2).split():
            if not _NAME.fullmatch(name) or name in result:
                raise ValueError("invalid/duplicate native region")
            result[name] = item.group(1)
    return result


def _hash_mesh(path):
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in _MESH_FILES}


class _RegionMesh:
    """Static actual-order planar region mesh and boundary-face geometry."""

    def __init__(self, path, count):
        self.path = path
        self.centres, self.volumes = planar_cell_geometry(path, count)
        self.patches = read_boundary(path / "boundary")
        self.ranges = {name: (start, n) for name, start, n in _read_boundary_patches(_strip(path / "boundary"))}
        if set(self.ranges) != set(self.patches):
            raise ValueError("inconsistent boundary patch list")
        self.points = _points(path / "points")
        self.offsets, self.indices = _faces(path / "faces")
        self.owner = _labels(path / "owner")
        internal = len(_labels(path / "neighbour"))
        for name, (start, n) in self.ranges.items():
            if start != internal or n < 0 or self.patches[name]["nFaces"] != n:
                raise ValueError("noncontiguous or inconsistent patch ranges")
            internal += n
        if internal != len(self.owner):
            raise ValueError("incomplete patch ranges")

    def patch_geometry(self, name):
        if name not in self.ranges:
            raise ValueError(f"native patch {name} not present")
        start, n = self.ranges[name]
        if not n:
            raise ValueError("cannot sample empty patch")
        centres, areas = [], []
        for i in range(start, start + n):
            v = self.points[self.indices[self.offsets[i]:self.offsets[i + 1]]]
            c = v.mean(axis=0)
            centres.append(c)
            areas.append(np.linalg.norm(np.cross(v - c, np.roll(v, -1, axis=0) - c).sum(axis=0)) / 2)
        return np.asarray(centres), np.asarray(areas), self.owner[start:start + n]


def _boundary_blocks(path):
    text = _strip(path)
    match = re.search(r"\bboundaryField\s*\{", text)
    if not match:
        raise ValueError(f"{path.name}: missing boundaryField")
    blocks = _blocks(text[match.end():text.rfind("}")])
    if len({k for k, _ in blocks}) != len(blocks):
        raise ValueError("duplicate patch field entries")
    return text, dict(blocks)


def _native_patch(path, request, mesh):
    """Read literal boundary values; zeroGradient volume scalar uses owner."""
    header = read_header(path.read_bytes())
    if header.fmt != "ascii" or header.klass != request.kind:
        raise ValueError("patch extraction requires explicitly typed ASCII scalar field")
    text, blocks = _boundary_blocks(path)
    dim = re.search(r"\bdimensions\s*\[\s*([^\]]+)\]\s*;", text)
    if dim is None or tuple(float(v) for v in dim.group(1).split()) != request.dimensions:
        raise ValueError("native patch field dimensions mismatch")
    centres, area, owner = mesh.patch_geometry(request.patch)
    if request.patch not in blocks:
        raise ValueError("requested field patch not found")
    body = blocks[request.patch]
    # An explicitly stored value is used as written. Only for a true
    # zeroGradient volScalarField may an omitted value be reconstructed.
    if re.search(r"\bvalue\s+", body):
        values = _scalar_list(_entry(body, "value"), len(area))
        source = "native_boundary_value"
    elif request.kind == "volScalarField" and re.search(r"\btype\s+zeroGradient\s*;", body):
        values, _ = _read_vol(path, len(mesh.centres))
        values = values[owner, 0]
        source = "zeroGradient_owner_cell"
    else:
        raise ValueError("unsupported missing patch scalar value")
    return values, centres, area, source


def _interfaces(case, meshes, kinds):
    """Verify reciprocal mappedWall pairs and their initial thermal coupling."""
    found = []
    seen = set()
    for a, mesh in meshes.items():
        for pa, d in mesh.patches.items():
            if d.get("type") != "mappedWall":
                continue
            b, pb = d.get("sampleRegion"), d.get("samplePatch")
            if b not in meshes or b == a or pb not in meshes[b].patches:
                raise ValueError("mapped wall points outside declared regions")
            other = meshes[b].patches[pb]
            if (other.get("type") != "mappedWall" or other.get("sampleRegion") != a or
                other.get("samplePatch") != pa or d["nFaces"] != other["nFaces"] or not d["nFaces"]):
                raise ValueError("mapped interface is not reciprocal and conformal")
            # Check temperature BCs on both sides, not just mesh link names.
            for r, p in ((a, pa), (b, pb)):
                _, t = _boundary_blocks(case / "0" / r / "T")
                if not re.search(r"\btype\s+compressible::turbulentTemperatureCoupledBaffleMixed\s*;", t.get(p, "")):
                    raise ValueError("mapped interface must declare native coupled temperature BC")
                expected = "fluidThermo" if kinds[r] == "fluid" else "solidThermo"
                if not re.search(rf"\bkappaMethod\s+{expected}\s*;", t[p]):
                    raise ValueError("coupled temperature kappa method mismatches region kind")
                if not re.search(r"\bTnbr\s+T\s*;", t[p]):
                    raise ValueError("coupled temperature neighbour field must be T")
            pair = frozenset(((a, pa), (b, pb)))
            if pair in seen:
                continue
            seen.add(pair)
            ca, aa, _ = mesh.patch_geometry(pa)
            cb, ab, _ = meshes[b].patch_geometry(pb)
            dist, perm = cKDTree(cb).query(ca)
            scale = max(float(np.ptp(ca, axis=0).max()), float(np.sqrt(aa).max()))
            if (len(np.unique(perm)) != len(perm) or np.max(dist) > 1e-8 * scale or
                not np.allclose(aa, ab[perm], rtol=1e-8, atol=0)):
                raise ValueError("mapped face geometry does not align one-to-one")
            found.append((a, pa, b, pb, perm))
    # Every region must be connected via thermal interfaces to the others.
    reached = {next(iter(meshes))}
    while True:
        before = len(reached)
        for a, _, b, _, _ in found:
            if a in reached or b in reached:
                reached.update((a, b))
        if len(reached) == before:
            break
    if reached != set(meshes) or not any(kinds[a] != kinds[b] for a, _, b, _, _ in found):
        raise ValueError("no connected conjugate fluid-solid thermal interface")
    return found


def _run_multi(case, cfg, manifest):
    kinds = {r.name: r.kind for r in cfg.regions}
    if _region_names(case) != kinds:
        raise ValueError("explicit region requests must match regionProperties")
    _validate_control(case, cfg)
    paths = {r: case / "constant" / r / "polyMesh" for r in kinds}
    logs = {}
    if cfg.mesh == "split_cell_zones":
        if any(p.exists() for p in paths.values()) or (case / "constant/polyMesh").exists():
            raise ValueError("remove pre-existing region meshes before cell-zone split")
        _run("blockMesh", [], case, cfg.timeout_s, logs, "blockMesh")
        _run("splitMeshRegions", ["-cellZones", "-overwrite"], case, cfg.timeout_s, logs, "splitMeshRegions")
    hashes = {r: _hash_mesh(p) for r, p in paths.items()}
    meshes = {}
    total_cells = 0
    for r, p in paths.items():
        key = f"checkMesh.{r}"
        result = _run("checkMesh", ["-region", r, "-allTopology", "-allGeometry"], case, cfg.timeout_s, logs, key)
        if not mesh_verdict(result):
            raise SimulationError(f"native mesh checks failed for region {r}")
        match = re.search(r"(?m)^\s*cells:\s*(\d+)\s*$", result)
        if not match or not int(match.group(1)):
            raise ValueError(f"native mesh cell count unavailable: {r}")
        count = int(match.group(1))
        total_cells += count
        if total_cells > cfg.max_cells:
            raise ValueError("region mesh cell counts exceed configured total")
        meshes[r] = _RegionMesh(p, count)
    interfaces = _interfaces(case, meshes, kinds)
    stdout = _run(cfg.solver, ["-noFunctionObjects"], case, cfg.timeout_s, logs, cfg.solver)
    if not re.search(r"(?m)^\s*End\s*$", stdout):
        raise SimulationError("CHT solver did not report normal completion")
    if hashes != {r: _hash_mesh(p) for r, p in paths.items()}:
        raise ValueError("region mesh changed during simulation")
    times = _native_times(case)
    if not math.isclose(max(times), cfg.end_time, rel_tol=1e-9, abs_tol=1e-12):
        raise SimulationError("CHT solver did not write the requested final time")
    for directory in times.values():
        if any((directory / r / "polyMesh").exists() for r in kinds):
            raise ValueError("moving or changing region mesh not supported")
    stamps = sorted(times) if cfg.sample_times == "all" else [max(times)]
    regions, patches = {}, {}
    outputs = {}
    version = re.search(r"(?m)^\s*Build\s*:\s*(.+)$", stdout)
    provenance = {"solver": cfg.solver, "executable": shutil.which(cfg.solver),
                  "build": version.group(1).strip() if version else None, "time_basis": "native_simulation_time",
                  "input_sha256": manifest, "mesh_sha256": hashes, "termination": "time",
                  "mesh": cfg.mesh, "native_check_mesh": {r: "Mesh OK" for r in kinds},
                  "geometry": "planar_polyMesh_signed_tetrahedra"}
    for request in cfg.regions:
        r = request.name
        mesh = meshes[r]
        arrays = {f.name: [] for f in request.fields}
        dimensions = {}
        patch_values = {(p.field, p.patch): [] for p in request.patches}
        patch_sources = {k: [] for k in patch_values}
        patch_geometry = {}
        for t in stamps:
            for f in request.fields:
                path = times[t] / r / f.name
                values, dims = _read_vol(path, len(mesh.centres))
                if f.components is not None and values.shape[1] != f.components:
                    raise ValueError(f"{r}/{f.name}: unexpected components")
                if f.dimensions is not None and dims != f.dimensions:
                    raise ValueError(f"{r}/{f.name}: unexpected dimensions")
                if f.name in dimensions and dimensions[f.name] != dims:
                    raise ValueError(f"{r}/{f.name}: dimensions changed over time")
                dimensions[f.name] = dims
                arrays[f.name].append(values)
                outputs[str(path.relative_to(case))] = hashlib.sha256(path.read_bytes()).hexdigest()
            for p in request.patches:
                key = (p.field, p.patch)
                path = times[t] / r / p.field
                val, c, area, source = _native_patch(path, p, mesh)
                patch_values[key].append(val)
                patch_sources[key].append(source)
                patch_geometry[key] = c, area, p.dimensions
                outputs[str(path.relative_to(case))] = hashlib.sha256(path.read_bytes()).hexdigest()
        patches[r] = {key: ScalarPatchSeries(np.stack(vals), *patch_geometry[key], tuple(patch_sources[key]))
                      for key, vals in patch_values.items()}
        regions[r] = NativeOpenFOAMResult(
            np.asarray(stamps), mesh.centres, mesh.volumes,
            {k: np.stack(v) for k, v in arrays.items()}, dimensions, True, None,
            {**provenance, "region": r, "region_kind": request.kind}, logs)
    # On conformal mapped faces, compare the two actually written temperature
    # boundary values at the final time. Interface temperatures are not an
    # independently extracted heat-flux balance.
    evidence = []
    latest = times[max(times)]
    for a, pa, b, pb, perm in interfaces:
        ta, _, _, _ = _native_patch(latest / a / "T", ScalarPatchRequest("T", pa, "volScalarField", (0,0,0,1,0,0,0)), meshes[a])
        tb, _, _, _ = _native_patch(latest / b / "T", ScalarPatchRequest("T", pb, "volScalarField", (0,0,0,1,0,0,0)), meshes[b])
        evidence.append({"regions": (a,b), "patches": (pa,pb), "face_count": len(ta),
                         "max_interface_temperature_gap_k": float(np.max(np.abs(ta - tb[perm])))})
        for r in (a,b):
            p = latest / r / "T"
            outputs[str(p.relative_to(case))] = hashlib.sha256(p.read_bytes()).hexdigest()
    provenance["output_sha256"] = outputs
    for r in regions.values():
        r.provenance["output_sha256"] = outputs
    return MultiRegionCHTResult(np.asarray(stamps), regions, patches, tuple(evidence), True, provenance, logs)


def run_native_cht(source: str | Path, config: MultiRegionCHTConfig, *, trusted_case: bool = False) -> MultiRegionCHTResult:
    """Execute audited transient conjugate heat transfer in a new directory.

    Static planar conformal mapped walls, stock coupled T BC, serial only.
    Source remains intact; no missing fields, approximate physics or fallback.
    The caller must audit a local native case; this is not a hostile-file sandbox.
    """
    if trusted_case is not True:
        raise ValueError("explicit trusted_case=True required")
    with tempfile.TemporaryDirectory(prefix="pinneapple-openfoam-cht-") as temp:
        case = Path(temp)
        manifest = _stage_inputs(Path(source), case)
        return _run_multi(case, config, manifest)
