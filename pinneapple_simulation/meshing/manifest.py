"""Manifest of a mesh: the bytes that went in, the bytes that came out, the gate's verdict, and a SHA-256 for each.

A mesh is an artifact like any other, and the first question asked of it months later is "is this the mesh the number
came from?" — a question that cannot be answered by a file name. The manifest answers it: every input (the geometry,
the dictionary, the case) and every output (the ``.msh``, the OpenFOAM ``polyMesh``, the quality report) is recorded
with its SHA-256, together with the parameters the mesher was called with, the quality decision, and the
:func:`pinneapple_data.provenance.build_provenance` record — the same minimal record every other artifact in the
library carries, so the manifest is one vocabulary, not a fourth one.

    from pinneapple_simulation.meshing import (MeshQualityGate, build_manifest, report_from_gmsh, verify_manifest,
                                               write_manifest)

    out = generate_mesh("box", [1, 1, 1], h=0.1, out_dir="mesh_out")
    decision = MeshQualityGate().check(report_from_gmsh(out))
    manifest = build_manifest("unit-box", mesher="gmsh",
                              inputs=["box.step"], outputs=[out["files"]["msh"]],
                              parameters={"geometry": "box", "h": 0.1},
                              report=report_from_gmsh(out), decision=decision)
    write_manifest(manifest, "mesh_out/mesh.manifest.json")
    verify_manifest(manifest)            # [] -- every file is still the one that was hashed

The manifest is versioned (``manifest_version``), and so is its content: :func:`verify_manifest` reports a manifest
whose schema is newer than this code instead of guessing at it. What it does not do is re-run the mesher: it proves
the bytes, and the decision recorded next to them says whether they were good enough.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pinneapple_data.provenance import build_provenance, data_hash, data_hash_of_bytes

__all__ = ["MANIFEST_VERSION", "build_manifest", "file_record", "load_manifest", "manifest_digest",
           "verify_manifest", "write_manifest"]

#: Schema version of the manifest this module writes. Bumped when a reader that knows only the old shape would read
#: the new one wrongly; a manifest written by a newer version is refused rather than half-understood.
MANIFEST_VERSION = 1


def file_record(path: str | Path, role: str = "") -> dict[str, Any]:
    """``{"path", "role", "sha256", "bytes"}`` for one file: the atom of the manifest."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"cannot record {p}: no such file (a manifest of a file that is not there proves "
                                "nothing)")
    return {"path": str(p.resolve()), "role": role or "input", "sha256": data_hash(p), "bytes": p.stat().st_size}


def build_manifest(name: str, *, mesher: str, inputs: Iterable[str | Path] = (), outputs: Iterable[str | Path] = (),
                   parameters: Mapping[str, Any] | None = None, report: Mapping[str, Any] | None = None,
                   decision: Any = None, hierarchy: Mapping[str, Any] | None = None, roles: Mapping[str, str] | None = None,
                   extra: Mapping[str, Any] | None = None, created: str | None = None) -> dict[str, Any]:
    """The manifest of one mesh: hashed inputs and outputs, the parameters, the gate's decision and the provenance.

    ``inputs`` and ``outputs`` are paths; ``roles`` maps a path to a role (``{"box.step": "geometry",
    "snappyHexMeshDict": "dictionary"}``), and anything not named is ``"input"``/``"output"``. ``report`` and
    ``decision`` are what :mod:`pinneapple_simulation.meshing.quality` produced (a ``Decision`` or its ``to_dict``),
    ``hierarchy`` is the plan ``estudo_de_refino`` returns — recording it is what makes a mesh family reproducible
    rather than "three meshes we made once". ``created`` defaults to now, in UTC and ISO 8601.
    """
    roles = dict(roles or {})
    ins = [file_record(p, roles.get(str(p), "input")) for p in inputs]
    outs = [file_record(p, roles.get(str(p), "output")) for p in outputs]
    params = _jsonable(dict(parameters or {}))
    digest_inputs = _combined_hash(ins, params)
    n_cells = None
    if report:
        n_cells = report.get("n_cells")
    provenance = build_provenance(mesher, seed="deterministic", data_hash=digest_inputs,
                                  mesh={"cells": n_cells, "sha256": next((o["sha256"] for o in outs), "")},
                                  app="pinneapple_simulation.meshing")
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "created": created or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mesher": mesher,
        "parameters": params,
        "inputs": ins,
        "outputs": outs,
        "provenance": provenance,
    }
    if report is not None:
        manifest["report"] = _jsonable(dict(report))
    if decision is not None:
        manifest["decision"] = decision.to_dict() if hasattr(decision, "to_dict") else _jsonable(dict(decision))
    if hierarchy is not None:
        manifest["hierarchy"] = _jsonable(dict(hierarchy))
    if extra:
        manifest.update(_jsonable(dict(extra)))
    manifest["digest"] = manifest_digest(manifest)
    return manifest


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """The SHA-256 of the manifest itself, over its canonical bytes (sorted keys, no whitespace, no ``digest``).

    Any change to a parameter, a hash, a verdict or a provenance field changes the digest, so a manifest is either
    the one that was written or it is not.
    """
    body = {k: v for k, v in manifest.items() if k != "digest"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return data_hash_of_bytes(canonical.encode("utf-8"))


def write_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Write the manifest as indented JSON (readable in a diff) and return the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return p


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Read a manifest and refuse one that cannot be the manifest this code understands."""
    p = Path(path)
    data = json.loads(p.read_text())
    if not isinstance(data, dict) or "manifest_version" not in data:
        raise ValueError(f"{p.name} is not a mesh manifest: no manifest_version")
    return data


def verify_manifest(manifest: Mapping[str, Any], *, check_digest: bool = True) -> list[str]:
    """What is wrong with this manifest, one readable line each (empty list = it proves what it claims).

    Checks the schema version, that every recorded file is still there and still hashes to what was recorded, and
    that the manifest's own digest still matches its body. The quality decision is *not* re-judged: a mesh that was
    recorded as failing stays recorded as failing, which is a fact about it and not an error in the manifest.
    """
    problems: list[str] = []
    version = manifest.get("manifest_version")
    if version != MANIFEST_VERSION:
        return [f"manifest_version is {version!r}; this code reads version {MANIFEST_VERSION} "
                f"(a manifest from a newer PINNeAPPle is refused, not half-understood)"]
    for field in ("name", "mesher", "inputs", "outputs", "provenance"):
        if not manifest.get(field):
            problems.append(f"{field} is missing or empty")
    for kind in ("inputs", "outputs"):
        for rec in manifest.get(kind) or []:
            path = rec.get("path")
            if not path:
                problems.append(f"{kind}: a record with no path")
                continue
            p = Path(path)
            if not p.is_file():
                problems.append(f"{kind}: {p} is gone")
                continue
            now = data_hash(p)
            if now != rec.get("sha256"):
                problems.append(f"{kind}: {p} changed since it was hashed (recorded {rec.get('sha256')}, "
                                f"now {now})")
    if check_digest and "digest" in manifest and manifest_digest(manifest) != manifest.get("digest"):
        problems.append("the digest does not match the body: the manifest was edited after it was written")
    return problems


# ------------------------------------------------------------------------------------------- helpers
def _combined_hash(records: Sequence[Mapping[str, Any]], parameters: Mapping[str, Any]) -> str:
    """One ``sha256:`` for the inputs as a set: their hashes plus the parameters, in a fixed order.

    A manifest with two inputs needs one ``data_hash`` for the provenance record, and hashing the file list (not
    only the first file) is what makes "the same case" mean the same bytes.
    """
    body = {"inputs": sorted(r["sha256"] for r in records), "parameters": parameters}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return data_hash_of_bytes(canonical.encode("utf-8"))


def _jsonable(value: Any) -> Any:
    """Plain JSON types for whatever a report carried (numpy scalars, tuples, dataclasses with ``to_dict``)."""
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    item = getattr(value, "item", None)                       # numpy scalar
    if callable(item):
        return _jsonable(item())
    return str(value)
