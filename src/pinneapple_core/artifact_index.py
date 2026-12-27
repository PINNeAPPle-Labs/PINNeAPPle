"""An index over ``.ppx`` artifacts: content addresses, what each one was built from, and a graph.

``pinneapple_core.artifact`` already makes one file carry a result with the manifest that proves it,
and refuses a member whose sha256 does not match. What it does not answer is the question a directory
of results raises: *which of these produced which*, and *is this the same artifact I validated
yesterday*. A run's manifest says what it needed (its datasets, its model, its config), but nothing
turned that into an answer, so a set of experiments was a set of files.

Three things here, and each is a measurement rather than a convention:

``digest(path)``
    the sha256 of the file itself — a content address. Two copies of the same run on two machines
    share it; a re-run that changed one number does not. This is what makes "the artifact I validated"
    an identifiable thing rather than a filename.

``dependencies(artifact)``
    what the manifest says the result was built from, normalised to ``(kind, id, sha256)`` so a
    dependency that names another artifact can be resolved by address instead of by path.

``index(directory)`` and ``graph(directory)``
    every ``.ppx`` under a directory by digest, and the edges between them where one names another.

The graph is only as complete as the manifests. An artifact whose provenance does not name its inputs
produces a node with no edges, and this module says so in :func:`index`'s ``unlinked`` list rather
than guessing an edge from filenames — a guessed dependency graph is worse than none, because it looks
like evidence of reproducibility.

    from pinneapple_core.artifact_index import index, graph

    entries = index("runs/")            # {digest: {"path", "title", "dependencies", ...}}
    edges = graph("runs/")              # [(digest_from, digest_to), ...] resolved by address
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .artifact import MANIFEST, ArtifactError, load

#: Where an artifact can record that it was built from another artifact. The manifest's ``datasets``
#: entries carry ``id``/``sha256``; a model reference carries the weights digest; ``config`` may name
#: a parent run. Reading all three is what lets a graph exist without a new manifest field.
_DEPENDENCY_KEYS = ("datasets",)


def digest(path: str | Path) -> str:
    """The sha256 of the artifact file: its content address."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _normalise_entry(kind: str, entry: object) -> dict[str, str]:
    if isinstance(entry, dict):
        identifier = str(entry.get("id") or entry.get("name") or entry.get("sha256") or "")
        sha = str(entry.get("sha256") or "")
    else:
        identifier, sha = str(entry), ""
    return {"kind": kind, "id": identifier, "sha256": sha}


def dependencies(artifact) -> list[dict[str, str]]:
    """What the manifest says this result was built from, as ``(kind, id, sha256)`` triples."""
    manifest = artifact.to_manifest() if hasattr(artifact, "to_manifest") else dict(artifact)
    found: list[dict[str, str]] = []
    for key in _DEPENDENCY_KEYS:
        for entry in manifest.get(key) or ():
            found.append(_normalise_entry(key.rstrip("s"), entry))
    model = manifest.get("model") or {}
    if isinstance(model, dict) and model:
        found.append(_normalise_entry("model", model))
    problem = manifest.get("problem") or {}
    if isinstance(problem, dict) and problem:
        found.append(_normalise_entry("problem", problem))
    return [item for item in found if item["id"] or item["sha256"]]


def _read_manifest(path: Path) -> dict:
    import zipfile

    with zipfile.ZipFile(path) as archive:
        if MANIFEST not in archive.namelist():
            raise ArtifactError(f"{path} has no {MANIFEST}: not an artifact")
        return json.loads(archive.read(MANIFEST))


def index(directory: str | Path) -> dict[str, dict]:
    """Every ``.ppx`` under a directory, keyed by content address.

    ``unlinked`` lists the artifacts whose manifest names no input at all: they are in the graph as
    nodes with no edges, and saying so is the point — an artifact with no provenance cannot be shown
    to depend on anything, and pretending otherwise would be inventing reproducibility.
    """
    root = Path(directory)
    entries: dict[str, dict] = {}
    unlinked: list[str] = []
    for path in sorted(root.rglob("*.ppx")):
        manifest = _read_manifest(path)
        address = digest(path)
        deps = dependencies(manifest)
        entries[address] = {
            "path": str(path),
            "title": manifest.get("title") or "",
            "id": manifest.get("id"),
            "schema": manifest.get("schema") or "",
            "created_at": manifest.get("created_at") or "",
            "dependencies": deps,
        }
        if not deps:
            unlinked.append(address)
    entries["__unlinked__"] = unlinked  # type: ignore[assignment]
    return entries


def graph(directory: str | Path) -> list[tuple[str, str]]:
    """Edges ``(from, to)`` between artifacts in the directory.

    A supplied content address is authoritative. If that revision is absent, its dependency remains
    listed by :func:`index` but has no resolved graph edge. Only dependencies without an address
    use legacy ID resolution, and only if exactly one distinct content address matches.
    """
    entries = index(directory)
    del entries["__unlinked__"]  # reported by index(); a graph with no edge for them is the same fact
    by_id: dict[str, set[str]] = {}
    for address, entry in entries.items():
        if entry["id"]:
            by_id.setdefault(entry["id"], set()).add(address)
    # Only a dataset or a model can be another artifact in this directory. A *problem* names no file,
    # so resolving its id against the artifact ids would draw an edge between two unrelated runs that
    # happen to share a problem -- a guessed edge, which is the thing this module refuses to produce.
    artifact_kinds = {"dataset", "model"}
    edges: list[tuple[str, str]] = []
    for address, entry in entries.items():
        for dep in entry["dependencies"]:
            if dep["kind"] not in artifact_kinds:
                continue
            # An explicit content address is authoritative; a missing revision is not an ID match.
            if dep["sha256"]:
                target = dep["sha256"] if dep["sha256"] in entries else None
            else:
                candidates = by_id.get(dep["id"], set())
                target = next(iter(candidates)) if len(candidates) == 1 else None
            if target is not None and target != address:  # an artifact cannot be built from itself
                edges.append((address, target))
    return sorted(set(edges))


def verify(directory: str | Path) -> dict:
    """Load every artifact in the directory, so a changed member is refused here and not by a user.

    Returns the addresses that verified and the failures with the error text. This is the check a
    registry has to offer: an index built over files nothing has opened is a list of names.
    """
    root = Path(directory)
    verified: list[str] = []
    failures: list[dict[str, str]] = []
    for path in sorted(root.rglob("*.ppx")):
        try:
            load(path)
            verified.append(digest(path))
        except Exception as error:  # the artifact's own refusal is the finding
            failures.append({"path": str(path), "error": f"{type(error).__name__}: {error}"})
    return {"verified": verified, "failures": failures}
