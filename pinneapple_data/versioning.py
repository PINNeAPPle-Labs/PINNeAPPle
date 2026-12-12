"""Immutable content-addressed snapshots of files and reproducibility metadata."""
from __future__ import annotations
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from .provenance import data_hash


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _key(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid content identifier")
    return value


def _name(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", value):
        raise ValueError("invalid logical file name")
    return value


class SnapshotStore:
    def __init__(self, root):
        self.root = Path(root)
        for directory in ("blobs", "manifests", "refs"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)

    def _write(self, path, payload):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(payload)
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def create(self, files, *, metadata, parent=None):
        if parent is not None:
            self.read(parent)
        entries = {}
        for name, source in sorted(files.items()):
            _name(name)
            payload = Path(source).read_bytes()
            digest = _digest(payload)
            self._write(self.root / "blobs" / digest, payload)
            entries[name] = digest
        manifest = {"schema": 1, "parent": parent, "files": entries, "metadata": metadata}
        payload = _canonical(manifest)
        key = _digest(payload)
        self._write(self.root / "manifests" / key, payload)
        return key

    def read(self, key):
        payload = (self.root / "manifests" / _key(key)).read_bytes()
        if _digest(payload) != key:
            raise ValueError("manifest integrity failure")
        manifest = json.loads(payload)
        if manifest["schema"] != 1:
            raise ValueError("unsupported schema")
        return manifest

    def restore(self, key, destination):
        manifest = self.read(key)
        destination = Path(destination)
        # Verify every blob before creating any output.
        payloads = {}
        for name, digest in manifest["files"].items():
            _name(name)
            payload = (self.root / "blobs" / _key(digest)).read_bytes()
            if _digest(payload) != digest:
                raise ValueError("blob integrity failure")
            payloads[name] = payload
        destination.mkdir(parents=True, exist_ok=False)
        for name, payload in payloads.items():
            (destination / name).write_bytes(payload)
        return destination

    def diff(self, before, after):
        a, b = self.read(before), self.read(after)
        x, y = a["files"], b["files"]
        return {"added": sorted(y.keys()-x.keys()), "removed": sorted(x.keys()-y.keys()),
                "changed": sorted(k for k in x.keys() & y.keys() if x[k] != y[k]),
                "metadata_changed": a["metadata"] != b["metadata"]}

    def set_ref(self, name, key):
        self.read(key)
        self._write(self.root / "refs" / _name(name), key.encode())

    def resolve(self, name):
        key = (self.root / "refs" / _name(name)).read_text()
        self.read(key)
        return key

    def rollback(self, name):
        current = self.read(self.resolve(name))
        if current["parent"] is None:
            raise ValueError("no parent snapshot")
        self.set_ref(name, current["parent"])
        return current["parent"]


from pydantic import BaseModel, ConfigDict, Field
from typing import Any
import math


class PipelineStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: str = Field(min_length=1)
    version: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ReproductionRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code_commit: str = Field(min_length=1)
    library_version: str = Field(min_length=1)
    seed: int
    steps: list[PipelineStep] = Field(min_length=1)
    expected_metrics: dict[str, float] = Field(default_factory=dict)
    environment: dict[str, str] = Field(default_factory=dict)


def capture_recipe(store, files, recipe: ReproductionRecipe, *, parent=None):
    return store.create(files, metadata={"recipe": recipe.model_dump(mode="json")}, parent=parent)


def compare_metrics(expected, actual, *, atol=1e-8, rtol=1e-5):
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("invalid metric tolerances")
    checks = {}
    for name, reference in expected.items():
        value = actual.get(name)
        checks[name] = bool(value is not None and math.isfinite(value)
                            and math.isfinite(reference)
                            and abs(value-reference) <= atol + rtol*abs(reference))
    return {"passed": bool(checks) and all(checks.values()), "checks": checks}


def reproduce(store, key, destination, *, operations, code_commit, library_version,
              atol=1e-8, rtol=1e-5):
    """Replay through caller-supplied versioned operations, never execute manifest code."""
    recipe = ReproductionRecipe.model_validate(store.read(key)["metadata"]["recipe"])
    if (recipe.code_commit, recipe.library_version) != (code_commit, library_version):
        raise ValueError("execution version differs from recorded recipe")
    for step in recipe.steps:
        if (step.operation, step.version) not in operations:
            raise ValueError("unregistered pipeline operation")
    workspace = store.restore(key, destination)
    metrics = {}
    for step in recipe.steps:
        result = operations[(step.operation, step.version)](
            workspace, seed=recipe.seed, **step.parameters)
        if result is not None:
            metrics.update(result)
    return {"metrics": metrics, "comparison": compare_metrics(
        recipe.expected_metrics, metrics, atol=atol, rtol=rtol)}
