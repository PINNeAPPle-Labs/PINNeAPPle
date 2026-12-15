"""the GPU vendor AeroZoo (CC BY 4.0); https://huggingface.co/datasets/nvidia/AeroZoo."""
import hashlib
import json
import tarfile
from pathlib import Path
import tempfile

REPO = "nvidia/AeroZoo"
FIELDS = ("velocity", "gauge_pressure", "turbulent_kinetic_energy",
          "specific_dissipation_rate", "turbulent_kinematic_viscosity",
          "intermittency", "momentum_thickness_reynolds_number")

class AeroZoo:
    """Read on demand. Supply an immutable HF commit SHA for reproducibility."""
    def __init__(self, root, revision, stable_only=True):
        from huggingface_hub import hf_hub_download
        if not revision:
            raise ValueError("Explicit dataset revision required")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.revision = revision
        self.stable_only = stable_only
        self._download = hf_hub_download
        self.index = json.loads(self.fetch("index.json").read_text())["samples"]
        self.splits = json.loads(self.fetch("splits/splits.json").read_text())
        self.hashes = {p.lstrip("*").removeprefix("./"): h for h,p in
                       (line.split(maxsplit=1) for line in self.fetch("checksums.sha256").read_text().splitlines() if line.strip())}

    def fetch(self, name):
        return Path(self._download(REPO, name, repo_type="dataset", revision=self.revision))

    def cases(self, split, part):
        if part not in ("train", "val", "test"):
            raise ValueError("Invalid split part")
        return [c for c in self.splits[f"{split}_{part}"] if c in self.index
                and (not self.stable_only or self.index[c]["quality"]["solution_quality"] == "mean_stable")]

    def load(self, case):
        from physicsnemo.mesh import DomainMesh
        record = self.index[case]
        if self.stable_only and record["quality"]["solution_quality"] != "mean_stable":
            raise ValueError("Unstable mean")
        name = f"samples/shard-{record['shard']:03d}/{case}.tar"
        archive = self.fetch(name)
        with archive.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != self.hashes[name]:
            raise ValueError("Archive checksum mismatch")
        # Unique directory avoids trusting stale extracted data.
        dest = Path(tempfile.mkdtemp(prefix="aerozoo-", dir=self.root))
        with tarfile.open(archive) as tar:
            tar.extractall(dest, filter="data")
        return DomainMesh.load(dest / case / "domain.pdmsh")

def interior_batch(sample, count, generator=None):
    """Uniform point sampling; weights are returned separately for loss."""
    import torch
    mesh = sample.interior
    if count <= 0:
        raise ValueError("count must be positive")
    ids = torch.randint(len(mesh.points), (min(count, len(mesh.points)),), generator=generator)
    inputs = allowed_inputs(sample)
    inputs["query"] = mesh.points[ids]
    targets = {k: mesh.point_data["solution", k][ids] for k in FIELDS}
    return inputs, targets, mesh.point_data["_target_quadrature_measure"][ids]

def allowed_inputs(sample):
    """Explicit allowlist: never expose solution or reference tensors."""
    bounds = {}
    for name, mesh in sample.boundaries.items():
        prescribed = {key: mesh.cell_data[key] for key in mesh.cell_data.keys(include_nested=True, leaves_only=True)
                      if isinstance(key, tuple) and key[0] == "prescribed"}
        bounds[name] = {"points": mesh.points, "cells": mesh.cells, "prescribed": prescribed}
    return {"boundaries": bounds, "physics": {k: sample.global_data["physics", k]
            for k in ("kinematic_viscosity", "density", "body_acceleration")}}

def weighted_mse(prediction, target, weights):
    """Per-point squared vector norm, weighted by physical measure."""
    err = (prediction - target).square()
    if err.ndim > 1:
        err = err.flatten(1).sum(1)
    if weights.ndim != 1 or weights.shape != err.shape or not weights.isfinite().all() or (weights <= 0).any():
        raise ValueError("Invalid quadrature weights")
    return (err * weights).sum() / weights.sum()
