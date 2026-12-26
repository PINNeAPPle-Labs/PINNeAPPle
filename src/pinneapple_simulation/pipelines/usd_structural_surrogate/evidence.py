"""Immutable geometry-group split and content-bound evidence for structural fields."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from pinneapple_data.split_artifact import SplitArtifact

FIELDS = ("design", "occupancy", "u", "vm")
PARTS = ("train", "val", "test")


def data_digest(samples):
    """Bind ordered training fields to the split (no path or row count shortcuts)."""
    digest = hashlib.sha256()
    for key in FIELDS:
        array = np.ascontiguousarray(samples[key])
        if array.dtype.hasobject:
            raise ValueError(f"object dtype in {key}")
        digest.update(json.dumps([key, array.shape, array.dtype.str]).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def validated_arrays(samples, grid, space):
    """Require explicit aligned geometry and finite SI fields before training."""
    design = np.asarray(samples["design"], dtype=float)
    occ = np.asarray(samples["occupancy"])
    u, vm = np.asarray(samples["u"]), np.asarray(samples["vm"])
    if design.ndim != 2 or design.shape[1] != len(space.bounds) or not len(design):
        raise ValueError("design must contain one ordered design vector per sample")
    n = len(design)
    expected = (n, *grid.n)
    if occ.shape != expected or u.shape != (*expected, 3) or vm.shape != expected:
        raise ValueError("design, grid occupancy, displacement and von Mises shapes must agree")
    if not all(np.isfinite(a).all() for a in (design, occ, u, vm)):
        raise ValueError("structural samples must be finite")
    if not np.isin(occ, [0, 1]).all() or not np.all(occ.reshape(n, -1).any(axis=1)):
        raise ValueError("each occupancy must be binary and have occupied cells")
    if np.any(vm < 0):
        raise ValueError("von Mises stress cannot be negative")
    for row in design:
        space.validate(dict(zip(space.bounds, row, strict=True)))
    return design, occ.astype(bool), u, vm


def geometry_groups(design, occ):
    """Join identical design vectors OR indistinguishable rasterized inputs transitively.

    A different row ID is not independent geometry; even distinct CAD parameters
    can map to the same coarse occupancy. Rounding is only for floating representation
    noise, not a claim of near-duplicate mesh equivalence.
    """
    parent = list(range(len(design)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen_design, seen_voxel = {}, {}
    identities = []
    for i, (d, o) in enumerate(zip(design, occ, strict=True)):
        design_key = hashlib.sha256(np.round(d, 9).astype("<f8").tobytes()).hexdigest()
        voxel_key = hashlib.sha256(np.packbits(o.ravel()).tobytes()).hexdigest()
        identities.append((design_key, voxel_key))
        for seen, key in ((seen_design, design_key), (seen_voxel, voxel_key)):
            previous = seen.setdefault(key, i)
            parent[root(i)] = root(previous)
    members = {}
    for i, identity in enumerate(identities):
        members.setdefault(root(i), set()).update(identity)
    names = {r: hashlib.sha256("|".join(sorted(keys)).encode()).hexdigest() for r, keys in members.items()}
    return np.array([names[root(i)] for i in range(len(design))])


def make_split(samples, design, occ, *, seed=0, val_fraction=.12, test_fraction=.12):
    if not (np.isfinite(val_fraction) and np.isfinite(test_fraction)
            and val_fraction > 0 and test_fraction > 0 and val_fraction + test_fraction < 1):
        raise ValueError("train, development and locked test must all have positive fractions")
    groups = geometry_groups(design, occ)
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError("need at least 3 independent geometry groups for train/dev/locked test")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_val = min(n - 2, max(1, round(n * val_fraction)))
    n_test = min(n - n_val - 1, max(1, round(n * test_fraction)))
    n_train = n - n_val - n_test
    selected = (unique[:n_train], unique[n_train:n_train+n_val], unique[n_train+n_val:])
    indices = {name: np.flatnonzero(np.isin(groups, ids)) for name, ids in zip(PARTS, selected, strict=True)}
    artifact = SplitArtifact(indices=indices, method="group", seed=seed, digest=data_digest(samples),
                             n=len(design), groups="design_or_voxel_equivalent",
                             reason="immutable train/development/locked-test geometry groups")
    artifact.check()
    if artifact.group_overlap(groups):
        raise RuntimeError("geometry leakage")
    return artifact, groups


def split_record(artifact, groups):
    return {"schema": "pinneapple.usd_structural.split/1",
            "dataset_sha256": artifact.digest, "seed": int(artifact.seed),
            "group_ids": groups.tolist(),
            "indices": {k: artifact.indices[k].tolist() for k in PARTS}}


def locked_indices(surrogate, samples):
    """Refuse legacy/wrong data, duplicate indices and cross-part geometry leakage."""
    record = surrogate.provenance.get("locked_split")
    if not isinstance(record, dict) or record.get("schema") != "pinneapple.usd_structural.split/1":
        raise ValueError("missing locked split evidence; retrain the structural surrogate")
    design, occ, _, _ = validated_arrays(samples, surrogate.grid, surrogate.space)
    if data_digest(samples) != record.get("dataset_sha256"):
        raise ValueError("dataset digest differs from the locked split")
    groups = geometry_groups(design, occ)
    if groups.tolist() != record.get("group_ids"):
        raise ValueError("geometry identities differ from the locked split")
    parts = record.get("indices", {})
    if set(parts) != set(PARTS):
        raise ValueError("missing split partitions")
    for indices in parts.values():
        if (not indices or len(indices) != len(set(indices))
                or any(isinstance(i, bool) or not isinstance(i, int) for i in indices)):
            raise ValueError("invalid locked split indices")
    artifact = SplitArtifact(indices=parts, method="group", seed=record["seed"],
                             n=len(design), digest=record["dataset_sha256"])
    artifact.check(n=len(design), digest=data_digest(samples))
    if artifact.group_overlap(groups):
        raise ValueError("geometry leakage in stored split")
    return artifact.indices
