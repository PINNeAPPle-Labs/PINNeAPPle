"""The zoo's release manifest: the entry of an item built from the files a generation script wrote, and the version
history a rebuild carries over (``scripts/zoo/build_assets.py`` is the command line, and
``.github/workflows/publish-zoo.yml`` publishes the result).

Every entry of ``manifest.json`` records, per file, its SHA-256 and size; per split, its row count and description; and
per column, its unit, description and dtype (with the per-row shape of a field column, ``float64[128]``). When an
item's version changes, its previous entry is kept under ``superseded`` -- with the files it had, which now live only
on the Hub under the old tag -- so the old release stays loadable with ``pp.zoo.load(name, version=...)`` (read back by
:func:`pinneapple_hub.zoo._artifacts.entry` and :func:`pinneapple_hub.zoo._artifacts.versions`). The plan that uploads
the manifest and the checksum verification of what the Hub serves are :mod:`pinneapple_hub.zoo.publish`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import _artifacts as art
from ._catalog import HF_ORG, hf_repo

__all__ = ["hub_only_entry", "carry_versions", "write_manifest"]


def hub_only_entry(name: str, spec: dict[str, Any], staged: Path) -> dict[str, Any]:
    """The manifest entry of a Hub-only dataset built from the files its generation script wrote in ``staged``:
    ``meta.json`` (``files``: the names of the ``<split>[-NN].npz`` shards, ``rows``: the rows of every split) and the
    shards themselves (arrays named ``<split>__<column>``). Records the SHA-256 and size of every shard, the rows of
    every split and, for each column of the catalog's ``spec["columns"]``, its unit, description and dtype as stored
    (:func:`numpy.dtype` plus the per-row shape when a row is an array). A column the catalog documents but the files
    do not carry raises :class:`ValueError`; the entry has no ``bundled`` file, the data being too large for the
    package."""
    meta = json.loads((staged / "meta.json").read_text())
    columns: dict[str, Any] = {}
    for fn in meta["files"]:
        with np.load(staged / fn, allow_pickle=False) as z:
            for key in z.files:
                col = key.split("__", 1)[1]
                v = z[key]
                shape = "" if v.ndim == 1 else "[" + ", ".join(str(k) for k in v.shape[1:]) + "]"
                unit, desc = spec["columns"][col]
                columns.setdefault(col, {"unit": unit, "description": desc, "dtype": f"{v.dtype}{shape}"})
    missing = set(spec["columns"]) - set(columns)
    if missing:
        raise ValueError(f"{name}: documented columns not in the files: {sorted(missing)}")
    return {"version": spec["version"], "revision": f"v{spec['version']}", "hf_repo": hf_repo("d", name),
            "repo_type": "dataset",
            **{k: spec[k] for k in ("title", "description", "license", "source", "verification", "citation", "tags")},
            **({"split_rule": spec["split_rule"]} if "split_rule" in spec else {}),
            "splits": {s: {"n": int(meta["rows"][s]), "description": spec["splits"][s]} for s in meta["rows"]},
            "columns": columns,
            "files": {fn: {"sha256": art.sha256_file(staged / fn), "size": (staged / fn).stat().st_size}
                      for fn in meta["files"]}}


def carry_versions(old: dict[str, Any] | None, new: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """``new`` with the release history: the previous entry moves under ``superseded`` when the version changed (its
    files lose ``bundled``: they now live only on the Hub, under the old tag), with the catalog's
    ``supersedes_reason`` and ``superseded_by`` naming the release that replaces it. The same version republished as
    ``v<version>.post<N>`` keeps that republication tag, because the files did not change (only the card or the derived
    Parquet/safetensors copies did). Without a previous release, or without a version change, there is no history."""
    if not old:
        return new
    if old["version"] == new["version"] and old["revision"].startswith(new["revision"] + ".post"):
        new = {**new, "revision": old["revision"]}       # same files republished (new card, derived formats)
    history = list(old.get("superseded", []))
    if old["version"] != new["version"]:
        prev = {"version": old["version"], "revision": old["revision"], "superseded_by": new["version"],
                "superseded_reason": spec.get("supersedes_reason", ""),
                "files": {f: {k: v for k, v in fs.items() if k != "bundled"} for f, fs in old["files"].items()}}
        history = [prev] + history
    return {**new, "superseded": history} if history else new


def write_manifest(models: dict[str, Any], datasets: dict[str, Any], path: str | Path | None = None) -> Path:
    """Write ``manifest.json`` (``path``; default: the package's, :data:`pinneapple_hub.zoo._artifacts.MANIFEST`) with
    its envelope -- the schema version, the Hub organisation and the note that it is generated -- and return the path
    written. The entries are written in the order given and the file is the same for the same entries."""
    path = Path(path) if path is not None else art.MANIFEST
    man = {"schema": 1, "hf_organization": HF_ORG,
           "note": "Generated by scripts/zoo/build_assets.py; do not edit by hand.", "models": models,
           "datasets": datasets}
    path.write_text(json.dumps(man, indent=1, sort_keys=False) + "\n")
    return path
