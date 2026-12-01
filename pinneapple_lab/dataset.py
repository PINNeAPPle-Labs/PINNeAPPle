"""Datasets produced by experiment runs: samples written in shards, with a card describing them.

A sample is a dict: arrays (any shape) and scalars / strings (labels, parameters). Samples are buffered and
written as ``shard_XXXXX.npz`` (arrays stacked when shapes agree, else stored per sample) with a
``samples.jsonl`` index of the scalar fields, and ``card.json`` (schema with shapes, dtypes, units and value
ranges, sample count, provenance, licence, checksum). ``LabStore.export_dataset`` concatenates the datasets of
many runs into one training set.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from collections.abc import Iterator
from typing import Any

import numpy as np


def _require_zarr3() -> None:
    """A chunked dataset grows its arrays shard by shard, which zarr 2 only allows inside one chunk."""
    try:
        import zarr
    except ImportError as exc:                                   # pragma: no cover - zarr is a dependency of pp.data
        raise ImportError("format='zarr' needs the zarr package (pip install 'zarr>=3')") from exc
    major = int(str(zarr.__version__).split(".")[0])
    if major < 3:
        raise ValueError(f"a chunked dataset needs zarr>=3, this environment has {zarr.__version__}; "
                         "format='npz' needs no zarr at all")


class DatasetWriter:
    """Write the samples of one run as shards, or as a chunked Zarr store.

    ``format="npz"`` (the default, and what every existing dataset uses) writes ``shard_XXXXX.npz`` files.
    ``format="zarr"`` writes one Zarr group whose arrays are chunked by shard, so a reader can stream the dataset
    without materialising it (#443): the same ``samples.jsonl`` index describes both, and the card carries the same
    content hash over the written bytes.
    """
    def __init__(self, folder: str, *, name: str, description: str = "", units: dict[str, str] | None = None,
                 shard_size: int = 256, license: str = "", provenance: dict[str, Any] | None = None,
                 format: str = "npz"):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.name = name
        self.description = description
        self.units = units or {}
        self.shard_size = shard_size
        self.license = license
        self.provenance = provenance or {}
        self.n = 0
        self._buf: list[dict[str, Any]] = []
        self._shard = 0
        self._schema: dict[str, dict[str, Any]] = {}
        if format not in ("npz", "zarr"):
            raise ValueError(f"dataset format is 'npz' or 'zarr', not {format!r}")
        if format == "zarr":
            _require_zarr3()
        self.format = format
        self._group = None
        self._arrays: dict[str, Any] = {}
        self._array_keys: set[str] | None = None
        self._index = open(os.path.join(folder, "samples.jsonl"), "w")
        self._closed = False

    def add(self, **sample: Any) -> int:
        """Add one sample; returns its index within the dataset."""
        rec: dict[str, Any] = {}
        for k, v in sample.items():
            if isinstance(v, (str, bool, int, float, np.integer, np.floating)) or v is None:
                rec[k] = v.item() if isinstance(v, (np.integer, np.floating)) else v
                self._update_schema(k, None, v)
            else:
                a = np.asarray(v)
                rec[k] = a
                self._update_schema(k, a, None)
        self._buf.append(rec)
        idx = self.n
        self.n += 1
        if len(self._buf) >= self.shard_size:
            self._flush()
        return idx

    def _update_schema(self, k, arr, scalar):
        s = self._schema.setdefault(k, {"kind": "array" if arr is not None else "scalar"})
        if arr is not None:
            shape = list(arr.shape)
            if "shape" not in s:
                s["shape"], s["dtype"] = shape, str(arr.dtype)
            elif s["shape"] != shape:
                s["shape"] = "variable"
            if arr.size and np.issubdtype(arr.dtype, np.number):
                lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
                s["min"] = min(s.get("min", lo), lo)
                s["max"] = max(s.get("max", hi), hi)
        else:
            s["type"] = type(scalar).__name__
            if isinstance(scalar, (int, float, np.integer, np.floating)) and not isinstance(scalar, bool):
                s["min"] = min(s.get("min", float(scalar)), float(scalar))
                s["max"] = max(s.get("max", float(scalar)), float(scalar))
            elif isinstance(scalar, (str, bool)):
                vals = s.setdefault("values", [])
                if scalar not in vals and len(vals) < 50:
                    vals.append(scalar)

    def _flush(self) -> None:
        if not self._buf:
            return
        arrays: dict[str, Any] = {}
        keys = sorted({k for r in self._buf for k, v in r.items() if isinstance(v, np.ndarray)})
        for k in keys:
            vals = [r.get(k) for r in self._buf]
            if all(v is not None for v in vals) and len({v.shape for v in vals}) == 1:
                arrays[k] = np.stack(vals)
            elif self.format == "zarr":
                raise ValueError(
                    f"field {k!r} is not in every sample with one shape, so it cannot be a chunked array; a "
                    "ragged field needs format='npz', which stores such samples one by one")
            else:
                for i, v in enumerate(vals):
                    if v is not None:
                        arrays[f"{k}__{i}"] = v
        base = self.n - len(self._buf)
        if self.format == "zarr":
            self._append_zarr(arrays, base)
        else:
            path = os.path.join(self.folder, f"shard_{self._shard:05d}.npz")
            np.savez_compressed(path, **arrays)
        for i, r in enumerate(self._buf):
            meta = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
            meta.update({"_index": base + i, "_shard": self._shard, "_row": i})
            self._index.write(json.dumps(meta) + "\n")
        self._index.flush()
        self._buf = []
        self._shard += 1

    def _append_zarr(self, arrays: dict[str, Any], base: int) -> None:
        """Append one shard to the chunked store, creating each array on first sight.

        An array is chunked by ``shard_size`` along the sample axis, so a reader that asks for one shard reads one
        chunk and nothing else, and a run that writes millions of samples never holds more than a shard in memory.
        Each field is present in every shard, so the last partial shard is the only one that grows the store by less
        than a full chunk.
        """
        keys = set(arrays)
        if self._array_keys is None:
            self._array_keys = keys
        elif keys != self._array_keys:      # a field that appears later would leave the earlier rows blank
            missing, new = sorted(self._array_keys - keys), sorted(keys - self._array_keys)
            raise ValueError(f"a chunked dataset needs the same array fields in every shard: shard "
                             f"{self._shard} is missing {missing} and adds {new}; format='npz' stores per sample")
        import zarr
        if self._group is None:
            self._group = zarr.open_group(os.path.join(self.folder, "samples.zarr"), mode="w")
        for key, block in arrays.items():
            block = np.asarray(block)
            if key not in self._arrays:
                shape = (self.n, *block.shape[1:])
                chunks = (min(self.shard_size, max(1, block.shape[0])), *block.shape[1:])
                self._arrays[key] = self._group.create_array(key, shape=shape, chunks=chunks, dtype=block.dtype)
            arr = self._arrays[key]
            end = base + block.shape[0]
            if arr.shape[0] < end:
                arr.resize((end, *arr.shape[1:]))
            arr[base:end] = block

    def close(self) -> dict[str, Any]:
        if self._closed:
            return self.card()
        self._flush()
        self._index.close()
        card = self.card()
        with open(os.path.join(self.folder, "card.json"), "w") as f:
            json.dump(card, f, indent=1)
        self._closed = True
        return card

    def card(self) -> dict[str, Any]:
        h = hashlib.sha1()
        files = sorted(glob.glob(os.path.join(self.folder, "shard_*.npz")))
        if self.format == "zarr":
            files = sorted(p for p in glob.glob(os.path.join(self.folder, "samples.zarr", "**"), recursive=True)
                           if os.path.isfile(p) and "__pycache__" not in p)
        for p in files:
            with open(p, "rb") as f:
                h.update(f.read())
        return {"name": self.name, "description": self.description, "n_samples": self.n, "shards": self._shard,
                "format": self.format, "shard_size": self.shard_size,
                "schema": self._schema, "units": self.units, "license": self.license, "provenance": self.provenance,
                "sha1": h.hexdigest()}


def _read_zarr(folder: str, metas: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Stream a chunked dataset: one shard's slice of every array is in memory at a time."""
    import zarr
    group = zarr.open_group(os.path.join(folder, "samples.zarr"), mode="r")
    keys = [k for k in sorted(group.array_keys()) if "__" not in k]
    if not keys:                                                 # a dataset whose samples are all scalars
        yield from ({k: v for k, v in m.items() if not k.startswith("_")} for m in metas)
        return
    width = int(group[keys[0]].chunks[0])
    cache: dict[int, dict[str, np.ndarray]] = {}
    for m in metas:
        sh = m["_shard"]
        if sh not in cache:
            cache.clear()
            lo, hi = sh * width, min((sh + 1) * width, int(group[keys[0]].shape[0]))
            cache[sh] = {k: np.asarray(group[k][lo:hi]) for k in keys}
        block = cache[sh]
        sample = {k: v for k, v in m.items() if not k.startswith("_")}
        row = m["_row"]
        for k in keys:
            sample[k] = block[k][row]
        yield sample


def read_dataset(folder: str) -> Iterator[dict[str, Any]]:
    """Iterate over the samples of a dataset folder written by :class:`DatasetWriter`."""
    with open(os.path.join(folder, "samples.jsonl")) as f:
        metas = [json.loads(line) for line in f]
    if os.path.isdir(os.path.join(folder, "samples.zarr")):
        yield from _read_zarr(folder, metas)
        return
    cache: dict[int, Any] = {}
    for m in metas:
        sh = m["_shard"]
        if sh not in cache:
            cache.clear()
            cache[sh] = np.load(os.path.join(folder, f"shard_{sh:05d}.npz"))
        z = cache[sh]
        sample = {k: v for k, v in m.items() if not k.startswith("_")}
        row = m["_row"]
        for k in z.files:
            if "__" in k:
                base, i = k.rsplit("__", 1)
                if int(i) == row:
                    sample[base] = z[k]
            else:
                sample[k] = z[k][row]
        yield sample
