"""An open dataset contract: someone else's simulations, described by a file instead of by a Python module.

The rest of this package benchmarks field surrogates over *samples* — one geometry, the points a model may read, the
field on them, and the design vector that makes the benchmark parametric. Until now a corpus became samples by
writing a module (``pinneapple_data.datasets.capsule_aeroheating.field_samples`` is the reference one). That is fine
for a corpus this repository ships and wrong for the case this module exists for: a person outside the project with
a folder of their own CFD runs should not have to write Python to be measured.

So a dataset is a directory and one ``dataset.json``:

    {
      "schema": "pinneapple-open-dataset-v1",
      "name": "centrifugal-pump-2d",
      "description": "1450 and 3500 rpm, five volutes, Q swept at each — steady RANS, 2-D, a commercial multiphysics platform export",
      "format": "npz",
      "coordinates": "xy",
      "time": null,
      "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
      "design": ["flow_rate_m3s", "rpm"],
      "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
      "cases": [
        {"id": "q005_r1450", "geometry_id": "volute_a", "path": "cases/q005_r1450.npz",
         "design": {"flow_rate_m3s": 0.005, "rpm": 1450}}
      ],
      "splits": {"fractions": [0.7, 0.15, 0.15], "by": "geometry", "seed": 0}
    }

What the file is asked to be honest about, because a benchmark that guesses is not a benchmark:

* **units**, per coordinates and per field. The literal ``"unknown"`` is allowed and recorded as such — the point is
  that the dataset says so, not that it is right.
* **the design vector**, per case, with the same keys on every case. This is what makes a study *parametric*: a model
  that never sees it can only interpolate the geometries it was trained on.
* **the split**, either explicit case ids or fractions drawn **by geometry id**, so two runs of the same shape never
  land on opposite sides of the split. Leakage is refused, not warned about.

An optional fifth block puts the **shape** in the design vector: ``"geometry": {"dxf": "geom/{geometry_id}.dxf"}``.
Each outline is read once and turned into the fixed descriptor of :mod:`.geometry` (area, perimeter, compactness,
aspect, gyration radius…) which travels as further channels — how a family of CAD outlines becomes a parametric
study without remeshing anything, and how a case gains a descriptor it did not have to tabulate by hand.

Reading is three formats out of the box: ``npz`` (one array file per case), ``csv`` (one table per case, columns
named) and ``vtk``/``vtu`` through pyvista when it is installed. A format this module does not read raises with the
list of the ones it does, instead of returning a plausible zero.

    >>> spec = OpenDatasetSpec.load("bench/pump/dataset.json")     # doctest: +SKIP
    >>> dataset = spec.build()                                      # doctest: +SKIP
    >>> len(dataset), sorted(dataset.splits)
    (24, ['test', 'train', 'val'])
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["OpenDatasetSpec", "OpenDatasetError", "SCHEMA", "FORMATS"]

SCHEMA = "pinneapple-open-dataset-v1"

#: Formats this module reads. ``vtk`` needs pyvista, which is an optional dependency of the repository.
FORMATS = ("npz", "csv", "vtk")

#: The units a dataset may decline to state. Recorded verbatim; never treated as a value.
UNKNOWN_UNIT = "unknown"


class OpenDatasetError(ValueError):
    """The ``dataset.json`` (or a file it points at) does not satisfy the contract."""


@dataclass(frozen=True)
class OpenDatasetSpec:
    """A validated description of somebody's corpus, ready to be read into ``FieldDataset`` samples."""

    path: Path
    name: str
    format: str
    coordinates: str | list[str]
    fields: dict[str, str]
    units: dict[str, str]
    design: tuple[str, ...]
    cases: tuple[dict[str, Any], ...]
    splits: dict[str, Any]
    time: str | None = None
    geometry: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    _shapes: dict[str, list[float]] = field(default_factory=dict, repr=False, compare=False)

    # -- reading ----------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> OpenDatasetSpec:
        """Read and validate a ``dataset.json``; every problem is one line of the raised error."""
        path = Path(path)
        if path.is_dir():
            path = path / "dataset.json"
        if not path.is_file():
            raise OpenDatasetError(f"{path} does not exist")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise OpenDatasetError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise OpenDatasetError(f"{path} must contain a JSON object")
        spec = cls(
            path=path,
            name=str(raw.get("name") or "").strip(),
            format=str(raw.get("format") or "npz").strip().lower(),
            coordinates=raw.get("coordinates", ""),
            fields=dict(raw.get("fields") or {}),
            units=dict(raw.get("units") or {}),
            design=tuple(raw.get("design") or ()),
            cases=tuple(raw.get("cases") or ()),
            splits=dict(raw.get("splits") or {}),
            time=raw.get("time"),
            geometry=dict(raw.get("geometry") or {}),
            description=str(raw.get("description") or "").strip(),
            raw=raw,
        )
        problems = spec.validate()
        if problems:
            raise OpenDatasetError(f"{path}:\n  " + "\n  ".join(problems))
        return spec

    # -- validation -------------------------------------------------------------------------------------------

    def validate(self) -> list[str]:
        """Every way this description could mislead a run, as a list of lines (empty when it is sound)."""
        problems: list[str] = []
        schema = self.raw.get("schema")
        if schema != SCHEMA:
            problems.append(f"schema must be {SCHEMA!r}, got {schema!r}")
        if not self.name:
            problems.append("name is required (it is what the report calls the dataset)")
        if self.format not in FORMATS:
            problems.append(f"format must be one of {list(FORMATS)}, got {self.format!r}")
        if self.format == "vtk":
            # a VTK file carries its own points: the coordinates come from the mesh, not from a named array
            if self.coordinates:
                problems.append("coordinates must be left empty for the vtk format: the mesh carries its own points")
        elif not self.coordinates:
            problems.append("coordinates is required (the array key or the column names that hold the point positions)")
        if not self.fields:
            problems.append("fields is required (at least one output field)")
        for out_name, key in self.fields.items():
            if not out_name or not key:
                problems.append("every field needs a non-empty output name and source key")
        if not self.cases:
            problems.append("cases is required and must not be empty")
        ids, geometry_ids = [], set()
        design_keys: set[str] | None = None
        seen_design: dict[str, set] = {}
        for i, case in enumerate(self.cases):
            where = f"cases[{i}]"
            case_id = str(case.get("id") or "").strip()
            if not case_id:
                problems.append(f"{where}: id is required")
            ids.append(case_id)
            geometry = str(case.get("geometry_id") or case_id).strip()
            geometry_ids.add(geometry)
            rel = case.get("path")
            if not rel:
                problems.append(f"{where}: path is required")
            elif not self._resolve(rel).is_file():
                problems.append(f"{where}: {rel} does not exist next to {self.path.name}")
            design = case.get("design") or {}
            if not isinstance(design, dict):
                problems.append(f"{where}: design must be an object of parameter -> number")
                continue
            keys = set(design)
            if design_keys is None:
                design_keys = keys
            elif keys != design_keys:
                problems.append(f"{where}: design has {sorted(keys)}, the first case has {sorted(design_keys)} — "
                                "every case must carry the same design parameters")
            for k, v in design.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    problems.append(f"{where}: design[{k!r}] must be a finite number, got {v!r}")
                seen_design.setdefault(k, set()).add(v)
        if ids and len(set(ids)) != len(ids):
            duplicated = sorted({i for i in ids if ids.count(i) > 1})
            problems.append(f"case ids must be unique; repeated: {duplicated}")
        declared = list(self.design)
        if declared:
            if design_keys is not None and set(declared) != design_keys:
                problems.append(f"design lists {sorted(declared)} but the cases carry {sorted(design_keys or [])}")
        elif design_keys is not None:
            problems.append("design must name the parameters the cases carry, in the order the model should read "
                            f"them: {sorted(design_keys)}")
        for key, values in seen_design.items():
            if len(values) <= 1:
                problems.append(f"design[{key!r}] has the same value on every case; a constant channel is not a "
                                "design parameter (drop it or vary it)")
        problems += self._geometry_problems(geometry_ids)
        for needed in ("coordinates", *self.fields):
            unit = self.units.get(needed)
            if not unit:
                problems.append(f"units[{needed!r}] is required; use {UNKNOWN_UNIT!r} when the dataset cannot say")
            elif not isinstance(unit, str):
                problems.append(f"units[{needed!r}] must be a string")
        return problems + self._split_problems(ids, geometry_ids)

    def _geometry_problems(self, geometry_ids: set[str]) -> list[str]:
        """The optional ``geometry`` block: a DXF per geometry, read into shape channels of the design vector."""
        if not self.geometry:
            return []
        template = self.geometry.get("dxf")
        if not isinstance(template, str) or "{geometry_id}" not in template:
            return ["geometry.dxf must be a path template that contains {geometry_id}, e.g. "
                    "\"geom/{geometry_id}.dxf\" — one outline per geometry, not one per case"]
        problems = []
        for geometry_id in sorted(geometry_ids):
            path = self._resolve(template.replace("{geometry_id}", geometry_id))
            if not path.is_file():
                problems.append(f"geometry.dxf: {template} resolves to {path.name} for geometry {geometry_id!r}, "
                                "which does not exist")
                continue
            try:
                from .geometry import DRAWS_GEOMETRY, read_outline
                outline = read_outline(path)
            except Exception as exc:
                problems.append(f"geometry.dxf: {path.name} cannot be read ({type(exc).__name__}: {exc})")
                continue
            missing = {k: v for k, v in outline.ignored.items() if k in DRAWS_GEOMETRY}
            if missing:
                # annotations (text, dimensions) are harmless; an entity that draws the shape is not, because a shape
                # read with a piece missing is not the shape the simulation ran on
                problems.append(f"geometry.dxf: {path.name} draws with entities this reader does not read "
                                f"({', '.join(f'{k} x{v}' for k, v in sorted(missing.items()))}); export the outline "
                                "as LINE/LWPOLYLINE/CIRCLE/ARC, or drop the geometry block")
        return problems

    def _split_problems(self, ids: list[str], geometry_ids: set[str]) -> list[str]:
        if not self.splits:
            return ["splits is required: {fractions: [..]} or explicit id lists per partition"]
        known = set(ids)
        problems: list[str] = []
        if "fractions" in self.splits:
            fractions = self.splits["fractions"]
            if not isinstance(fractions, (list, tuple)) or len(fractions) != 3:
                return ["splits.fractions must be three numbers (train, validation, test)"]
            if any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-6:
                problems.append("splits.fractions must be positive and sum to 1")
            if self.splits.get("by", "geometry") not in ("geometry", "case"):
                problems.append("splits.by must be 'geometry' (default) or 'case'")
            if self.splits.get("by", "geometry") == "geometry" and len(geometry_ids) < 3:
                problems.append(f"splits.by=geometry needs at least three geometry ids, found {len(geometry_ids)}")
            return problems
        if "fractions" in self.splits:
            return problems
        for name in ("train", "val", "test"):
            chosen = self.splits.get(name)
            if not isinstance(chosen, (list, tuple)) or not chosen:
                problems.append(f"splits.{name} must be a non-empty list of case ids")
                continue
            unknown = [c for c in chosen if c not in known]
            if unknown:
                problems.append(f"splits.{name} names cases that do not exist: {sorted(unknown)[:5]}")
        named = [c for name in ("train", "val", "test") for c in (self.splits.get(name) or [])]
        repeated = sorted({c for c in named if named.count(c) > 1})
        if repeated:
            problems.append(f"a case belongs to more than one partition: {repeated[:5]}")
        missing = sorted(known - set(named))
        if missing:
            problems.append(f"{len(missing)} case(s) belong to no partition, e.g. {missing[:5]}")
        by_geometry: dict[str, set[str]] = {}
        case_geometry = {c["id"]: str(c.get("geometry_id") or c["id"]) for c in self.cases}
        for name in ("train", "val", "test"):
            for case_id in self.splits.get(name) or []:
                if case_id in case_geometry:
                    by_geometry.setdefault(name, set()).add(case_geometry[case_id])
        names = list(by_geometry)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = by_geometry[a] & by_geometry[b]
                if shared:
                    problems.append(f"geometry {sorted(shared)[:3]} appears in both {a} and {b}: that is leakage")
        return problems

    # -- building ---------------------------------------------------------------------------------------------

    def build(self, *, max_nodes: int | None = None, seed: int = 0) -> Any:
        """Read every case into a ``FieldDataset`` with the split this description declares."""
        from .protocol import FieldDataset

        samples = []
        for case in self.cases:
            sample = self.read_case(case)
            if max_nodes is not None and sample.n_points > int(max_nodes):
                from .protocol import subsample_nodes
                one = FieldDataset(name=self.name, samples=[sample], splits={"train": [sample.id],
                                                                           "val": [sample.id],
                                                                           "test": [sample.id]})
                sample = subsample_nodes(one, int(max_nodes), seed=seed).samples[0]
            samples.append(sample)
        splits = self.resolve_splits()
        return FieldDataset(name=self.name, samples=samples, splits=splits)

    def read_case(self, case: dict[str, Any], *, subsample: int | None = None) -> Any:
        """One case, as a ``FieldSample`` — the point arrays, the field, and the design vector on every node."""
        from .protocol import FieldSample

        path = self._resolve(case["path"])
        arrays = _read(self.format, path, coordinates=self.coordinates, fields=self.fields, time=self.time)
        points = np.asarray(arrays["coordinates"], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] not in (2, 3):
            raise OpenDatasetError(f"{path.name}: coordinates must be (N, 2) or (N, 3), got {points.shape}")
        if points.shape[1] == 2:                             # the benchmark is three-dimensional everywhere
            points = np.concatenate([points, np.zeros((len(points), 1), np.float32)], axis=1)
        values = arrays["values"]
        if values.ndim < 2 or values.shape[0] != len(points):
            raise OpenDatasetError(f"{path.name}: the field must be (N, C) or (T, N, C) with N={len(points)}, "
                                   f"got {values.shape}")
        if not np.isfinite(values).all() or not np.isfinite(points).all():
            raise OpenDatasetError(f"{path.name}: the arrays carry NaN or infinite values")
        design = [float(case["design"][key]) for key in self.design]
        design += self.shape_channels(case)
        extra = np.repeat(np.asarray(design, np.float32)[None, :], len(points), axis=0) if design else None
        times = arrays.get("times")
        return FieldSample(id=str(case["id"]), points=points, values=np.asarray(values, np.float32),
                           extra=extra, times=times,
                           meta={"geometry_id": str(case.get("geometry_id") or case["id"]),
                                 "design": {k: float(case["design"][k]) for k in self.design},
                                 "units": dict(self.units), "source": str(path.name)})

    def shape_channels(self, case: dict[str, Any]) -> list[float]:
        """The DXF shape descriptor of this case's geometry, in ``DESCRIPTOR_NAMES`` order (empty without a block).

        This is what makes a corpus of outlines parametric without remeshing: the numbers travel in the design vector
        the model already reads, so a geometry the model never saw is a new row of channels, not a new file format."""
        if not self.geometry:
            return []
        from .geometry import DESCRIPTOR_NAMES, read_outline, shape_descriptor

        geometry_id = str(case.get("geometry_id") or case["id"])
        cached = self._shapes.get(geometry_id)
        if cached is None:
            template = str(self.geometry["dxf"])
            outline = read_outline(self._resolve(template.replace("{geometry_id}", geometry_id)))
            descriptor = shape_descriptor(outline)
            cached = [float(descriptor[name]) for name in DESCRIPTOR_NAMES]
            self._shapes[geometry_id] = cached
        return list(cached)

    def design_channel_names(self) -> list[str]:
        """Every channel of the design vector, in order: the declared parameters, then the DXF shape numbers."""
        names = list(self.design)
        if self.geometry:
            from .geometry import DESCRIPTOR_NAMES
            names += [f"dxf_{name}" for name in DESCRIPTOR_NAMES]
        return names

    def resolve_splits(self) -> dict[str, list[str]]:
        """The partition of case ids, drawn by geometry when the description gives fractions."""
        if "fractions" in self.splits:
            return self._fractional_splits()
        return {name: [str(c) for c in self.splits[name]] for name in ("train", "val", "test")}

    def _fractional_splits(self) -> dict[str, list[str]]:
        fractions = [float(f) for f in self.splits["fractions"]]
        by = str(self.splits.get("by", "geometry"))
        seed = int(self.splits.get("seed", 0))
        groups: dict[str, list[str]] = {}
        for case in self.cases:
            key = str(case.get("geometry_id") or case["id"]) if by == "geometry" else str(case["id"])
            groups.setdefault(key, []).append(str(case["id"]))
        keys = sorted(groups)
        np.random.default_rng(seed).shuffle(keys)
        n = len(keys)
        n_train = min(n - 2, max(1, round(n * fractions[0])))
        n_val = min(n - 1 - n_train, max(1, round(n * fractions[1])))
        chunks = (keys[:n_train], keys[n_train:n_train + n_val], keys[n_train + n_val:])
        out = {"train": [], "val": [], "test": []}
        for name, chunk in zip(("train", "val", "test"), chunks, strict=True):
            for key in chunk:
                out[name] += groups[key]
        return out

    # -- record -----------------------------------------------------------------------------------------------

    def fingerprint(self) -> str:
        """SHA-256 of the description and of every file it points at — the identity a result is filed under."""
        digest = hashlib.sha256(json.dumps(self.raw, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for case in sorted(self.cases, key=lambda c: str(c["id"])):
            path = self._resolve(case["path"])
            digest.update(str(case["id"]).encode("utf-8"))
            digest.update(_file_sha256(path).encode("ascii"))
        if self.geometry:
            template = str(self.geometry["dxf"])
            for geometry_id in sorted({str(c.get("geometry_id") or c["id"]) for c in self.cases}):
                digest.update(geometry_id.encode("utf-8"))
                digest.update(_file_sha256(self._resolve(template.replace("{geometry_id}", geometry_id)))
                              .encode("ascii"))
        return digest.hexdigest()

    def manifest(self) -> dict[str, Any]:
        """What a run writes next to its result: the contract, the split and the units, without the file contents."""
        return {"schema": SCHEMA, "name": self.name, "format": self.format, "description": self.description,
                "fields": dict(self.fields), "design": list(self.design), "units": dict(self.units),
                "n_cases": len(self.cases),
                "geometry_ids": sorted({str(c.get("geometry_id") or c["id"]) for c in self.cases}),
                "design_channels": self.design_channel_names(),
                "geometry": (dict(self.geometry) if self.geometry else {}),
                "splits": {k: len(v) for k, v in self.resolve_splits().items()},
                "fingerprint": self.fingerprint()}

    def _resolve(self, relative: Any) -> Path:
        return (self.path.parent / str(relative)).resolve()


# ---------------------------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------------------------


def _read(fmt: str, path: Path, *, coordinates: Any, fields: dict[str, str],
          time: str | None) -> dict[str, Any]:
    if fmt == "npz":
        return _read_npz(path, coordinates=coordinates, fields=fields, time=time)
    if fmt == "csv":
        return _read_csv(path, coordinates=coordinates, fields=fields, time=time)
    if fmt == "vtk":
        return _read_vtk(path, coordinates=coordinates, fields=fields, time=time)
    raise OpenDatasetError(f"unknown format {fmt!r}; this module reads {list(FORMATS)}")


def _stack(columns: list[np.ndarray], path: Path, what: str) -> np.ndarray:
    if not columns:
        raise OpenDatasetError(f"{path.name}: {what} produced no array")
    shapes = {c.shape for c in columns}
    if len(shapes) != 1:
        raise OpenDatasetError(f"{path.name}: every {what} must have the same shape, got {sorted(shapes)}")
    return np.stack(columns, axis=-1)


def _read_npz(path: Path, *, coordinates: Any, fields: dict[str, str], time: str | None) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        missing = [k for k in [coordinates, *fields.values()] if k not in keys]
        if missing:
            raise OpenDatasetError(f"{path.name}: missing array(s) {missing}; it has {sorted(keys)}")
        points = np.asarray(data[coordinates])
        values = _stack([np.asarray(data[key], dtype=np.float64) for key in fields.values()], path, "field")
        times = np.asarray(data[time]) if time and time in keys else None
    return {"coordinates": points, "values": values, "times": times}


def _read_csv(path: Path, *, coordinates: Any, fields: dict[str, str], time: str | None) -> dict[str, Any]:
    if isinstance(coordinates, str):
        raise OpenDatasetError(f"{path.name}: for the csv format, coordinates lists the column names, e.g. "
                               '["x", "y"] — not a single array key')
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        needed = [*coordinates, *fields.values()] + ([time] if time else [])
        missing = [c for c in needed if c not in header]
        if missing:
            raise OpenDatasetError(f"{path.name}: missing column(s) {missing}; it has {header}")
        rows: dict[str, list[float]] = {c: [] for c in needed}
        for line, row in enumerate(reader, start=2):
            for column in needed:
                raw = (row.get(column) or "").strip()
                if not raw:
                    raise OpenDatasetError(f"{path.name}:{line}: column {column!r} is empty")
                try:
                    rows[column].append(float(raw))
                except ValueError as exc:
                    raise OpenDatasetError(f"{path.name}:{line}: column {column!r} is not a number: {raw!r}") from exc
    points = np.stack([np.asarray(rows[c], dtype=np.float64) for c in coordinates], axis=-1)
    values = _stack([np.asarray(rows[key], dtype=np.float64) for key in fields.values()], path, "field")
    times = None
    if time:
        unique = sorted(set(rows[time]))
        if len(unique) == len(rows[time]):
            raise OpenDatasetError(f"{path.name}: the time column {time!r} never repeats, so there are no frames; "
                                   "drop it from the description for a steady field")
        frames = len(unique)
        if len(rows[time]) % frames:
            raise OpenDatasetError(f"{path.name}: {len(rows[time])} rows do not divide into {frames} frames")
        n = len(rows[time]) // frames
        values = values.reshape(frames, n, values.shape[-1])
        points = points[:n]
        times = np.asarray(unique, dtype=np.float64)
    return {"coordinates": points, "values": values, "times": times}


def _read_vtk(path: Path, *, coordinates: Any, fields: dict[str, str], time: str | None) -> dict[str, Any]:
    try:
        import pyvista as pv
    except Exception as exc:                                  # pragma: no cover - optional dependency
        raise OpenDatasetError(
            f"reading {path.name} needs pyvista, which is not installed ({type(exc).__name__}: {exc}); "
            "pip install pyvista, or export the case as npz/csv") from exc
    mesh = pv.read(str(path))
    points = np.asarray(mesh.points, dtype=np.float64)
    columns = []
    for key in fields.values():
        if key not in mesh.point_data:
            raise OpenDatasetError(f"{path.name}: point array {key!r} is missing; it has "
                                   f"{sorted(mesh.point_data.keys())}")
        columns.append(np.asarray(mesh.point_data[key], dtype=np.float64).reshape(len(points), -1))
    values = np.concatenate(columns, axis=-1)
    return {"coordinates": points, "values": values, "times": None}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
