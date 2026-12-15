"""The AirfRANS pack on aiphysics.org: the index of its 200 cases, and one case's fields as arrays.

AirfRANS is the one problem on the platform where the geometry changes with every case: 200 different airfoil sections,
each with its own mesh (158k to 201k points, so the holdout mesh is per case too), two design inputs (``AoA``, ``Re``)
and four scored fields -- ``pressure`` (p/rho, m²/s²), ``Ux``, ``Uy`` and ``nu_t`` -- plus the two scalars the Spearman
test reads, ``Cl`` and ``Cd``.

The training export publishes more than the FAQ suggests. Reading the 200 cases settled four things worth stating
before anyone models them:

* ``training.csv`` carries **``Cl`` and ``Cd`` for every training case** ("reference scalars where public"), so the
  platform's headline Spearman can be computed here, on the training split, without the holdout;
* the **node count differs per case** (158,276 to 200,695), so nothing may assume one shared mesh -- unlike Mixing
  Tank, where every case sits on the same 4,096 nodes;
* the **field scales differ per case** (pressure minimum spans -351 to -64,466 across the split, ``Ux`` maximum 41.6 to
  204.2), which is what an incidence-dependent flow looks like: normalisation has to be per case or per feature, never
  one global constant;
* the airfoil's name encodes numbers -- ``airFoil2D_SST_36.622_11.319_3.941_5.424_1.0_16.283`` -- and the second one
  is the angle of attack (checked against ``training.csv`` for the whole split). The meaning of the rest is not
  published on the platform's pages, so :func:`airfoil_parameters` returns them as a tuple and names nothing;
* **the number of them is not fixed**: 111 cases carry six values and 89 carry five, the six-value ones adding a
  ``1.0`` before the last. A model taking them as a fixed-width vector therefore has to pad or drop, and this module
  does neither -- it returns the two lengths as published instead of inventing a missing value.

    from pinneapple_arena.aiphysics.airfrans import read_pack, load_case

    pack = read_pack("scarce-train-v1")          # the index: 200 cases, inputs, published Cl/Cd, parameters
    case = load_case(pack, "case0_85eb5a2c597a568b")
    case.points.shape, sorted(case.fields)       # (181794, 3), ['Ux', 'Uy', 'nu_t', 'pressure', 'sdf', 'surface']

The index is read without touching a single VTP; the fields are read one case at a time, because 200 cases of ~180k
nodes at six arrays do not belong in memory at once.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BENCHMARK_IDS", "SCORED_FIELDS", "GEOMETRY_FIELDS", "SCALARS", "INPUTS", "PackError", "AirfoilCase",
    "AirfoilPack", "CaseFields", "airfoil_parameters", "read_pack", "load_case", "PACK_URLS",
]

#: The three ids that score this pack, one per split; ``airfrans-full`` and ``airfoil-2d`` are refused.
BENCHMARK_IDS = ("airfrans-scarce", "airfrans-aoa", "airfrans-reynolds")

#: What the evaluator scores on the holdout mesh, per node (written as ``<name>_pred``).
SCORED_FIELDS = ("pressure", "Ux", "Uy", "nu_t")

#: Geometry the case carries as inputs, never as targets.
GEOMETRY_FIELDS = ("sdf", "surface")

#: The scalars the Spearman test reads.
SCALARS = ("Cl", "Cd")

INPUTS = ("AoA", "Re")

PACK_URLS = {
    "airfrans-scarce": "https://aiphysics-public-datasets-prod.s3.us-east-2.amazonaws.com/airfoil-2d/"
                       "scarce-train-v1.tar.gz",
    "airfrans-aoa": "https://aiphysics-public-datasets-prod.s3.us-east-2.amazonaws.com/airfoil-2d/aoa-train-v1.tar.gz",
    "airfrans-reynolds": "https://aiphysics-public-datasets-prod.s3.us-east-2.amazonaws.com/airfoil-2d/"
                         "reynolds-train-v1.tar.gz",
}


class PackError(ValueError):
    """The directory is not the pack's layout, or a case disagrees with the index that lists it."""


@dataclass(frozen=True)
class AirfoilCase:
    """One row of the index: what is known about a case before its mesh is opened."""
    case_id: str
    path: Path
    airfoil: str
    inputs: dict[str, float]
    scalars: dict[str, float] | None = None       # Cl and Cd, when the export publishes them
    n_points: int | None = None

    @property
    def parameters(self) -> tuple[float, ...]:
        return airfoil_parameters(self.airfoil)

    def as_dict(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "airfoil": self.airfoil, "inputs": dict(self.inputs),
                "scalars": dict(self.scalars or {}), "n_points": self.n_points,
                "parameters": list(self.parameters)}


@dataclass(frozen=True)
class AirfoilPack:
    """The split's index: every case, its inputs, its published scalars and its geometry's parameters."""
    root: Path
    cases: tuple[AirfoilCase, ...]
    fields: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.cases)

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(case.case_id for case in self.cases)

    def case(self, case_id: str) -> AirfoilCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(f"{case_id!r} is not in this pack ({len(self.cases)} cases, e.g. {self.case_ids[:3]})")

    def inputs_matrix(self, names: tuple[str, ...] = INPUTS) -> np.ndarray:
        return np.array([[case.inputs[name] for name in names] for case in self.cases], dtype=float)

    def scalars_matrix(self, names: tuple[str, ...] = SCALARS) -> np.ndarray | None:
        """The published ``Cl``/``Cd`` per case, or ``None`` when the export carries no scalars."""
        if any(not case.scalars for case in self.cases):
            return None
        return np.array([[case.scalars[name] for name in names] for case in self.cases], dtype=float)

    def as_dict(self) -> dict[str, Any]:
        points = [case.n_points for case in self.cases if case.n_points]
        return {"root": str(self.root), "cases": len(self.cases), "fields": list(self.fields),
                "inputs": list(INPUTS), "scalars": list(SCALARS), "publishes_scalars": self.scalars_matrix() is not None,
                "n_points_range": [min(points), max(points)] if points else None}


@dataclass(frozen=True)
class CaseFields:
    """One case's mesh as arrays: points, the scored fields, the geometry fields and the case's own scalars."""
    case: AirfoilCase
    points: np.ndarray                                 # (nodes, 3)
    fields: dict[str, np.ndarray]                      # every array the VTP carries, by its published name

    @property
    def scored(self) -> dict[str, np.ndarray]:
        return {name: self.fields[name] for name in SCORED_FIELDS}

    @property
    def surface_mask(self) -> np.ndarray:
        return np.asarray(self.fields.get("surface", np.zeros(len(self.points))), dtype=bool)

    def as_dict(self) -> dict[str, Any]:
        return {"case_id": self.case.case_id, "points": self.points.shape,
                "fields": {name: [float(np.nanmin(values)), float(np.nanmax(values))]
                           for name, values in self.fields.items()}}


def airfoil_parameters(name: str) -> tuple[float, ...]:
    """The numbers the release encodes in an airfoil name, as published, with no meaning attached.

    ``airFoil2D_SST_36.622_11.319_3.941_5.424_1.0_16.283`` -> six floats, and a five-value name returns five. The
    second one is the angle of attack on every case of the scarce split (checked against ``training.csv``); the others
    have no published meaning, so nothing here names them, and the lengths are not normalised: 111 cases of the split
    carry six and 89 carry five.
    """
    parts = name.split("_")
    values: list[float] = []
    for part in reversed(parts):
        try:
            values.append(float(part))
        except ValueError:
            break
    if not values:
        raise PackError(f"the airfoil name {name!r} carries no numeric parameters")
    return tuple(reversed(values))


def read_pack(root: str | Path) -> AirfoilPack:
    """Read ``training.csv`` and every case's ``case_meta.yml``; no mesh is opened.

    The index and the metadata must agree about the inputs and the scalars: a case whose ``case_meta.yml`` disagrees
    with its row is an error, because the row is what a training loop reads and the metadata is what the fields
    alongside it were written with.
    """
    directory = Path(root)
    index = directory / "training.csv"
    if not index.is_file():
        raise PackError(f"{directory} has no training.csv; it is not the published training export")
    try:
        import yaml  # noqa: PLC0415 - optional at import time, present with the arena extra
    except ImportError as error:  # pragma: no cover
        raise PackError("reading case_meta.yml needs pyyaml: pip install pyyaml") from error

    rows = list(csv.DictReader(index.open(encoding="utf-8")))
    if not rows:
        raise PackError(f"{index} is empty")
    cases: list[AirfoilCase] = []
    fields: tuple[str, ...] = ()
    for row in rows:
        case_dir = directory / row["case_path"]
        meta_path = case_dir / "case_meta.yml"
        if not meta_path.is_file():
            raise PackError(f"{case_dir} has no case_meta.yml")
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        declared = meta.get("global_values") or {}
        for key in INPUTS + SCALARS:
            if key in row and key in declared and not np.isclose(float(row[key]), float(declared[key]), rtol=1e-9):
                raise PackError(f"{case_dir}: training.csv says {key}={row[key]} and case_meta.yml says {declared[key]}")
        mesh_fields = tuple((meta.get("mesh") or {}).get("fields") or ())
        if mesh_fields and not fields:
            fields = mesh_fields
            missing = set(SCORED_FIELDS) - set(fields)
            if missing:
                raise PackError(f"{case_dir} declares fields {list(fields)}, missing {sorted(missing)} which this "
                                "benchmark scores")
        airfoil = row.get("airfoil") or str(declared.get("airfoil", ""))
        if not airfoil:
            raise PackError(f"{case_dir}: neither training.csv nor case_meta.yml names the airfoil")
        cases.append(AirfoilCase(
            case_id=case_dir.name, path=case_dir, airfoil=airfoil,
            inputs={name: float(row[name]) for name in INPUTS if name in row}
            or {name: float(declared[name]) for name in INPUTS if name in declared},
            scalars={name: float(row[name]) for name in SCALARS if row.get(name) not in (None, "")} or None,
            n_points=int((meta.get("mesh") or {}).get("num_points") or 0) or None,
        ))
    if not fields:
        raise PackError(f"{index} lists {len(cases)} cases and none of them declares its mesh fields")
    return AirfoilPack(root=directory, cases=tuple(cases), fields=fields)


def load_case(pack: AirfoilPack, case_id: str) -> CaseFields:
    """One case's points and every array the VTP carries, checked against what its metadata declares."""
    case = pack.case(case_id)
    try:
        import pyvista  # noqa: PLC0415 - optional extra, imported only when a case is read
    except ImportError as error:  # pragma: no cover
        raise PackError("reading the pack's case_data.vtp needs pyvista: pip install 'pinneapple[pyvista]'") from error
    try:
        mesh = pyvista.read(str(case.path / "case_data.vtp"))
    except Exception as error:  # pyvista raises its own reader errors
        raise PackError(f"cannot read {case.path / 'case_data.vtp'}: {error}") from error
    missing = [name for name in pack.fields if name not in mesh.point_data]
    if missing:
        raise PackError(f"{case.path.name}: the mesh carries {list(mesh.point_data)} and not {missing}")
    if case.n_points and mesh.points.shape[0] != case.n_points:
        raise PackError(f"{case.path.name}: case_meta.yml says {case.n_points} points and the mesh has "
                        f"{mesh.points.shape[0]}")
    return CaseFields(case=case, points=np.asarray(mesh.points, dtype=float),
                      fields={name: np.asarray(mesh.point_data[name]).reshape(-1) for name in pack.fields})
