"""A folder of CFD cases -> a dataset -> a field surrogate -> the fields, Cd/Cl and a report (#562).

The parts of this were all in the library and the pipe between them was not: :mod:`pinneapple_data.ashton` reads the
AhmedML/DrivAerML/WindsorML cases and integrates a drag from a surface pressure, :mod:`pinneapple_data.cae.foam` reads
an OpenFOAM case and its fields, :class:`pinneapple_analysis.surrogate.geometry.GeometrySurrogate` trains a Transolver
or a PointNet on a point set and integrates an answer from its own field, and
:mod:`pinneapple_neural.lpm_stages.training` puts the reference operator framework's DoMINO behind the same three calls. What a user had to
write, and what this module now does once, is the eight lines in between: scan the folder, read every case into one
shape, write the dataset, split it by case, fit, predict, integrate, report — with the licence, the attribution, the
budget and the limitations travelling in the report instead of in somebody's head.

The shape everything is reduced to
----------------------------------
A case is one simulation. Its **surface** is the quadrature the force integral needs: one point per wetted face, its
outward unit normal, its area, and the surface field on it — the pressure coefficient ``cp``. Its **volume** is the
sampled interior field, carried for the volume surrogate and not mixed with the surface one: ``cp`` is not defined
inside the fluid, so a model that predicted it there would be learning a quantity nobody measured.

Three things follow from that and are enforced, not documented:

* the coefficients are **integrated from the predicted field**, ``C_d = -oint cp n_x dA / A_ref`` — the same formula
  the dataset's own loader uses (:meth:`pinneapple_data.ashton.loader.AshtonData.measured_forces`), so a wrong field
  cannot produce a right drag, and the two routes to the same number can be compared on any case;
* the truth a model is scored against is the number the case **reports** (AhmedML publishes ``force_mom_i.csv``, which
  is the CFD answer for that body); when a case reports nothing, the truth is the integral of its own field and the
  report says ``integral`` rather than pretending it read a published number;
* the split is by **case**, never by point or by face: two halves of one body either side of the split is a leak.

Two layouts, one record
-----------------------
``layout="ashton"`` reads ``run_<i>/boundary_<i>.vtp`` + ``force_mom_<i>.csv`` + ``geo_parameters_<i>.csv`` (the three
published automotive datasets, through :mod:`pinneapple_data.ashton.loader`), and ``layout="openfoam"`` reads a folder
of OpenFOAM case directories: ``constant/polyMesh`` for the mesh, the latest time directory for the fields, the
``wall``-type patches for the surface, and the optional ``force_mom.csv`` / ``geo_parameters.csv`` files beside the
case for the reported coefficients and the design parameters (the same names, so a case can be moved between the two
layouts without rewriting anything). ``layout="auto"`` (the default) finds both in one folder.

The AhmedML acceptance run, and what it needs
---------------------------------------------
The benchmark of #562 is AhmedML (CC-BY-SA 4.0, arXiv:2407.20801): train on a set of the 500 bodies, predict the
surface ``cp`` of bodies the model never saw, integrate their Cd, and put the error beside a published number. It is
one documented command, and it is **not** run by the test suite:

    python -m benchmarks.ahmedml_cd --root ~/data/ashton/ahmedml --limit 40 --epochs 30

That command needs the dataset on disk. Nothing here downloads it (the tests must run with no network, and 2 TB is not
a test fixture): fetch the surface and force files of the runs you want with
:func:`pinneapple_data.ashton.loader.fetch` — ``fetch("surface", i)`` is 82 MB and ``fetch("forces", i)`` is 66 KB —
or take the whole thing from the dataset card. The test suite instead proves the pipeline end to end on cases it
writes itself (:mod:`tests.test_case_surrogate_pipeline`): a folder of minimal OpenFOAM cases -> dataset -> a
quadrature-point Transolver whose training takes seconds -> the fields and Cd -> the report. **No AhmedML number is
produced or claimed by any test**, and none is quoted in this module: the report carries the published numbers it
compared against, and only when a run actually read the data.

What this does not do: it does not fetch anything, it does not train a model worth shipping (the benchmark's budget is
in every report), it does not predict the volume field unless asked (``points="volume"``), and it does not put
the reference operator framework's DoMINO behind the surface pipeline unless asked (``family="domino"``) — which needs ``physicsnemo``
installed, and says so with the install line when it is not. That DoMINO goes through
:class:`pinneapple_neural.lpm_stages.training.DoMINOMember`, the library's point-cloud bridge to the reference operator framework's model;
:mod:`pinneapple_neural.physicsnemo_bridge` is the *grid* bridge (FNO and MeshGraphNet on a regular lattice) and has
nothing to say about a car's surface. And ``DoMINO`` is not ``pinneapple_physics.pinn_solver.domino``, which was a
domain-decomposition PINN called ``DomainDecompositionPINN`` since #562 — the name is the only thing the two ever
shared.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field as _field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DATASET_SCHEMA",
    "REPORT_SCHEMA",
    "CaseRecord",
    "CaseSet",
    "CaseSurface",
    "CaseVolume",
    "DECLARED_DATASET",
    "Surrogate",
    "build_dataset",
    "evaluate",
    "force_coefficients",
    "load_dataset",
    "markdown",
    "open_cases",
    "pressure_integral",
    "report",
    "run",
    "scan_cases",
    "split_cases",
    "train",
]

DATASET_SCHEMA = "pinneapple.case_surrogate.dataset/1"
REPORT_SCHEMA = "pinneapple.case_surrogate.report/1"

#: The dataset a report quotes published numbers from, when the cases came from one. AhmedML is the acceptance
#: benchmark of #562 and the only one whose Cd the pipeline integrates against a published value.
DECLARED_DATASET = "ahmedml"

#: Files read from a case directory, by the layout that owns the name. Everything else in the folder is left alone:
#: a 5.6 GB ``volume_i.vtu`` next to a 82 MB surface is why the reader takes a whitelist and not the directory.
_GEOMETRY_FILES = ("force_mom.csv", "geo_parameters.csv")


# ------------------------------------------------------------------------------------------------------- the data
@dataclass
class CaseSurface:
    """The wetted surface of one case as the quadrature the force integral needs.

    ``points`` is one point per face (its centre), ``normals`` the outward unit normal there, ``areas`` the face area,
    and ``values`` the surface field on that face -- the pressure coefficient ``cp`` for every case this pipeline
    reads. Face centres and not vertices, because an area belongs to a face and a vertex does not have one.
    """

    points: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        self.points = np.ascontiguousarray(self.points, dtype=np.float64).reshape(-1, 3)
        self.normals = np.ascontiguousarray(self.normals, dtype=np.float64).reshape(-1, 3)
        self.areas = np.ascontiguousarray(self.areas, dtype=np.float64).reshape(-1)
        self.values = np.ascontiguousarray(self.values, dtype=np.float64).reshape(-1)
        n = len(self.points)
        if not n:
            raise ValueError("CaseSurface: a case with no wetted face cannot be trained on")
        if len(self.normals) != n or len(self.areas) != n or len(self.values) != n:
            raise ValueError(f"CaseSurface: {n} points against {len(self.normals)} normals, {len(self.areas)} areas "
                             f"and {len(self.values)} values")

    @property
    def n_faces(self) -> int:
        return int(self.points.shape[0])

    @property
    def area(self) -> float:
        return float(self.areas.sum())

    @property
    def closedness(self) -> float:
        """``|oint n dA| / A``: ~0 for a closed body, ~1 for an open sheet. A surface whose winding is inconsistent
        gives a force integral that is wrong in a way no residual will show, so the report carries this."""
        total = max(self.area, 1e-30)
        return float(np.linalg.norm((self.areas[:, None] * self.normals).sum(axis=0)) / total)

    def subset(self, index: np.ndarray) -> CaseSurface:
        return CaseSurface(self.points[index], self.normals[index], self.areas[index], self.values[index])


@dataclass
class CaseVolume:
    """Sampled interior points of one case and the volume fields read there (``p``, ``U``, ... as the case has them).

    Kept beside the surface and never mixed with it: the surface field is ``cp``, and the volume is where a solver
    writes the flow rather than a coefficient.
    """

    points: np.ndarray
    fields: dict[str, np.ndarray] = _field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.ascontiguousarray(self.points, dtype=np.float64).reshape(-1, 3)
        self.fields = {k: np.ascontiguousarray(v, dtype=np.float64).reshape(-1) for k, v in self.fields.items()}
        for name, values in self.fields.items():
            if len(values) != len(self.points):
                raise ValueError(f"CaseVolume: field {name!r} has {len(values)} values for {len(self.points)} points")

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


@dataclass
class CaseRecord:
    """One case: what the solver produced on a surface, and what it reported about the body."""

    name: str
    surface: CaseSurface
    layout: str = "openfoam"
    volume: CaseVolume | None = None
    #: the design parameters of this case (a slant angle, a rear-window height). They condition the model; a case
    #: folder that carries none trains unconditioned, which the report says.
    parameters: dict[str, float] = _field(default_factory=dict)
    #: the force coefficients the case *reports*, if it reports any -- the truth a prediction is scored against.
    coefficients: dict[str, float] = _field(default_factory=dict)
    meta: dict[str, Any] = _field(default_factory=dict)
    #: whether ``cd``/``cl`` came from the case's own report or from integrating its field: the report distinguishes
    #: "a published number the surrogate has to reproduce" from "a number this pipeline computed twice".
    truth_source: str = "integral"
    file: str = ""

    def integrals(self, a_ref: float) -> dict[str, float]:
        """Cd and Cl of this case: what it reports when it reports it, else the integral of its own field."""
        if "cd" in self.coefficients or "cl" in self.coefficients:
            return {"cd": float(self.coefficients.get("cd", float("nan"))),
                    "cl": float(self.coefficients.get("cl", float("nan")))}
        return force_coefficients(self.surface.values, self.surface.areas, self.surface.normals, a_ref=a_ref)

    def sample(self, *, a_ref: float, field: str = "cp", points: str = "surface", conditions: dict | None = None):
        """This case as the surrogate interface's :class:`GeometrySample`.

        ``integrals`` carries the Cd/Cl of the case, so the model's own integral can be compared with it pointwise and
        the interface's ranking metric has something to rank.
        """
        from pinneapple_analysis.surrogate.geometry import GeometrySample

        conditions = {k: float(v) for k, v in (self.parameters if conditions is None else conditions).items()}
        if points == "volume":
            if self.volume is None:
                raise ValueError(f"{self.name}: no volume points were read, so there is no volume target to fit")
            if field not in self.volume.fields:
                raise ValueError(f"{self.name}: the volume carries {sorted(self.volume.fields)} and no {field!r}")
            return GeometrySample(points=self.volume.points, fields={field: self.volume.fields[field]},
                                  conditions=conditions, name=self.name)
        return GeometrySample(points=self.surface.points, normals=self.surface.normals,
                              elements={"area": self.surface.areas}, fields={field: self.surface.values},
                              conditions=conditions, integrals=self.integrals(a_ref), name=self.name)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "layout": self.layout, "n_faces": self.surface.n_faces,
                "surface_area": round(self.surface.area, 6), "closedness": round(self.surface.closedness, 6),
                "n_volume": 0 if self.volume is None else self.volume.n_points,
                "volume_fields": sorted(self.volume.fields) if self.volume is not None else [],
                "parameters": dict(self.parameters), "coefficients": dict(self.coefficients),
                "truth_source": self.truth_source, "file": self.file, **self.meta}


@dataclass
class CaseSet:
    """A folder of cases as one thing: the records, the licence and attribution they carry, and what was skipped."""

    cases: list[CaseRecord]
    root: str = ""
    layout: str = "auto"
    dataset: str = ""
    field: str = "cp"
    a_ref: float = 1.0
    licence: str = ""
    attribution: str = ""
    notes: list[str] = _field(default_factory=list)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)

    @property
    def names(self) -> list[str]:
        return [case.name for case in self.cases]

    def describe(self) -> dict[str, Any]:
        return {"root": self.root, "layout": self.layout, "dataset": self.dataset, "field": self.field,
                "a_ref": self.a_ref, "licence": self.licence, "attribution": self.attribution,
                "n_cases": len(self.cases), "notes": list(self.notes),
                "parameters": sorted({k for case in self.cases for k in case.parameters})}


# ------------------------------------------------------------------------------------------------ scanning
def scan_cases(root: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """The cases under ``root``, with the layout each one is written in.

    A folder is a case when it holds ``constant/polyMesh``; a ``run_<i>`` folder holding a ``boundary_*`` surface is a
    case of one of the Ashton datasets. ``root`` itself may be a single case. Anything else in the folder is ignored,
    and a folder that holds neither raises with what the reader was looking for -- an empty result would let a typo in
    a path turn into a "the model did not learn" investigation.
    """
    base = Path(root).expanduser()
    if not base.is_dir():
        raise FileNotFoundError(f"{base} is not a directory: point `root` at a folder of cases (or at one case)")

    def layout_of(folder: Path) -> str | None:
        if (folder / "constant" / "polyMesh").is_dir():
            return "openfoam"
        if re.fullmatch(r"run_\d+", folder.name) and any(folder.glob("boundary_*.vt*")):
            return "ashton"
        return None

    if layout_of(base):
        found = [{"name": base.name, "path": base, "layout": layout_of(base)}]
    else:
        found = []
        for child in sorted(base.iterdir()):
            if child.is_dir() and layout_of(child):
                found.append({"name": child.name, "path": child, "layout": layout_of(child)})
    if not found:
        raise ValueError(
            f"no CFD case under {base}. A case is either a folder with constant/polyMesh (an OpenFOAM case) or a "
            f"run_<i> folder holding boundary_<i>.vtp/.vtu (an Ashton-dataset case); this folder holds "
            f"{sorted(p.name for p in base.iterdir())[:12]}")
    return found[: int(limit)] if limit else found


# ------------------------------------------------------------------------------------------------ reading
def _safe(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", name).strip("_") or "case"


def _cell_centres(surface) -> np.ndarray:
    """Centre of every cell of a VTK surface: the mean of its vertices (right for the polygons these files hold)."""
    points, connectivity, offsets = surface.points, surface.connectivity, surface.offsets
    sizes = np.diff(offsets)
    totals = np.add.reduceat(points[connectivity], offsets[:-1], axis=0)
    return totals / np.maximum(sizes, 1)[:, None]


def _read_ashton_case(data: Any, run: int, *, field: str, surface_points: int | None, volume_points: int,
                      volume_fields: Iterable[str] | None, seed: int) -> CaseRecord:
    """One case of an Ashton-layout dataset: the surface file's field, its quadrature, its forces and parameters."""
    from pinneapple_data.ashton.vtk_xml import face_area_normals, node_area_normals

    case = data.case(run)
    name, values, location = case.field_of(field)
    surface = case.surface(arrays=[name])
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if location == "cell":
        areas, normals = face_area_normals(surface)
        points = _cell_centres(surface)
    else:                                         # WindsorML's per-point quadrature
        areas, normals = node_area_normals(surface)
        points = np.asarray(surface.points, dtype=np.float64)
    record = CaseRecord(name=f"run_{run}", surface=CaseSurface(points, normals, areas, values), layout="ashton",
                        parameters=dict(case.parameters),
                        coefficients={k: float(v) for k, v in case.forces.items() if k in ("cd", "cl", "cs")},
                        truth_source="reported" if "cd" in case.forces else "integral",
                        meta={"dataset": data.id, "run": int(run), "surface_field": name, "location": location,
                              "surface_file": str(case.surface_path)})
    if surface_points and record.surface.n_faces > int(surface_points):
        rng = np.random.default_rng(seed + int(run))
        index = np.sort(rng.choice(record.surface.n_faces, size=int(surface_points), replace=False))
        record.surface = record.surface.subset(index)
        record.meta["surface_points"] = int(surface_points)
    if volume_points and "volume" in case.files:
        sampled = data.volume_subsample(run, count=int(volume_points), seed=seed, fields=volume_fields)
        fields = {k: v for k, v in sampled.items() if k not in ("points", "_index")}
        record.volume = CaseVolume(sampled["points"], fields)
    return record


def _case_files(directory: Path) -> dict[str, bytes]:
    """The files a case reader needs, as ``{relative path: bytes}``: the mesh, the latest time, nothing else.

    A whitelist rather than a copy of the folder, because the folders are large (an AhmedML case is 5.6 GB of volume
    file) and because a reader that walks a directory picks up whatever else somebody left there.
    """
    files: dict[str, bytes] = {}
    poly = directory / "constant" / "polyMesh"
    for name in ("points", "faces", "owner", "neighbour", "boundary"):
        for candidate in (poly / name, poly / f"{name}.gz"):
            if candidate.is_file():
                files[f"constant/polyMesh/{candidate.name}"] = candidate.read_bytes()
                break
    times = sorted((p.name for p in directory.iterdir() if p.is_dir() and _is_time(p.name)), key=float)
    if times:
        latest = directory / times[-1]
        for path in sorted(latest.iterdir()):
            if path.is_file() and not path.name.startswith("."):
                files[f"{times[-1]}/{path.name}"] = path.read_bytes()
    return files


def _is_time(name: str) -> bool:
    try:
        float(name)
        return True
    except ValueError:
        return False


def _side_files(directory: Path) -> tuple[dict[str, float], dict[str, float]]:
    """``force_mom.csv`` and ``geo_parameters.csv`` beside a case, when the folder carries them.

    The same two names the Ashton layout uses (:mod:`pinneapple_data.ashton.loader`), so a case exported from one
    layout reads in the other without a translation table; a folder with neither trains and scores against the
    integral of its own field, which the report labels as exactly that.
    """
    from pinneapple_data.ashton.loader import read_force_csv, read_parameters

    coefficients, parameters = {}, {}
    if (directory / "force_mom.csv").is_file():
        coefficients = {k: v for k, v in read_force_csv(directory / "force_mom.csv").items()
                        if k in ("cd", "cl", "cs")}
    if (directory / "geo_parameters.csv").is_file():
        parameters = read_parameters(directory / "geo_parameters.csv")
    return coefficients, parameters


def _read_openfoam_case(directory: Path, *, field: str, u_inf: float, rho: float, patch_types: Iterable[str],
                        surface_points: int | None, volume_points: int, volume_fields: Iterable[str] | None,
                        seed: int) -> CaseRecord:
    """One OpenFOAM case: the mesh, the latest time's fields, and the ``wall`` patches as the wetted surface."""
    from pinneapple_data.cae import compare as _compare
    from pinneapple_data.cae import foam
    from pinneapple_data.cae import geometry as _geometry

    files = _case_files(directory)
    mesh = foam.read_polymesh(files)
    if not foam.time_dirs(files):
        raise ValueError(f"{directory}: constant/polyMesh is there but no numeric time directory holds a field; "
                         "run the solver (or copy its last time directory in)")
    foam.read_time(files, mesh)                       # every vol field of the latest time, into cell_data
    if not mesh.cell_data:
        raise ValueError(f"{directory}: the latest time directory holds no volume field the reader recognises")

    scalars = [name for name, values in mesh.cell_data.items() if np.ndim(values) == 1]
    chosen = field if field in scalars else next((n for n in ("Cp", "cp") if n in scalars), None)
    chosen = chosen or next((n for n in ("p", "p_rgh") if n in scalars), None)
    chosen = chosen or (scalars[0] if scalars else None)
    if chosen is None:
        raise ValueError(f"{directory}: no scalar field to read; the case carries {sorted(mesh.cell_data)}")
    dimensionless = bool(re.match(r"^cp", chosen, re.IGNORECASE))
    q = 1.0 if dimensionless else 0.5 * float(rho) * float(u_inf) ** 2
    if q <= 0:
        raise ValueError(f"rho * U^2 must be positive to normalise {chosen!r} into a pressure coefficient")

    boundary = mesh.boundary_values.get(chosen)
    if boundary is None:
        raise ValueError(f"{directory}: the field {chosen!r} has no boundary values, so the wetted surface has no "
                         "pressure to read; the pipeline reads a field that was written with its boundaryField")

    fm = _geometry.face_mesh(mesh)
    fg = _geometry.face_geometry(fm)
    wanted = tuple(str(t) for t in patch_types)
    waves = [k for k, (name, kind) in enumerate(zip(fm.patch_names, fm.patch_types, strict=False))
             if kind in wanted or name in wanted]
    if not waves:
        raise ValueError(f"{directory}: no patch is of type {list(wanted)}; the patches are "
                         f"{sorted(zip(fm.patch_names, fm.patch_types, strict=False))}. Pass patch_types= to choose the body.")
    faces, values = [], []
    offset = mesh.poly.n_internal                  # boundary faces are stored after the internal ones
    for k in waves:
        patch = mesh.poly.patches[k]
        start = patch["startFace"] - mesh.poly.n_internal
        local = np.arange(start, start + patch["nFaces"])
        faces.append(local + offset)
        values.append(boundary[local] / q)
    face_index = np.concatenate(faces)
    cp = np.concatenate(values)
    area_vectors = fg["areas"][face_index]
    areas = np.linalg.norm(area_vectors, axis=1)
    keep = areas > 1e-14
    surface = CaseSurface(fg["centres"][face_index][keep], area_vectors[keep] / areas[keep, None], areas[keep],
                          cp[keep])
    coefficients, parameters = _side_files(directory)
    record = CaseRecord(name=directory.name, surface=surface, layout="openfoam", parameters=parameters,
                        coefficients=coefficients, truth_source="reported" if "cd" in coefficients else "integral",
                        meta={"case": str(directory), "surface_field": chosen, "normalisation": q,
                              "patches": [fm.patch_names[k] for k in waves]})
    if surface_points and record.surface.n_faces > int(surface_points):
        rng = np.random.default_rng(seed)
        index = np.sort(rng.choice(record.surface.n_faces, size=int(surface_points), replace=False))
        record.surface = record.surface.subset(index)
        record.meta["surface_points"] = int(surface_points)
    if volume_points:
        centres, _volumes = _compare.cell_centres_volumes(mesh)
        wanted_fields = list(volume_fields) if volume_fields else [chosen]
        available = {k: v for k, v in mesh.cell_data.items() if k in wanted_fields and np.ndim(v) == 1}
        if available:
            rng = np.random.default_rng(seed + 1)
            size = min(int(volume_points), len(centres))
            index = np.sort(rng.choice(len(centres), size=size, replace=False))
            record.volume = CaseVolume(centres[index], {k: v[index] / q for k, v in available.items()})
    return record


def open_cases(root: str | Path, *, layout: str = "auto", limit: int | None = None, field: str = "cp",
               a_ref: float | None = None, surface_points: int | None = None, volume_points: int = 0,
               volume_fields: Iterable[str] | None = None, seed: int = 0, dataset: str = DECLARED_DATASET,
               u_inf: float = 1.0, rho: float = 1.0, patch_types: Iterable[str] = ("wall",),
               on_error: str = "raise") -> CaseSet:
    """Read every case under ``root`` into the one shape the rest of the module speaks.

    ``surface_points`` caps how many wetted faces are kept per case (a random subset, seeded, **with their areas**): the
    integral of a subsampled surface is still the integral of the body, to O(1/sqrt(n)), which is what makes a
    1.1-million-face AhmedML surface trainable on a laptop. ``None`` keeps every face. ``a_ref`` is the reference area
    the coefficients are divided by; it defaults to the dataset's published one for an Ashton layout and to half the
    ``|n_x|``-weighted wetted area (the projected frontal area of a closed body) otherwise. For an Ashton layout ``field``
    names one of the dataset's roles (``cp``, ``pressure``, ``wall_shear``, ``y_plus``); for an OpenFOAM case it names a
    volume field and falls back to ``Cp``/``p`` in that order.
    """
    base = Path(root).expanduser()
    found = scan_cases(base, limit=limit)
    if layout != "auto":
        found = [item for item in found if item["layout"] == layout]
        if not found:
            raise ValueError(f"no {layout!r} case under {base} (scan_cases found the other layout only)")
    ashton = [item for item in found if item["layout"] == "ashton"]
    data = None
    if ashton:
        from pinneapple_data.ashton.loader import open_dataset

        data = open_dataset(dataset, root=base)
        if a_ref is None:
            a_ref = float(data.dataset.a_ref)
    if a_ref is None:
        a_ref = 0.0                                    # filled per case from its own surface below
    records, notes = [], []
    for item in found:
        try:
            if item["layout"] == "ashton":
                run = int(re.fullmatch(r"run_(\d+)", item["path"].name).group(1))
                record = _read_ashton_case(data, run, field=field, surface_points=surface_points,
                                           volume_points=volume_points, volume_fields=volume_fields, seed=seed)
            elif item["layout"] == "openfoam":
                record = _read_openfoam_case(item["path"], field=field, u_inf=u_inf, rho=rho,
                                             patch_types=patch_types, surface_points=surface_points,
                                             volume_points=volume_points, volume_fields=volume_fields, seed=seed)
            else:                                      # pragma: no cover - scan_cases only emits the two
                raise ValueError(f"unknown layout {item['layout']!r}")
        except Exception as exc:                       # noqa: BLE001 - the policy below decides what an error costs
            if on_error == "raise":
                raise
            notes.append(f"{item['name']} was skipped: {type(exc).__name__}: {exc}")
            continue
        records.append(record)
    if not records:
        raise ValueError(f"no case under {base} could be read; {len(notes)} failed and none succeeded: {notes[:3]}")
    if not a_ref:                                     # nothing published one: the projected area of the bodies
        areas = np.concatenate([record.surface.areas for record in records])
        nx = np.concatenate([np.abs(record.surface.normals[:, 0]) for record in records])
        a_ref = 0.5 * float((areas * nx).sum() / len(records))
        notes.append(f"no reference area was published: A_ref = {a_ref:.6g} m2 is half the |n_x|-weighted wetted area "
                     "of the cases (the projected frontal area of a closed body), computed here")
    if data is not None and not records[0].parameters:
        notes.append("the cases carry no design parameters: the surrogate is fitted unconditioned (geometry only)")
    return CaseSet(cases=records, root=str(base), layout=layout, dataset=dataset if data else "", field=field,
                   a_ref=float(a_ref), licence=data.licence if data is not None else "",
                   attribution=data.attribution if data is not None else "", notes=notes)


# -------------------------------------------------------------------------------------------- the force integral
def force_coefficients(cp: Any, areas: Any, normals: Any, *, a_ref: float) -> dict[str, float]:
    """``C_d = -oint cp n_x dA / A_ref``, ``C_l = -oint cp n_z dA / A_ref`` -- the surface integral of the field.

    The formula AhmedML's own loader integrates with (:meth:`pinneapple_data.ashton.loader.AshtonData.
    measured_forces`): x is the free stream, z is up, and the sign is the one that makes a suction on the back of a body
    push it forward. One route to the coefficients means the field and the number cannot disagree.
    """
    cp = np.asarray(cp, dtype=np.float64).reshape(-1)
    weights = np.asarray(areas, dtype=np.float64).reshape(-1)
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    if not (len(cp) == len(weights) == len(normals)):
        raise ValueError(f"the integral needs one value, one area and one normal per face: {len(cp)}, {len(weights)}, "
                         f"{len(normals)}")
    if a_ref <= 0:
        raise ValueError("a_ref must be positive: the coefficients are a force divided by it")
    force = -(cp * weights) @ normals
    return {"cd": float(force[0] / a_ref), "cl": float(force[2] / a_ref), "cs": float(force[1] / a_ref)}


def pressure_integral(*, a_ref: float, field: str = "cp"):
    """The ``integrate`` callable the surrogate interface asks for, with the reference area bound to it.

    Closed over ``a_ref`` rather than read from the conditions, because the reference area is a property of the
    experiment, not of the design point: a model that could be asked to change it could be asked to report a drag
    nobody measured.
    """
    def integrate(*, fields: dict[str, np.ndarray], normals: np.ndarray, elements: dict[str, np.ndarray],
                  **_: Any) -> dict[str, float]:
        if "area" not in elements:
            raise ValueError("the force integral needs elements['area']: a face's area is what carries its pressure")
        return force_coefficients(fields[field], elements["area"], normals, a_ref=a_ref)

    return integrate


# ------------------------------------------------------------------------------------------------ the dataset
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dataset(root: str | Path, out_dir: str | Path, *, open_kwargs: dict[str, Any] | None = None,
                  source: str = "") -> dict[str, Any]:
    """Read the cases and write them as a dataset: one ``.npz`` per case and a manifest that lists every hash.

    A dataset is the thing that makes a run reproducible and a model auditable: the manifest carries the licence, the
    attribution, the reference area, the field, how many faces survived the cap and the SHA-256 of each file, so a
    model trained on it can say which data it saw and under what terms (CC-BY-SA travels with anything derived from it).
    """
    out = Path(out_dir)
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    for stale in cases_dir.glob("*.npz"):           # a second run must leave the dataset it describes, not a union
        stale.unlink()
    opened = open_cases(root, **(open_kwargs or {}))
    started = time.monotonic()
    records = []
    for case in opened:
        name = _safe(case.name)
        path = cases_dir / f"{name}.npz"
        payload = {"points": case.surface.points, "normals": case.surface.normals, "areas": case.surface.areas,
                   "values": case.surface.values}
        if case.volume is not None:
            payload["volume_points"] = case.volume.points
            for key, values in case.volume.fields.items():
                payload[f"volume_{key}"] = values
        np.savez(path, **payload)
        case.file = f"cases/{path.name}"
        records.append({"name": case.name, "file": case.file, "sha256": _sha256(path),
                        "n_surface": case.surface.n_faces, "n_volume": 0 if case.volume is None
                        else case.volume.n_points,
                        "parameters": dict(case.parameters), "coefficients": dict(case.coefficients),
                        "truth_source": case.truth_source, "layout": case.layout, "meta": dict(case.meta)})
    manifest = {
        "schema": DATASET_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source or str(root),
        "case_set": opened.describe(),
        "field": opened.field,
        "a_ref": opened.a_ref,
        "licence": opened.licence,
        "attribution": opened.attribution,
        "n_cases": len(records),
        "n_faces": int(sum(record["n_surface"] for record in records)),
        "seconds": round(time.monotonic() - started, 3),
        "cases": records,
        "note": ("the surface is a face-centre quadrature (point, outward normal, area, cp per wetted face); the volume "
                 "is sampled separately and is not a target unless points=\"volume\" asks for it"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_dataset(directory: str | Path) -> CaseSet:
    """Read a dataset written by :func:`build_dataset` back into the records, without touching the cases again.

    Rebuilding a model from a dataset must not require the 2 TB the dataset came from, which is why everything the
    training reads -- the surface, the volume sample, the parameters, the reported coefficients -- is in the ``.npz``.
    """
    base = Path(directory)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != DATASET_SCHEMA:
        raise ValueError(f"{base}: schema {manifest.get('schema')!r} is not {DATASET_SCHEMA}")
    cases: list[CaseRecord] = []
    for record in manifest["cases"]:
        path = base / record["file"]
        digest = _sha256(path)
        if digest != record["sha256"]:
            raise ValueError(f"{path} is not the file the manifest describes ({digest[:12]} against "
                             f"{record['sha256'][:12]}): the dataset was edited under its own manifest")
        with np.load(path) as stored:
            surface = CaseSurface(stored["points"], stored["normals"], stored["areas"], stored["values"])
            volume = None
            if "volume_points" in stored:
                fields = {key[len("volume_"):]: stored[key] for key in stored.files if key.startswith("volume_")
                          and key != "volume_points"}
                volume = CaseVolume(stored["volume_points"], fields)
        cases.append(CaseRecord(name=record["name"], surface=surface, layout=record.get("layout", ""),
                                volume=volume, parameters=dict(record.get("parameters") or {}),
                                coefficients=dict(record.get("coefficients") or {}),
                                truth_source=record.get("truth_source", "integral"),
                                meta=dict(record.get("meta") or {}), file=record["file"]))
    described = manifest.get("case_set", {})
    return CaseSet(cases=cases, root=described.get("root", ""), layout=described.get("layout", "auto"),
                   dataset=described.get("dataset", ""), field=manifest.get("field", "cp"),
                   a_ref=float(manifest.get("a_ref", 1.0)), licence=manifest.get("licence", ""),
                   attribution=manifest.get("attribution", ""), notes=list(described.get("notes") or []))


def split_cases(cases: Iterable[CaseRecord], *, test_fraction: float = 0.25,
                seed: int = 0) -> tuple[list[CaseRecord], list[CaseRecord]]:
    """Split **by case**: one body is entirely on one side, so a held-out number is about a body never seen.

    Returns ``(train, test)``; at least one case is held out whenever there are two, because a benchmark with an empty
    held-out set reports nothing and looks like a passing run.
    """
    cases = list(cases)
    if len(cases) < 2:
        raise ValueError("a split needs at least two cases; one case can be fitted but not held out")
    order = np.random.default_rng(seed).permutation(len(cases))
    n_test = int(round(float(test_fraction) * len(cases)))
    n_test = min(max(n_test, 1), len(cases) - 1)
    test = [cases[i] for i in order[:n_test]]
    train = [cases[i] for i in order[n_test:]]
    return train, test


# ------------------------------------------------------------------------------------------------ the model
@dataclass
class Surrogate:
    """A fitted model plus everything a prediction needs to be reproducible: the field, the points, the integral.

    ``predict`` returns the field on the same quadrature the case was read on -- no interpolation between a model that
    answers at vertices and a force integral that wants faces.
    """

    family: str
    backend: Any
    field: str = "cp"
    points: str = "surface"
    condition_keys: list[str] = _field(default_factory=list)
    a_ref: float = 1.0
    fit_report: dict[str, Any] = _field(default_factory=dict)
    notes: list[str] = _field(default_factory=list)

    def predict_points(self, points: Any, normals: Any = None, conditions: dict[str, float] | None = None,
                       elements: dict[str, Any] | None = None) -> np.ndarray:
        return self.backend.predict_points(points, normals, conditions or {}, elements or {})

    def predict(self, case: CaseRecord) -> np.ndarray:
        """The field on this case's own points, in the field's units."""
        if self.points == "volume":
            if case.volume is None:
                raise ValueError(f"{case.name}: the model fits a volume field and this case carries no volume sample")
            return self.predict_points(case.volume.points, None, case.parameters)
        return self.predict_points(case.surface.points, case.surface.normals, case.parameters,
                                   {"area": case.surface.areas})

    def coefficients(self, case: CaseRecord) -> dict[str, float]:
        """Cd/Cl **integrated from the predicted field** on the case's own quadrature."""
        cp = self.predict(case)
        return force_coefficients(cp, case.surface.areas, case.surface.normals, a_ref=self.a_ref)

    def describe(self) -> dict[str, Any]:
        return {"family": self.family, "field": self.field, "points": self.points,
                "condition_keys": list(self.condition_keys), "a_ref": self.a_ref,
                "fit": dict(self.fit_report), "notes": list(self.notes),
                "backend": self.backend.describe()}


class _GeometryBackend:
    """Transolver (or PointNet) behind :class:`pinneapple_analysis.surrogate.geometry.GeometrySurrogate`.

    Wrapped, not reimplemented: the interface already does the feature construction, the normalisation, the batched
    subsampling and the integral-from-the-field, and a second implementation of them is a second set of bugs.
    """

    def __init__(self, model: Any, field: str):
        self.model = model
        self.field = field

    def predict_points(self, points, normals, conditions, elements) -> np.ndarray:
        prediction = self.model.predict(points, normals, conditions, elements)
        return np.asarray(prediction.fields[self.field], dtype=np.float64).reshape(len(points))

    def describe(self) -> dict[str, Any]:
        return {"interface": "pinneapple_analysis.surrogate.geometry", "family": self.model.family,
                "parameters": int(self.model.n_parameters), "history": list(self.model.history[-3:]),
                "fit": dict(getattr(self.model, "fit_report", {}) or {})}


class _DoMINOBackend:
    """PhysicsNeMo's DoMINO behind :class:`pinneapple_neural.lpm_stages.training.DoMINOMember`.

    The member speaks ``Design`` objects (a point cloud of the body and a conditioning vector); this is the translation
    and nothing else. It is the model the issue calls "a real DoMINO", as opposed to
    ``pinneapple_physics.pinn_solver.domino``'s domain-decomposition PINN, which shares the name and nothing else.

    The conditioning vector is built from ``keys`` -- the parameters every training case carried, in sorted order --
    and not from whatever keys the case being predicted happens to hold, so a parameter the model never saw cannot
    quietly shift the vector it reads.
    """

    def __init__(self, member: Any, keys: Iterable[str]):
        self.member = member
        self.keys = list(keys)

    def _design(self, points, normals, conditions, target=None):
        import torch

        from pinneapple_neural.lpm import Design

        pts = torch.as_tensor(np.asarray(points, dtype=np.float32))
        nrm = torch.as_tensor(np.asarray(normals if normals is not None else np.zeros_like(points),
                                         dtype=np.float32))
        missing = [key for key in self.keys if key not in conditions]
        if missing:
            raise ValueError(f"the model was fitted with the conditions {self.keys} and the case has no {missing}")
        params = torch.zeros(max(len(self.keys), 1), dtype=torch.float32)
        for position, key in enumerate(self.keys):
            params[position] = float(conditions[key])
        y = None if target is None else torch.as_tensor(np.asarray(target, dtype=np.float32).reshape(-1, 1))
        return Design(points=pts, normals=nrm, query=pts, params=params, target=y)

    def predict_points(self, points, normals, conditions, elements) -> np.ndarray:
        out = self.member.predict(self._design(points, normals, conditions))
        return np.asarray(out, dtype=np.float64).reshape(len(points))

    def describe(self) -> dict[str, Any]:
        return {"interface": "pinneapple_neural.lpm_stages.training.DoMINOMember", **self.member.describe()}


def train(cases: Iterable[CaseRecord], *, family: str = "transolver", field: str = "cp", points: str = "surface",
          epochs: int = 60, batch: int = 4, lr: float = 2e-3, n_points: int | None = None, hidden: int = 128,
          depth: int = 4, slices: int = 32, heads: int = 8, steps: int = 200, device: str | None = None,
          a_ref: float = 1.0, seed: int = 0) -> Surrogate:
    """Fit one model over the cases: the surface ``cp`` (default) or a volume field.

    ``family`` is ``"transolver"`` (the default: physics-attention over learned slices, Wu et al. ICML 2024),
    ``"pointnet"`` (the cheap baseline the interface also carries) or ``"domino"`` -- **NVIDIA's DoMINO**, the 3-D
    geometry-decomposing operator from PhysicsNeMo, reached through :mod:`pinneapple_neural.lpm_stages.training`. It
    is not the ``DoMINO`` of ``pinneapple_physics.pinn_solver.domino``, which is a domain-decomposition PINN and shares
    only the name (that class is ``DomainDecompositionPINN`` since #562), and it needs ``physicsnemo`` installed, so it
    takes a step budget instead of epochs. The conditions the model is given are the design parameters every case
    shares: a parameter only half the cases carry is dropped rather than filled with a zero nobody measured, and the
    drop is reported.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("train needs at least one case")
    shared = set(cases[0].parameters)
    for case in cases:
        shared &= set(case.parameters)
    keys = sorted(shared)
    dropped = sorted({k for case in cases for k in case.parameters} - shared)
    notes = []
    if dropped:
        notes.append(f"design parameters not every case carries were dropped: {dropped}")
    # the conditions are the shared parameters and nothing else: a key only half the cases carry would be a zero
    # invented for the other half, and the interface refuses a sample that is missing one
    conditions = [{key: float(case.parameters[key]) for key in keys} for case in cases]
    samples = [case.sample(a_ref=a_ref, field=field, points=points, conditions=given)
               for case, given in zip(cases, conditions, strict=True)]

    if family in ("transolver", "pointnet"):
        from pinneapple_analysis.surrogate.geometry import build_geometry_surrogate

        model = build_geometry_surrogate(family, fields=[field], hidden=hidden, depth=depth, device=device,
                                         integrate=pressure_integral(a_ref=a_ref, field=field) if points == "surface"
                                         else None, seed=seed, **({"slices": slices, "heads": heads}
                                                                  if family == "transolver" else {}))
        model.fit(samples, epochs=epochs, batch=batch, lr=lr, n_points=n_points, seed=seed)
        backend = _GeometryBackend(model, field)
        budget = {"epochs": int(epochs), "cases": len(samples), "batch": int(batch), "lr": float(lr),
                  "n_points": getattr(model, "n_points", None), "parameters": int(model.n_parameters),
                  "seconds": round(float(getattr(model, "fit_seconds", 0.0)), 2)}
    elif family == "domino":
        from pinneapple_neural.lpm_stages.training import DoMINOMember

        member = DoMINOMember(n_params=max(len(keys), 1), n_fields=1, seed=seed, device_name=device or "auto")
        backend = _DoMINOBackend(member, keys)
        designs = [backend._design(sample.points, sample.normals, given,
                                   np.asarray(sample.fields[field], dtype=np.float64).reshape(-1))
                   for sample, given in zip(samples, conditions, strict=True)]
        member.fit(designs, steps=steps)
        budget = {"steps": int(steps), "cases": len(designs), "parameters": len(keys)}
    else:
        raise ValueError(f"unknown family {family!r}: this pipeline trains 'transolver', 'pointnet' or PhysicsNeMo's "
                         "'domino' (pinneapple_physics.pinn_solver's DoMINO is a domain-decomposition PINN, not this)")

    return Surrogate(family=family, backend=backend, field=field, points=points, condition_keys=keys, a_ref=a_ref,
                     fit_report={"budget": budget, **budget}, notes=notes)


# ------------------------------------------------------------------------------------------------ the report
def evaluate(surrogate: Surrogate, cases: Iterable[CaseRecord]) -> dict[str, Any]:
    """Score the model on cases it never saw: the field error, and the coefficients integrated from its own field.

    Per case: the relative L2 of the field, the Cd and Cl the model's field integrates to, the truth the case reports
    (or the integral of the case's own field, labelled ``integral``), and the errors of both. The summary reduces over
    the cases; ``cd_absolute_error_mean`` is the number the #562 acceptance is about.
    """
    rows = []
    for case in cases:
        predicted = surrogate.predict(case)
        if surrogate.points == "volume":
            available = case.volume.fields if case.volume is not None else {}
            if surrogate.field not in available:
                raise ValueError(f"{case.name}: the model fits the volume field {surrogate.field!r} and this case "
                                 f"carries {sorted(available)}")
            truth = np.asarray(available[surrogate.field], dtype=np.float64)
            error = predicted - truth
            norm = float(np.linalg.norm(truth))
            rows.append({"case": case.name, "n_points": int(len(predicted)),
                         "relative_l2": float(np.linalg.norm(error) / norm) if norm > 0 else float("nan"),
                         "mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))})
            continue
        truth_field = np.asarray(case.surface.values, dtype=np.float64)
        norm = float(np.linalg.norm(truth_field))
        predicted_coefficients = force_coefficients(predicted, case.surface.areas, case.surface.normals,
                                                   a_ref=surrogate.a_ref)
        truth_coefficients = case.integrals(surrogate.a_ref)
        rows.append({
            "case": case.name, "n_faces": case.surface.n_faces,
            "relative_l2": float(np.linalg.norm(predicted - truth_field) / norm) if norm > 0 else float("nan"),
            "cd": predicted_coefficients["cd"], "cd_truth": truth_coefficients["cd"],
            "cd_error": predicted_coefficients["cd"] - truth_coefficients["cd"],
            "cl": predicted_coefficients["cl"], "cl_truth": truth_coefficients["cl"],
            "cl_error": predicted_coefficients["cl"] - truth_coefficients["cl"],
            "truth_source": case.truth_source,
        })
    summary: dict[str, Any] = {"cases": len(rows)}
    if rows:
        l2 = np.array([row["relative_l2"] for row in rows], dtype=float)
        summary.update({"relative_l2_mean": float(np.mean(l2)), "relative_l2_worst": float(np.max(l2))})
        if "cd_error" in rows[0]:
            cd_error = np.array([row["cd_error"] for row in rows], dtype=float)
            cd_truth = np.array([row["cd_truth"] for row in rows], dtype=float)
            cl_error = np.array([row["cl_error"] for row in rows], dtype=float)
            safe = np.where(np.abs(cd_truth) > 0, np.abs(cd_truth), np.nan)
            summary.update({
                "cd_absolute_error_mean": float(np.mean(np.abs(cd_error))),
                "cd_absolute_error_worst": float(np.max(np.abs(cd_error))),
                "cd_relative_error_mean": float(np.nanmean(np.abs(cd_error) / safe)),
                "cl_absolute_error_mean": float(np.mean(np.abs(cl_error))),
                "cd_truth_mean": float(np.mean(cd_truth)),
                "cd_predicted_mean": float(np.mean([row["cd"] for row in rows])),
                "truth_sources": sorted({row["truth_source"] for row in rows}),
            })
    return {"per_case": rows, "summary": summary}


def _declared(dataset: str | None, summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """The published numbers the report puts its own beside, quoted with their source -- or nothing to compare with.

    The ``comparison`` block joins the one published number that can be joined: the drag the dataset's own solver
    reports for its *reference* body, beside the model's mean Cd over the held-out variants. That is context and it is
    labelled as context -- the variants range around the reference body, so the two numbers answer different questions,
    and the per-case Cd error against each case's reported coefficient is the sharp one.
    """
    if not dataset:
        return {"available": False, "reason": "the cases did not come from a published dataset, so there is no "
                                              "published number to compare against"}
    from pinneapple_data.ashton.benchmark import declared

    rows = [row.to_dict() for row in declared(dataset)]
    out: dict[str, Any] = {"available": bool(rows), "dataset": dataset, "rows": rows,
                           "source": "pinneapple_data.ashton.benchmark.BASELINES (quoted from the papers, never "
                                     "computed here)"}
    summary = summary or {}
    reference = [row for row in rows if row["quantity"] == "drag_coefficient" and row["metric"] == "Cd"
                 and "experiment" not in row["model"].lower()]
    if reference and "cd_predicted_mean" in summary:
        best = min(reference, key=lambda row: row["value"])
        out["comparison"] = {
            "metric": "Cd", "predicted_mean": summary["cd_predicted_mean"], "published": best["value"],
            "model": best["model"], "source": best["source"],
            "note": "the published Cd is the reference body's; the predicted mean is over the held-out variants, which "
                    "range around it -- context, not an accuracy claim. The per-case error against each case's own "
                    "reported coefficient is the sharp comparison.",
        }
    return out


def report(*, dataset: str | None, case_set: CaseSet, surrogate: Surrogate, evaluation: dict[str, Any],
           train_names: Iterable[str], test_names: Iterable[str], split: dict[str, Any]) -> dict[str, Any]:
    """The whole run as one document: what was read, what was fitted with what budget, what was measured, what was not.

    The ``limitations`` list is not decoration. A Cd error on a subsampled surface from a model trained for a minute is
    a real number about a real pipeline and a poor number about Ahmed bodies, and a report that prints the first
    without the second is the thing that makes a benchmark useless.
    """
    faces = np.array([case.surface.n_faces for case in case_set], dtype=float)
    train_names, test_names = list(train_names), list(test_names)
    limitations = [
        f"the model was trained for {surrogate.fit_report.get('epochs', surrogate.fit_report.get('steps'))} "
        f"{'epochs' if 'epochs' in surrogate.fit_report else 'steps'} on {len(train_names)} case(s): this is a "
        "pipeline check, not a tuned surrogate",
        f"the surface is a face-centre quadrature of at most {int(faces.max())} faces per case: a subsampled surface "
        "integrates the body to O(1/sqrt(n)), so part of the Cd error is quadrature, not model",
        "points, normals and cp are used as written (SI metres), with no dimensionless scaling beyond the interface's "
        "own standardisation",
    ]
    if surrogate.points == "surface":
        limitations.append("the volume fields were read only if volume_points was given, and are not a target here")
    return {
        "schema": REPORT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": case_set.describe(),
        "split": {**split, "train": train_names, "test": test_names},
        "model": surrogate.describe(),
        "evaluation": evaluation,
        "declared": _declared(dataset, evaluation.get("summary")),
        "limitations": limitations,
        "licence": case_set.licence,
        "attribution": case_set.attribution,
    }


def markdown(document: dict[str, Any]) -> str:
    """The report as a page: the numbers first, the published ones beside them, the caveats under them."""
    data = document["dataset"]
    model = document["model"]
    summary = document["evaluation"]["summary"]
    lines = ["# A field surrogate from a folder of CFD cases", ""]
    lines.append(f"- cases: {data['n_cases']} ({data['layout']}), field `{data['field']}`, "
                 f"A_ref = {data['a_ref']:.6g} m2")
    if data.get("dataset"):
        lines.append(f"- dataset: {data['dataset']} ({data['licence']})")
    if data.get("attribution"):
        lines.append(f"- credit: {data['attribution']}")
    budget = model["fit"].get("budget", {})
    lines.append(f"- model: {model['family']} on the {model['points']}, budget "
                 f"{json.dumps({k: v for k, v in budget.items() if k != 'seconds'})}"
                 + (f", {budget['seconds']} s" if budget.get("seconds") else ""))
    lines.append(f"- split: {len(document['split']['train'])} train / {len(document['split']['test'])} held out, by "
                 "case")
    lines.append("")
    lines.append("## What the model answered on bodies it never saw")
    lines.append("")
    if summary.get("cases"):
        lines.append(f"- relative L2 of the surface field: {summary['relative_l2_mean']:.4f} (worst "
                     f"{summary['relative_l2_worst']:.4f})")
        if "cd_absolute_error_mean" in summary:
            lines.append(f"- Cd error: {summary['cd_absolute_error_mean']:.4f} absolute, "
                         f"{100 * summary['cd_relative_error_mean']:.2f} % relative, worst "
                         f"{summary['cd_absolute_error_worst']:.4f}")
            lines.append(f"- Cl error: {summary['cl_absolute_error_mean']:.4f} absolute")
            lines.append(f"- Cd: predicted mean {summary['cd_predicted_mean']:.4f}, truth mean "
                         f"{summary['cd_truth_mean']:.4f} (truth from {', '.join(summary['truth_sources'])})")
    lines.append("")
    lines.append("| case | faces | relative L2 | Cd | Cd truth | Cd error | Cl | Cl truth |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in document["evaluation"]["per_case"]:
        if "cd" not in row:
            lines.append(f"| {row['case']} | {row['n_points']} | {row['relative_l2']:.4f} | -- | -- | -- | -- | -- |")
            continue
        lines.append(f"| {row['case']} | {row['n_faces']} | {row['relative_l2']:.4f} | {row['cd']:.4f} | "
                     f"{row['cd_truth']:.4f} | {row['cd_error']:+.4f} | {row['cl']:.4f} | {row['cl_truth']:.4f} |")
    declared_rows = document["declared"]
    lines.append("")
    lines.append("## Published numbers this run can be put beside")
    lines.append("")
    if declared_rows.get("available"):
        comparison = declared_rows.get("comparison")
        if comparison:
            lines.append(f"- the reference body's Cd is {comparison['published']:.4g} ({comparison['model']}, "
                         f"{comparison['source']}); this model's mean over the held-out variants is "
                         f"{comparison['predicted_mean']:.4f}")
            lines.append(f"  ({comparison['note']})")
            lines.append("")
        lines.append("| dataset | quantity | metric | value | model | source |")
        lines.append("|---|---|---|---|---|---|")
        for row in declared_rows["rows"]:
            lines.append(f"| {row['dataset']} | {row['quantity']} | {row['metric']} | {row['value']:.4g} | "
                         f"{row['model']} | {row['source']} |")
        lines.append("")
        lines.append("Quoted from the papers, never computed here: a Cd error above is against the coefficient the case "
                     "itself reports, which for AhmedML is its own hybrid RANS-LES answer for that body.")
    else:
        lines.append(f"None: {declared_rows.get('reason', '')}.")
    lines.append("")
    lines.append("## What this run does not establish")
    lines.append("")
    lines.extend(f"- {item}" for item in document["limitations"])
    if data.get("notes"):
        lines.extend(f"- {item}" for item in data["notes"])
    lines.append("")
    return "\n".join(lines)


def run(root: str | Path, out: str | Path | None = None, *, family: str = "transolver", test_fraction: float = 0.25,
        build: bool = True, open_kwargs: dict[str, Any] | None = None, **train_kwargs: Any) -> dict[str, Any]:
    """The whole pipeline in one call: cases -> dataset -> model -> fields and Cd/Cl -> a report.

    ``out`` receives the dataset (``cases/`` + ``manifest.json``) and the report (``report.json`` + ``report.md``).
    Without ``out`` nothing is written and the report is returned, which is what a test wants; a benchmark always writes
    both, because a number nobody can re-derive is a rumour.
    """
    if out is not None and build:
        manifest = build_dataset(root, Path(out) / "dataset", open_kwargs=open_kwargs, source=str(root))
        case_set = load_dataset(Path(out) / "dataset")
    else:
        open_kwargs = dict(open_kwargs or {})
        case_set = open_cases(root, **open_kwargs)
        manifest = None
    train_cases, test_cases = split_cases(case_set, test_fraction=test_fraction,
                                          seed=int(train_kwargs.get("seed", 0)))
    surrogate = train(train_cases, family=family, a_ref=case_set.a_ref, **train_kwargs)
    evaluation = evaluate(surrogate, test_cases)
    document = report(dataset=case_set.dataset or None, case_set=case_set, surrogate=surrogate,
                      evaluation=evaluation, train_names=[c.name for c in train_cases],
                      test_names=[c.name for c in test_cases],
                      split={"test_fraction": float(test_fraction), "seed": int(train_kwargs.get("seed", 0))})
    if manifest is not None:
        document["dataset_manifest"] = {k: manifest[k] for k in ("schema", "n_cases", "n_faces", "a_ref", "licence")}
    if out is not None:
        destination = Path(out)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "report.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
        (destination / "report.md").write_text(markdown(document), encoding="utf-8")
    return document
