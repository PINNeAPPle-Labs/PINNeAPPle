"""Native CalculiX studies with explicit inputs and auditable ASCII FRD results.

This is a generic *native execution* bridge, not a PDE/model converter or a
surrogate. Native keywords are passed to ccx unchanged. It is intended for
trusted civilian engineering analysis decks; the deck is not a sandboxed format.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .runner import ccx_executable, run_ccx
from .study import Buckle, FEModel, Frequency, Heat, Material, Static, _read_dat_table, _sel

# All ordinary ASCII FRD element codes, from the existing CAE FRD reader.
_ELEMENT_NODES = {1: 8, 2: 6, 3: 4, 4: 20, 5: 15, 6: 10, 7: 3, 8: 6, 9: 4, 10: 8, 11: 2, 12: 3}
_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
_UNITS = {
    "DISP": "m",
    "STRESS": "Pa",
    "TOSTRAIN": "1",
    "FORC": "N",
    "NDTEMP": "K",
    "FLUX": "W/m^2",
    "PE": "1",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _text(data: str | bytes) -> bytes:
    if isinstance(data, str):
        data = data.encode("ascii")
    if not isinstance(data, bytes) or not data or b"\x00" in data:
        raise ValueError("deck and companion files must be nonempty ASCII text")
    data.decode("ascii")
    return data


@dataclass(frozen=True)
class NativeCase:
    """Explicit, trusted input deck and any flat companion files, in consistent units.

    ``units`` is a caller declaration; ccx has no native unit system. SI means
    metres, kg, seconds, Pa and K, not millimetres or degrees Celsius. Non-SI
    data are kept in model units; no conversion or inference is performed.
    ``required_fields`` lists exact FRD field labels that must occur, rather
    than accepting a successful solver run with absent requested output.
    """

    deck: str | bytes
    units: str
    companions: Mapping[str, str | bytes] = field(default_factory=dict)
    required_fields: tuple[str, ...] = ()
    job: str = "job"

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        units: str,
        companions: Mapping[str, str | Path] | None = None,
        required_fields: tuple[str, ...] = (),
    ) -> NativeCase:
        """Read an explicitly chosen deck and explicitly enumerated companion paths."""
        p = Path(path)
        if p.suffix.lower() != ".inp" or not p.is_file():
            raise ValueError("an existing .inp deck is required")
        return cls(
            p.read_bytes(),
            units,
            {n: Path(v).read_bytes() for n, v in (companions or {}).items()},
            required_fields,
            p.stem,
        )

    def files(self) -> dict[str, bytes]:
        if not isinstance(self.job, str) or not re.fullmatch(r"[A-Za-z0-9_]+", self.job):
            raise ValueError("job must be a simple alphanumeric filename stem")
        if not isinstance(self.units, str) or not self.units.strip():
            raise ValueError("explicit consistent model units are required")
        if isinstance(self.required_fields, str) or any(
            not isinstance(n, str) or not n or n != n.upper() for n in self.required_fields
        ):
            raise ValueError(
                "required_fields must be a sequence of exact uppercase FRD field names"
            )
        root = f"{self.job}.inp"
        files = {root: _text(self.deck)}
        for name, content in self.companions.items():
            if (
                not isinstance(name, str)
                or not _SAFE_NAME.fullmatch(name)
                or name.lower() == root.lower()
            ):
                raise ValueError(
                    "companion names must be unique flat filenames, distinct from the input deck"
                )
            # Avoid accidental overwrite of solver outputs or the run manifest.
            if name.lower().startswith(self.job.lower() + ".") or name.lower() in {
                "run.json",
                "solver.log",
            }:
                raise ValueError(f"reserved companion filename: {name}")
            if name.lower() in {x.lower() for x in files}:
                raise ValueError(f"duplicate companion filename: {name}")
            files[name] = _text(content)
        refs: dict[str, list[str]] = {name: [] for name in files}
        for name, content in files.items():
            for line in content.decode("ascii").splitlines():
                s = line.strip()
                if not s.startswith("*") or s.startswith("**"):
                    continue
                if s.upper().startswith("*RESTART") and re.search(r"\bREAD\b", s, re.I):
                    raise ValueError("restart reads require a separate validated restart workflow")
                # Some native keywords use INPUT= or FILE=; only supplied flat
                # files may be referenced. No rewriting, cwd probing or search.
                for m in re.finditer(r"(?:^|,)\s*(INPUT|FILE)\s*=\s*([^,]+)", s, re.I):
                    target = m.group(2).strip().strip("\"'")
                    if target not in files:
                        raise ValueError(f"{name}: undeclared file reference {target!r}")
                    refs[name].append(target)
                if s.upper().startswith("*INCLUDE") and not re.search(
                    r"(?:^|,)\s*INPUT\s*=", s, re.I
                ):
                    raise ValueError("*INCLUDE requires an explicit INPUT companion")

        def visit(name: str, stack: tuple[str, ...]) -> None:
            if name in stack:
                raise ValueError(f"cyclic input file reference: {name}")
            for target in refs[name]:
                visit(target, stack + (name,))

        for name in files:
            visit(name, ())
        return files


@dataclass(frozen=True)
class FrdElement:
    element_id: int
    type_code: int
    node_ids: tuple[int, ...]


@dataclass(frozen=True)
class NativeField:
    """A single native result block; rows are keyed by actual FRD node ID."""

    name: str
    components: tuple[str, ...]
    node_ids: np.ndarray
    values: np.ndarray
    abscissa: float
    dataset_id: int
    pstep: tuple[int, ...]
    header: str

    def aligned(self, ids: np.ndarray, *, require_complete: bool = True) -> np.ndarray:
        """Align by IDs, not row order. Explicitly optional missing rows are NaN."""
        ids = np.asarray(ids)
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("alignment requires unique integer node IDs")
        lookup = {int(n): i for i, n in enumerate(self.node_ids)}
        result = np.full((len(ids), len(self.components)), np.nan)
        for i, node in enumerate(ids):
            if int(node) in lookup:
                result[i] = self.values[lookup[int(node)]]
            elif require_complete:
                raise ValueError(f"field {self.name} missing node {node}")
        return result


@dataclass(frozen=True)
class NativeFrd:
    node_ids: np.ndarray
    coordinates: np.ndarray
    elements: tuple[FrdElement, ...]
    fields: tuple[NativeField, ...]

    def field(self, name: str, occurrence: int = -1) -> NativeField:
        candidates = [f for f in self.fields if f.name == name]
        if not candidates:
            raise KeyError(f"FRD did not contain {name}")
        return candidates[occurrence]


def _number(value: str) -> float:
    # CalculiX may emit an implicit exponent (e.g. 1.00000-100).
    value = value.strip().replace("D", "E").replace("d", "e")
    if re.fullmatch(r"[+-]?\d*\.\d+[+-]\d+", value):
        value = re.sub(r"([+-]\d+)$", r"E\1", value)
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("nonfinite FRD value")
    return x


def _chunks(line: str, first: int, width: int, convert) -> list:
    raw = line[first:].rstrip()
    if not raw or len(raw) % width:
        raise ValueError("malformed fixed-width FRD record")
    return [convert(raw[k : k + width]) for k in range(0, len(raw), width)]


def parse_native_frd(data: bytes) -> NativeFrd:
    """Parse complete ASCII native FRD records, retaining all result blocks.

    Dataset abscissa is the raw FRD number (time, eigenvalue/frequency or other
    step quantity depending on native analysis). No synthetic step grouping.
    ``ALL`` is a virtual component in native vector blocks and is omitted only
    when the actual row width is exactly one less than the declared width.
    Binary, malformed, unsupported or incomplete result files fail explicitly.
    """
    if b"\x00" in data:
        raise ValueError("binary FRD is not supported")
    lines = data.decode("ascii").splitlines()
    if not lines or lines[-1].strip() != "9999":
        raise ValueError("incomplete FRD: missing end marker")
    i = 0
    nodes: dict[int, list[float]] = {}
    elements: dict[int, FrdElement] = {}
    fields: list[NativeField] = []
    pstep: tuple[int, ...] = ()
    while i < len(lines):
        ln = lines[i]
        tag = ln[:7].strip()
        if tag == "2C":
            if nodes:
                raise ValueError("multiple FRD node sections are unsupported")
            expected = int(ln[7:37])
            i += 1
            while lines[i].startswith(" -1"):
                row = lines[i]
                n = int(row[3:13])
                xyz = _chunks(row, 13, 12, _number)
                if n <= 0 or n in nodes or len(xyz) != 3:
                    raise ValueError("invalid or duplicate FRD node")
                nodes[n] = xyz
                i += 1
            if lines[i].strip() != "-3" or len(nodes) != expected:
                raise ValueError("incomplete FRD node section")
        elif tag == "3C":
            if elements or not nodes:
                raise ValueError("unexpected FRD element section")
            count = int(ln[7:37])
            i += 1
            while lines[i].startswith(" -1"):
                row = lines[i]
                eid, type_code = int(row[3:13]), int(row[13:18])
                i += 1
                conn: list[int] = []
                while lines[i].startswith(" -2"):
                    conn.extend(_chunks(lines[i], 3, 10, int))
                    i += 1
                if (
                    eid in elements
                    or eid <= 0
                    or type_code not in _ELEMENT_NODES
                    or len(conn) != _ELEMENT_NODES[type_code]
                    or not set(conn) <= nodes.keys()
                ):
                    raise ValueError("invalid FRD element or unsupported element code")
                elements[eid] = FrdElement(eid, type_code, tuple(conn))
            if lines[i].strip() != "-3" or len(elements) != count:
                raise ValueError("incomplete FRD element section")
        elif ln.startswith("    1PSTEP"):
            pstep = tuple(int(x) for x in ln[10:].split())
        elif tag == "100CL":
            if not nodes:
                raise ValueError("FRD result without node section")
            dataset, abscissa, expected = int(ln[7:12]), _number(ln[12:24]), int(ln[24:36])
            i += 1
            head = lines[i]
            if not head.startswith(" -4"):
                raise ValueError("unsupported FRD result header")
            name, declared = head[5:13].strip(), int(head[13:18])
            i += 1
            components = []
            while lines[i].startswith(" -5"):
                components.append(lines[i][5:13].strip())
                i += 1
            if (
                not name
                or declared < 1
                or len(components) != declared
                or len(set(components)) != declared
            ):
                raise ValueError("malformed FRD component declarations")
            values: dict[int, list[float]] = {}
            previous: int | None = None
            while lines[i][:3] in (" -1", " -2"):
                row = lines[i]
                if row.startswith(" -1"):
                    previous = int(row[3:13])
                    if previous in values or previous not in nodes:
                        raise ValueError("duplicate or unknown result node ID")
                    values[previous] = _chunks(row, 13, 12, _number)
                elif previous is not None:
                    # Native ASCII long records continue after the blank node-ID column.
                    if row[3:13].strip():
                        raise ValueError("unsupported FRD result continuation")
                    values[previous].extend(_chunks(row, 13, 12, _number))
                else:
                    raise ValueError("FRD continuation without a node row")
                i += 1
            if lines[i].strip() != "-3" or len(values) != expected or not values:
                raise ValueError(f"incomplete result block: {name}")
            widths = {len(v) for v in values.values()}
            if widths == {declared - 1} and declared > 1 and components[-1] == "ALL":
                components.pop()
            elif widths != {declared}:
                raise ValueError(f"incomplete or inconsistent result components: {name}")
            fields.append(
                NativeField(
                    name,
                    tuple(components),
                    np.array(list(values), np.int64),
                    np.array(list(values.values()), float),
                    abscissa,
                    dataset,
                    pstep,
                    ln,
                )
            )
        elif tag.startswith("100C") or ln.startswith(" -4"):
            raise ValueError("unsupported FRD result-block encoding")
        i += 1
    if not nodes or not fields:
        raise ValueError("FRD must contain nodes and at least one nodal result block")
    return NativeFrd(
        np.array(list(nodes), np.int64),
        np.array(list(nodes.values()), float),
        tuple(elements.values()),
        tuple(fields),
    )


@dataclass(frozen=True)
class NativeResult:
    workdir: Path
    frd: NativeFrd
    manifest: dict

    def field(self, name: str, occurrence: int = -1) -> NativeField:
        return self.frd.field(name, occurrence)

    def array(
        self, name: str, occurrence: int = -1, *, require_complete: bool = True
    ) -> np.ndarray:
        return self.field(name, occurrence).aligned(
            self.frd.node_ids, require_complete=require_complete
        )

    def to_mesh_dataset(
        self,
        fields: Mapping[str, int],
        *,
        coordinate_scale_to_m: float | None = None,
        field_units: Mapping[str, str] | None = None,
    ):
        """Use the common MeshDataset/export_mesh workflow for exact linear-element topology.

        Each selection maps a field name to its explicit occurrence index; no
        implicit time synchronization or cell-to-node interpolation. The raw
        FRD retains high-order elements, but the common exporter does not yet
        support them and this method refuses their conversion. Non-SI inputs
        require an explicit coordinate scale and units for each selected field.
        """
        from ..mesh_export import MeshDataset, MeshField

        si = self.manifest["units"] == "SI"
        scale = 1.0 if si and coordinate_scale_to_m is None else coordinate_scale_to_m
        if scale is None or not math.isfinite(scale) or scale <= 0 or (si and scale != 1.0):
            raise ValueError(
                "explicit positive coordinate scale consistent with deck units is required"
            )
        if not fields:
            raise ValueError("select at least one result field occurrence")
        vtk = {1: "hexahedron", 2: "wedge", 3: "tetra", 7: "triangle", 9: "quad", 11: "line"}
        lookup = {int(node): i for i, node in enumerate(self.frd.node_ids)}
        cells = []
        for element in self.frd.elements:
            if element.type_code not in vtk:
                raise NotImplementedError("common mesh exporter supports linear elements only")
            cells.append((vtk[element.type_code], tuple(lookup[n] for n in element.node_ids)))
        if not cells:
            raise ValueError("no native connectivity to export")
        exports = {}
        occurrences = {}
        for name, idx in fields.items():
            f = self.field(name, idx)
            declared = (field_units or {}).get(name, _UNITS.get(name) if si else None)
            if not declared or (si and name in _UNITS and declared != _UNITS[name]):
                raise ValueError(f"explicit consistent units needed for {name}")
            exports[name] = MeshField(
                tuple(map(tuple, f.aligned(self.frd.node_ids))), declared, "point", f.components
            )
            occurrences[name] = {
                "occurrence": idx,
                "dataset_id": f.dataset_id,
                "raw_abscissa": f.abscissa,
                "pstep": f.pstep,
            }
        return MeshDataset(
            tuple(map(tuple, self.frd.coordinates * scale)),
            tuple(cells),
            exports,
            {
                "backend": "calculix",
                "solver_version": str(self.manifest["solver_version"]),
                "frd_sha256": self.manifest["artifact_sha256"][self.manifest["job"] + ".frd"],
                "selected_result_blocks": json.dumps(occurrences, sort_keys=True),
                "input_sha256": json.dumps(self.manifest["input_sha256"], sort_keys=True),
            },
        )

    def modal_frequencies(self) -> np.ndarray:
        """Native final frequency table, cycles per model time unit (Hz in SI)."""
        tab = _read_dat_table(
            str(self.workdir / (self.manifest["job"] + ".dat")), "E I G E N V A L U E   O U T P U T"
        )
        if tab.ndim != 2 or tab.shape[1] != 5 or not len(tab) or not np.isfinite(tab).all():
            raise ValueError("no complete native frequency table")
        if np.any(tab[:, 4] != 0):
            raise ValueError("complex frequencies require separate real/imaginary interpretation")
        return tab[:, 3]

    def buckling_factors(self) -> np.ndarray:
        """Native final real buckling load factors (dimensionless)."""
        tab = _read_dat_table(
            str(self.workdir / (self.manifest["job"] + ".dat")),
            "B U C K L I N G   F A C T O R   O U T P U T",
        )
        if tab.ndim != 2 or tab.shape[1] != 2 or not len(tab) or not np.isfinite(tab).all():
            raise ValueError("no complete native buckling table")
        return tab[:, 1]


def run_native_case(
    case: NativeCase,
    workdir: str | Path,
    *,
    threads: int = 1,
    timeout: float = 3600.0,
    backend: str = "native",
    image: str | None = None,
) -> NativeResult:
    """Run a trusted case in a NEW work directory; never reuse stale output.

    Explicit native backend by default; explicit Docker image is allowed but
    never substituted automatically. Input hashes and surviving artifacts are
    retained even on failed solver or strict parser verification.
    """
    files = case.files()
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if backend not in {"native", "docker"} or (backend == "docker" and not image):
        raise ValueError("choose native or an explicit docker image")
    exe = ccx_executable() if backend == "native" else None
    if backend == "native" and not exe:
        raise RuntimeError("native CalculiX unavailable; install ccx or set PINNEAPPLE_CCX")
    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (work / name).write_bytes(content)
    manifest = {
        "schema": 1,
        "job": case.job,
        "solver": "CalculiX",
        "backend": backend,
        "executable": exe,
        "image": image,
        "units": case.units,
        "threads": threads,
        "timeout_s": timeout,
        "input_sha256": {n: _sha(b) for n, b in files.items()},
        "required_fields": list(case.required_fields),
        "status": "running",
    }

    def save_manifest() -> None:
        manifest["artifact_sha256"] = {
            p.name: _file_sha(p)
            for p in work.iterdir()
            if p.is_file() and p.name not in {*files, "run.json"}
        }
        (work / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    save_manifest()
    try:
        start = time.monotonic()
        run = run_ccx(
            str(work), case.job, threads=threads, timeout=timeout, backend=backend, image=image
        )
        (work / "solver.log").write_text(run.stdout)
        manifest["returncode"] = run.returncode
        manifest["elapsed_s"] = time.monotonic() - start
        version = re.search(r"Version\s+([\d.]+)", run.stdout)
        manifest["solver_version"] = version.group(1) if version else None
        from pinneapple_data.cae.ccx import read_log, read_status

        sta = work / (case.job + ".sta")
        status = read_status(sta.read_bytes()) if sta.is_file() else None
        # Modal/buckling procedures may have no convergent *STATIC increment
        # in .sta, so the native log and verified FRD remain the completion gate.
        verdict = read_log(run.stdout, produced=Path(run.frd).is_file())
        manifest["native_health"] = {
            "status": verdict.status,
            "detail": verdict.detail,
            "completed_increments": status.increments if status else None,
            "last_reported_time": status.last_time if status else None,
        }
        if run.returncode or not verdict.ok or re.search(r"^\s*\*error", run.stdout.lower(), re.M):
            raise RuntimeError(
                f"CalculiX did not finish successfully (exit {run.returncode}); see solver.log"
            )
        if any(
            not (work / n).is_file() or _file_sha(work / n) != _sha(b) for n, b in files.items()
        ):
            raise ValueError("CalculiX modified a declared input file")
        frd = parse_native_frd(Path(run.frd).read_bytes())
        available = {f.name for f in frd.fields}
        missing = set(case.required_fields) - available
        if missing:
            raise ValueError(f"required result fields absent: {sorted(missing)}")
        manifest.update(
            status="completed",
            nodes=len(frd.node_ids),
            elements=len(frd.elements),
            result_blocks=[
                {
                    "name": f.name,
                    "components": list(f.components),
                    "rows": len(f.node_ids),
                    "abscissa": f.abscissa,
                    "dataset_id": f.dataset_id,
                    "pstep": list(f.pstep),
                    "units": _UNITS.get(f.name, "as declared in deck")
                    if case.units == "SI"
                    else "model units",
                }
                for f in frd.fields
            ],
        )
        save_manifest()
        return NativeResult(work, frd, manifest)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save_manifest()
        raise


@dataclass
class ThermalMaterial(Material):
    """Existing Material plus optional specific heat, needed for transient heat."""

    specific_heat: float | None = None

    def deck(self) -> list[str]:
        lines = super().deck()
        if self.specific_heat is not None:
            lines.extend(["*SPECIFIC HEAT", f"{self.specific_heat:.10g}"])
        return lines


@dataclass
class TransientHeat(Heat):
    """Transient conduction using the existing Heat selectors and loads."""

    initial_increment: float = 0.1
    period: float = 1.0
    min_increment: float = 1e-5
    max_increment: float = 0.1
    max_increments: int = 1000

    def deck(self, model: FEModel) -> list[str]:
        lines = super().deck(model)
        idx = lines.index("*HEAT TRANSFER, STEADY STATE")
        lines[idx - 1] = f"*STEP, INC={self.max_increments}"
        lines[idx] = "*HEAT TRANSFER"
        lines[idx + 1] = (
            f"{self.initial_increment:.10g}, {self.period:.10g}, {self.min_increment:.10g}, {self.max_increment:.10g}"
        )
        return lines


def _positive(x) -> bool:
    return x is not None and math.isfinite(x) and x > 0


def _indices(values, limit: int) -> np.ndarray:
    ids = np.atleast_1d(values)
    if (
        ids.ndim != 1
        or len(ids) == 0
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any(ids < 0)
        or np.any(ids >= limit)
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("selection must contain distinct valid zero-based indices")
    return ids


def _validate_study(model: FEModel, step: Static | Frequency | Buckle | Heat) -> None:
    X, conn = np.asarray(model.nodes), np.asarray(model.elements)
    element = model.element.upper()
    widths = {
        "C3D8": 8,
        "C3D8I": 8,
        "C3D8R": 8,
        "C3D20": 20,
        "C3D20R": 20,
        "C3D4": 4,
        "C3D10": 10,
        "DC3D8": 8,
        "DC3D20": 20,
        "DC3D4": 4,
        "DC3D10": 10,
    }
    if X.ndim != 2 or X.shape[1] != 3 or not len(X) or not np.isfinite(X).all():
        raise ValueError("finite three-dimensional mesh coordinates required")
    if (
        element not in widths
        or conn.ndim != 2
        or not len(conn)
        or conn.shape[1] != widths[element]
        or not np.issubdtype(conn.dtype, np.integer)
        or np.any(conn < 0)
        or np.any(conn >= len(X))
        or any(len(set(row)) != len(row) for row in conn)
    ):
        raise ValueError("invalid element connectivity/type")
    if not isinstance(step, (Static, Frequency, Buckle, Heat)):
        raise TypeError(
            "use Static, Frequency, Buckle, Heat, TransientHeat or a NativeCase for other steps"
        )
    mat = model.material
    if not re.fullmatch(r"[A-Za-z0-9_]+", mat.name) or "\n" in model.title or "\r" in model.title:
        raise ValueError("invalid material name or title")
    if not _positive(mat.E) or not -1 < mat.nu < 0.5:
        raise ValueError("invalid elastic constants")
    if mat.density is not None and not _positive(mat.density):
        raise ValueError("density must be positive")
    if mat.conductivity is not None and not _positive(mat.conductivity):
        raise ValueError("conductivity must be positive")
    if mat.expansion is not None and not math.isfinite(mat.expansion):
        raise ValueError("invalid thermal expansion")
    if mat.plastic:
        a = np.asarray(mat.plastic, float)
        if (
            a.ndim != 2
            or a.shape[1] != 2
            or not np.isfinite(a).all()
            or np.any(a[:, 0] <= 0)
            or a[0, 1] != 0
            or np.any(np.diff(a[:, 1]) <= 0)
        ):
            raise ValueError("invalid plastic stress/strain table")
    if not isinstance(step, Heat) and element.startswith("DC"):
        raise ValueError("heat-only elements are not structural elements")
    boundary = set()

    def faces(ef):
        nonlocal boundary
        if not boundary:
            e, f, _ = model.boundary_faces()
            boundary = set(zip(e, f, strict=True))
        els, fcs = map(np.atleast_1d, ef)
        if (
            len(els) != len(fcs)
            or not len(els)
            or not np.issubdtype(els.dtype, np.integer)
            or not np.issubdtype(fcs.dtype, np.integer)
        ):
            raise ValueError(
                "face selection must be paired integer element indices and face numbers"
            )
        pairs = list(zip(els, fcs, strict=True))
        if not set(pairs) <= boundary or len(set(pairs)) != len(pairs):
            raise ValueError("face selection must uniquely identify exterior mesh faces")

    if isinstance(step, Heat):
        if not _positive(mat.conductivity) or not math.isfinite(step.initial):
            raise ValueError("heat requires positive conductivity and finite initial temperature")
        prescribed = {}
        for ids, temp in _sel(step.temperature):
            for n in _indices(ids, len(X)):
                if not math.isfinite(temp) or (n in prescribed and prescribed[n] != temp):
                    raise ValueError("invalid or conflicting fixed temperature")
                prescribed[n] = temp
        for ef, (sink, h) in _sel(step.film):
            faces(ef)
            if not math.isfinite(sink) or not _positive(h):
                raise ValueError("film requires finite sink temperature and positive coefficient")
        for ef, q in _sel(step.flux):
            faces(ef)
            if not math.isfinite(q):
                raise ValueError("nonfinite heat flux")
        if step.body is not None and not math.isfinite(step.body):
            raise ValueError("nonfinite volumetric source")
        if isinstance(step, TransientHeat):
            if not _positive(mat.density) or not _positive(getattr(mat, "specific_heat", None)):
                raise ValueError("transient heat requires positive density and specific heat")
            if (
                not all(
                    _positive(x)
                    for x in (
                        step.initial_increment,
                        step.period,
                        step.min_increment,
                        step.max_increment,
                    )
                )
                or not step.min_increment
                <= step.initial_increment
                <= step.max_increment
                <= step.period
            ):
                raise ValueError("invalid transient time increments")
            if (
                not isinstance(step.max_increments, int)
                or isinstance(step.max_increments, bool)
                or step.max_increments < 1
            ):
                raise ValueError("max_increments must be positive integral")
        elif not prescribed and not step.film:
            raise ValueError("steady conduction requires a temperature or film anchor")
        return
    fixed = {}
    for ids, dofs in _sel(step.fix):
        for d in np.atleast_1d(dofs):
            if d not in (1, 2, 3) or not isinstance(d, (int, np.integer)):
                raise ValueError("invalid translational DOF")
            for n in _indices(ids, len(X)):
                fixed[n, d] = 0.0
    if isinstance(step, Static):
        for ids, dof, v in _sel(step.prescribed):
            if (
                dof not in (1, 2, 3)
                or not isinstance(dof, (int, np.integer))
                or not math.isfinite(v)
            ):
                raise ValueError("invalid prescribed displacement")
            for n in _indices(ids, len(X)):
                if (n, dof) in fixed and fixed[n, dof] != v:
                    raise ValueError("conflicting prescribed displacement")
                fixed[n, dof] = v
        if step.increments is not None and (
            len(step.increments) != 2
            or not all(_positive(x) for x in step.increments)
            or step.increments[0] > step.increments[1]
        ):
            raise ValueError("invalid static increments")
        if step.gravity is not None:
            g = np.asarray(step.gravity, float)
            if (
                g.shape != (3,)
                or not np.isfinite(g).all()
                or np.linalg.norm(g) <= 0
                or not _positive(mat.density)
            ):
                raise ValueError("gravity requires a finite nonzero vector and positive density")
    if isinstance(step, (Static, Buckle)):
        for ids, force in _sel(step.loads):
            _indices(ids, len(X))
            f = np.asarray(force, float)
            if f.shape != (3,) or not np.isfinite(f).all():
                raise ValueError("load requires a finite force vector")
        for ef, pressure in _sel(step.pressure):
            faces(ef)
            if not math.isfinite(pressure):
                raise ValueError("nonfinite pressure")
    if isinstance(step, (Frequency, Buckle)) and (
        not isinstance(step.n_modes, int) or isinstance(step.n_modes, bool) or step.n_modes < 1
    ):
        raise ValueError("positive integral mode count required")
    if isinstance(step, Frequency) and not _positive(mat.density):
        raise ValueError("frequency analysis requires positive density")


def run_study(
    model: FEModel,
    step: Static | Frequency | Buckle | Heat,
    workdir: str | Path,
    *,
    units: str,
    threads: int = 1,
    timeout: float = 3600.0,
    backend: str = "native",
    image: str | None = None,
) -> NativeResult:
    """Checked entry point for the existing typed FEModel study capabilities.

    Supports arbitrary supplied single-element-family meshes and the existing
    Static, Frequency, Buckle and Heat parameters; transient heat adds specific
    heat and time increments. Mixed-material, multi-step and additional native
    procedures should use a NativeCase instead of silently approximating them.
    """
    _validate_study(model, step)
    required = (
        ("NDTEMP",)
        if isinstance(step, Heat)
        else ("DISP", "STRESS")
        if isinstance(step, Static)
        else ("DISP",)
    )
    return run_native_case(
        NativeCase(model.deck(step), units, required_fields=required),
        workdir,
        threads=threads,
        timeout=timeout,
        backend=backend,
        image=image,
    )
