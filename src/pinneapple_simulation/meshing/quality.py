"""Mesh quality gate: every measured metric against a documented limit, one verdict, and a refusal to call a bad mesh
fine.

The mesher already knows how to make a mesh (``pinneapple_design.geometry.mesh.generate.generate_mesh`` on the gmsh
route, :class:`~pinneapple_simulation.meshing.snappy.SnappyConfig` on the snappyHexMesh one). What was missing is the
step after it: a mesh is good enough for the purpose it was made for, or it is not — and "the solver converged" is not
the answer, because a mesh with one inverted cell, or with the inlet patch missing, converges to a wrong number
anyway.

Three pieces, each testable on its own:

1. **the report** — what the mesher measured, in one shape (:func:`report_from_gmsh`, :func:`report_from_checkmesh`,
   :func:`report_from_mesh`). A metric that was not measured is *absent*, never zero;
2. **the gate** — :class:`MeshQualityGate` compares each metric with a :class:`Limit` (warn, fail, which way is
   better) and returns one :class:`Decision`: ``pass``, ``review`` or ``fail``, with a :class:`Finding` per metric, so
   the reader knows which one and by how much;
3. **the refusal** — ``gate.require(report)`` raises :class:`MeshQualityError` on a ``fail``: a mesh that fails the
   gate does not reach the solver.

    from pinneapple_design.geometry.mesh.generate import generate_mesh
    from pinneapple_simulation.meshing import MeshQualityGate, report_from_gmsh

    out = generate_mesh("cylinder", [0.5, 2.0], h=0.1)
    decision = MeshQualityGate().check(report_from_gmsh(out))
    decision.verdict                    # "pass" on a healthy mesh
    print(decision.explain())

    # the snappyHexMesh route: the gate agrees with the dictionary the mesh will be built with
    cfg = SnappyConfig(geometrias=[Geometria("canal", "canal.stl")])
    gate = MeshQualityGate.from_snappy(cfg)
    gate.require(report_from_checkmesh(case / "log.checkMesh"))     # raises on what snappy would not accept

The limits are not invented here: they come from ``pinneapple_data.cae.quality.METRICS``, which states each threshold,
why it is that number and where it comes from (OpenFOAM ``checkMesh``, a commercial CAE platform, the Verdict library). The one metric that
table does not carry is gmsh's ``minSICN``, and its limit is the same number ``generate_mesh`` already uses
(``generate.SICN_WARN``); ``tests/test_mesh_quality_gate.py`` keeps the two in step. A gate whose limits disagree with
the rest of the library would be worse than none.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_data.cae.quality import METRICS

__all__ = ["DEFAULT_LIMITS", "Decision", "Finding", "Limit", "MeshQualityError", "MeshQualityGate",
           "report_from_checkmesh", "report_from_gmsh", "report_from_mesh"]

#: ``generate_mesh``'s own threshold for gmsh's ``minSICN`` (``pinneapple_design.geometry.mesh.generate.SICN_WARN``).
#: Restated instead of imported because importing that package pulls the whole 3-D mesher; the test that builds a
#: report from a real ``generate_mesh`` output asserts the two numbers are equal.
_SICN_WARN = 0.1

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass(frozen=True)
class Limit:
    """One metric's two thresholds and which direction is better.

    ``better="low"``: the metric is a defect and *larger is worse* (skewness, non-orthogonality); ``better="high"``:
    the metric is a quality and *smaller is worse* (element quality, scaled Jacobian). The comparison is strict, so a
    value exactly at ``fail`` passes only when ``fail`` is a floor (``0`` for an inverted element) — that is the
    convention of the metric table this comes from.
    """

    warn: float | None = None
    fail: float | None = None
    better: str = "low"
    label: str = ""
    unit: str = ""
    what: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if self.better not in ("low", "high"):
            raise ValueError(f"better must be 'low' or 'high', got {self.better!r}")

    @classmethod
    def from_metric(cls, key: str) -> Limit:
        """The limit that ``pinneapple_data.cae.quality.METRICS`` states for ``key``, with its justification."""
        m = METRICS[key]
        return cls(warn=m["warn"], fail=m["fail"], better=m["better"], label=m["label"], unit=m["unit"],
                   what=m["what"], source=m["source"])

    def verdict(self, value: float) -> str:
        """``"fail"``, ``"review"`` or ``"pass"`` for a measured ``value``."""
        if self.fail is not None and (value < self.fail if self.better == "high" else value > self.fail):
            return "fail"
        if self.warn is not None and (value < self.warn if self.better == "high" else value > self.warn):
            return "review"
        return "pass"

    def describe(self) -> str:
        """``"fail > 20, review > 4"`` — the thresholds in the direction that applies, for the human reading it."""
        parts = []
        for name, t in (("review", self.warn), ("fail", self.fail)):
            if t is not None:
                parts.append(f"{name} {'<' if self.better == 'high' else '>'} {t:g}")
        return ", ".join(parts) or "no threshold"


def _default_limits() -> dict[str, Limit]:
    # the keys are exactly the metrics the three report builders can produce
    out = {k: Limit.from_metric(k) for k in ("non_orthogonality", "skewness", "aspect_ratio", "scaled_jacobian",
                                             "element_skewness", "edge_ratio")}
    out["element_quality"] = Limit(
        warn=_SICN_WARN, fail=0.0, better="high", label="Element quality (minSICN)", unit="-",
        what="Signed inverse condition number of the worst element: 1 for the ideal element, 0 for a flat one, "
             "negative for an inverted one.",
        source="gmsh minSICN; the same threshold generate_mesh uses (generate.SICN_WARN)")
    out["failed_checks"] = Limit(
        warn=None, fail=0.0, better="low", label="checkMesh failures", unit="-",
        what="Mesh checks checkMesh reported as failed, whatever they were.",
        source="OpenFOAM checkMesh: 'Failed N mesh checks.'")
    return out


#: The gate a mesh gets when nobody says otherwise: every metric the reports can carry, against the library's table.
DEFAULT_LIMITS: dict[str, Limit] = _default_limits()


@dataclass(frozen=True)
class Finding:
    """What the gate found for one metric: the value, the thresholds it was compared with, and the verdict."""

    metric: str
    value: Any = None
    verdict: str = "not measured"
    limit: Limit = field(default_factory=Limit)
    note: str = ""

    @property
    def label(self) -> str:
        return self.limit.label or self.metric

    def to_dict(self) -> dict[str, Any]:
        return {"metric": self.metric, "label": self.label, "value": _plain(self.value), "unit": self.limit.unit,
                "warn": self.limit.warn, "fail": self.limit.fail, "better": self.limit.better,
                "verdict": self.verdict, "note": self.note}


@dataclass(frozen=True)
class Decision:
    """The gate's answer for one mesh: a verdict, the finding behind every metric, and why it is a ``review``."""

    verdict: str
    findings: tuple[Finding, ...] = ()
    mesher: str = ""
    n_cells: int | None = None
    name: str = ""
    note: str = ""

    @property
    def ok(self) -> bool:
        """``True`` only for a ``pass``: a ``review`` is not a pass, it is a question nobody has answered yet."""
        return self.verdict == "pass"

    @property
    def failed(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.verdict == "fail")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "mesher": self.mesher, "n_cells": self.n_cells, "verdict": self.verdict,
                "note": self.note, "findings": [f.to_dict() for f in self.findings]}

    def explain(self) -> str:
        """One line per metric, the failures first, so the message a pipeline prints is the message a person reads."""
        order = {"fail": 0, "review": 1, "not measured": 2, "pass": 3}
        n_measured = sum(1 for f in self.findings if f.verdict != "not measured")
        n_bad = len(self.failed)
        head = {"pass": f"pass: {n_measured} metric(s) inside the limits",
                "review": f"review: {n_measured} metric(s) measured, nothing failed but not everything is proven",
                "fail": f"fail: {n_bad} of {n_measured} metric(s) outside the limit"}[self.verdict]
        lines = [head + (f" ({self.note})" if self.note else "")]
        for f in sorted(self.findings, key=lambda f: (order[f.verdict], f.metric)):
            value = _plain(f.value)
            shown = f"{value:g}" if isinstance(value, float) else str(value)
            lines.append(f"  [{f.verdict}] {f.label} [{f.metric}] = {shown}"
                         + (f" {f.limit.unit}" if f.limit.unit not in ("", "-") else "")
                         + f"  ({f.limit.describe()})" + (f" -- {f.note}" if f.note else ""))
        return "\n".join(lines)


class MeshQualityError(ValueError):
    """A mesh failed the gate. Carries the :class:`Decision` so the caller can report every metric, not only the first."""

    def __init__(self, decision: Decision) -> None:
        self.decision = decision
        super().__init__(decision.explain())


def _plain(value: Any) -> Any:
    """JSON-friendly form of a finding's value (numpy scalars, tuples of tags, ...)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class MeshQualityGate:
    """Compares a mesh report with limits and decides ``pass`` / ``review`` / ``fail``.

    ``limits`` overrides entries of :data:`DEFAULT_LIMITS` one key at a time — a gate that wants a stricter skewness
    says so and keeps every other threshold from the library. ``require`` names metrics that must be *measured* for a
    ``pass``: a metric nobody measured is a question, and a question is a ``review``, not a ``pass`` (the same rule
    ``pinneapple_analysis.validation.mesh_adequacy.verificar`` applies with ``ok = None``). ``require_tags`` names
    boundary tags (OpenFOAM patches, gmsh physical groups) the mesh must carry.
    """

    def __init__(self, limits: Mapping[str, Limit] | None = None, *, require: Iterable[str] = (),
                 require_tags: Iterable[str] = ()) -> None:
        merged = dict(DEFAULT_LIMITS)
        for key, limit in (limits or {}).items():
            if not isinstance(limit, Limit):
                raise TypeError(f"{key}: a limit must be a Limit, got {type(limit).__name__}")
            merged[str(key)] = limit
        self.limits: dict[str, Limit] = merged
        self.required: tuple[str, ...] = tuple(require)
        self.require_tags: tuple[str, ...] = tuple(require_tags)

    def __repr__(self) -> str:
        return (f"MeshQualityGate({len(self.limits)} metrics, required={self.required}, tags={self.require_tags})")

    @classmethod
    def from_snappy(cls, config, **kwargs: Any) -> MeshQualityGate:
        """The gate that agrees with a ``snappyHexMeshDict``: what snappy would refuse to write is a ``fail`` here.

        snappyHexMesh stops at ``maxNonOrtho`` and reports boundary faces above ``maxBoundarySkewness`` (internal
        faces above ``maxInternalSkewness``); the gate warns at 90 % of the non-orthogonality limit, because a mesh
        that reached it only did so after snappy's relaxation gave up on the worst faces.
        """
        q = dict(getattr(config, "qualidade", {}) or {})
        if "maxNonOrtho" not in q:
            raise ValueError("the snappyHexMeshDict has no meshQualityControls.maxNonOrtho to agree with")
        nonortho = float(q["maxNonOrtho"])
        skew_in = float(q.get("maxInternalSkewness", 4.0))
        skew_out = float(q.get("maxBoundarySkewness", 20.0))
        overrides = {
            "non_orthogonality": Limit(warn=0.9 * nonortho, fail=nonortho, better="low",
                                       label="Max non-orthogonality", unit="deg",
                                       what="Angle between the face normal and the line joining the cell centres.",
                                       source=f"snappyHexMeshDict meshQualityControls.maxNonOrtho = {nonortho:g}"),
            "skewness": Limit(warn=0.9 * skew_in, fail=skew_out, better="low", label="Max skewness", unit="-",
                              what="Face skewness; checkMesh reports one maximum over internal and boundary faces, "
                                   "so a value between the internal and the boundary limit is a review, not a fail.",
                              source=f"snappyHexMeshDict maxInternalSkewness = {skew_in:g}, "
                                     f"maxBoundarySkewness = {skew_out:g}"),
        }
        return cls(overrides, **kwargs)

    def check(self, report: Mapping[str, Any]) -> Decision:
        """The decision for one report (the shape the ``report_from_*`` builders return)."""
        metrics = dict(report.get("metrics") or {})
        tags = list(report.get("boundary_tags") or [])
        findings: list[Finding] = []
        for key in sorted(metrics):
            findings.append(self._finding(key, metrics[key]))
        for key in self.required:
            if key not in {f.metric for f in findings if f.verdict != "not measured"}:
                findings.append(Finding(key, None, "not measured", self.limits.get(key, Limit()),
                                        "required for a pass and nobody measured it"))
        if self.require_tags:
            present = set(tags)
            missing = [t for t in self.require_tags if t not in present]
            findings.append(Finding(
                "boundary_tags", tags, "fail" if missing else "pass",
                Limit(label="Boundary tags", what="Patch names (OpenFOAM) or physical groups (gmsh) the case refers "
                                                  "to; a case that names one the mesh does not have does not start."),
                f"missing {missing}" if missing
                else f"every required tag is in the mesh ({len(present)} in total)"))
        verdict, note = self._decide(findings)
        return Decision(verdict, tuple(findings), mesher=str(report.get("mesher", "")),
                        n_cells=report.get("n_cells"), name=str(report.get("name", "")), note=note)

    def require_pass(self, report: Mapping[str, Any]) -> Decision:
        """``check`` and raise :class:`MeshQualityError` on a ``fail`` — the call a pipeline makes before a solver."""
        decision = self.check(report)
        if decision.verdict == "fail":
            raise MeshQualityError(decision)
        return decision

    # kept as the short name too: ``gate.require(report)`` reads as the sentence it is
    require = require_pass

    # ------------------------------------------------------------------------------------------- internals
    def _finding(self, key: str, value: Any) -> Finding:
        if key == "watertight":
            ok = value is True
            return Finding(key, value, "pass" if ok else "fail",
                           Limit(label="Watertight surface", what="Every edge shared by exactly two faces."),
                           "closed and manifold" if ok else "open or non-manifold edges: a volume mesh from it "
                                                            "would leak")
        limit = self.limits.get(key)
        if limit is None:
            return Finding(key, value, "not measured", Limit(), "no limit is defined for this metric")
        try:
            number = float(value)
        except (TypeError, ValueError):
            return Finding(key, value, "not measured", limit, "the value is not a number")
        if not math.isfinite(number):
            return Finding(key, value, "not measured", limit, "the mesher reported a value that is not finite")
        return Finding(key, number, limit.verdict(number), limit)

    def _decide(self, findings: list[Finding]) -> tuple[str, str]:
        measured = [f for f in findings if f.verdict != "not measured"]
        if any(f.verdict == "fail" for f in findings):
            return "fail", ""
        if not measured:
            return "review", "no metric was measured: an empty report is not a healthy mesh"
        missing = [f.metric for f in findings if f.verdict == "not measured"]
        if missing:
            return "review", "not measured: " + ", ".join(sorted(missing))
        if any(f.verdict == "review" for f in findings):
            return "review", ""
        return "pass", ""


# ------------------------------------------------------------------------------------------- the reports
def report_from_gmsh(out: Mapping[str, Any], *, name: str = "", msh: str | Path | None = None) -> dict[str, Any]:
    """A report from what ``generate_mesh`` returns (gmsh's ``minSICN`` and the element edge ratio).

    ``out`` is the dict ``pinneapple_design.geometry.mesh.generate.generate_mesh`` returns. ``msh`` (or the ``.msh``
    that ``out["files"]`` points to, when the mesher wrote one) is read for its physical groups, which become the
    report's boundary tags — a mesh whose groups are not named cannot be given boundary conditions.
    """
    if "n_elements" not in out or "sicn_min" not in out:
        raise ValueError("not a generate_mesh() output: it has no n_elements/sicn_min to rate")
    metrics: dict[str, Any] = {"element_quality": out.get("sicn_min")}
    if out.get("aspect_ratio_max") is not None:
        metrics["edge_ratio"] = out["aspect_ratio_max"]
    files = out.get("files") or {}
    path = msh or files.get("msh")
    tags = physical_groups(path) if path else []
    return {"name": name or str(out.get("backend", "")), "mesher": "gmsh", "dim": out.get("dim"),
            "n_cells": out.get("n_elements"), "n_nodes": out.get("n_nodes"), "metrics": metrics,
            "boundary_tags": [g["name"] for g in tags], "physical_groups": tags,
            "checks": {"backend": out.get("backend"), "element_counts": out.get("element_counts"),
                       "aspect_ratio": "edge ratio (longest / shortest edge of an element), not checkMesh's"},
            "source": {"adapter": "generate_mesh", "files": dict(files)}}


def report_from_checkmesh(log: str | Path, *, name: str = "", dim: int = 3) -> dict[str, Any]:
    """A report from a ``checkMesh`` run: the log a failed mesh leaves behind, or the one written next to the case.

    ``log`` is the text of the run (or the path of ``log.checkMesh``). The metrics are the maxima checkMesh prints —
    non-orthogonality, skewness, aspect ratio — plus the number of mesh checks it reported as failed, so a mesh
    OpenFOAM rejected fails the gate even when the three maxima are inside the gate's own limits: checkMesh knows
    checks this gate does not model, and its verdict is not the gate's to overrule.
    """
    text = str(log)
    if isinstance(log, Path):
        text = log.read_text(errors="replace")
    elif "\n" not in text and len(text) < 4096:                 # a path, not a log pasted in
        try:
            if Path(text).is_file():
                text = Path(text).read_text(errors="replace")
        except OSError:                                         # a name the filesystem refuses is not a path
            pass

    def num(pattern: str) -> float | None:
        m = re.search(pattern, text, re.MULTILINE)
        return float(m.group(1)) if m else None

    metrics: dict[str, Any] = {}
    for key, pattern in (("non_orthogonality", rf"non-orthogonality Max:\s*({_NUM})"),
                         ("skewness", rf"Max skewness\s*=\s*({_NUM})"),
                         ("aspect_ratio", rf"Max aspect ratio\s*[:=]\s*({_NUM})")):
        value = num(pattern)
        if value is not None:
            metrics[key] = value
    failed = num(r"Failed (\d+) mesh checks")
    if failed is None and re.search(r"^\s*Mesh OK\.\s*$", text, re.MULTILINE):
        failed = 0.0
    if failed is not None:
        metrics["failed_checks"] = failed
    if not metrics:
        raise ValueError("not a checkMesh log: it has no max skewness, non-orthogonality or aspect ratio")
    checks: dict[str, Any] = {"regions": num(r"Number of regions:\s*(\d+)"),
                              "severely_non_orthogonal_faces": num(
                                  r"Number of severely non-orthogonal[^:]*:\s*(\d+)"),
                              "mesh_ok": bool(re.search(r"^\s*Mesh OK\.\s*$", text, re.MULTILINE)),
                              "failed_checks": failed}
    return {"name": name, "mesher": "openfoam-checkmesh", "dim": dim, "n_cells": _int(num(r"^\s*cells:\s*(\d+)")),
            "n_nodes": _int(num(r"^\s*points:\s*(\d+)")), "metrics": metrics,
            "boundary_tags": _checkmesh_patches(text), "checks": checks,
            "source": {"adapter": "checkMesh", "characters": len(text)}}


def report_from_mesh(points: Any, cells: Mapping[str, Any], *, name: str = "", mesher: str = "in-memory",
                     tags: Iterable[str] = ()) -> dict[str, Any]:
    """A report from a mesh in memory: element metrics from ``pinneapple_data.cae.quality`` and a watertightness check.

    ``cells`` maps VTK block names to ``(n, k)`` connectivity arrays (``{"tetra": ...}``, ``{"triangle": ...}``). A
    volume mesh is rated on its elements and on its boundary (every boundary face has to be part of a closed,
    manifold surface — one missing triangle is a hole the solver will leak through); a surface mesh is rated on its
    elements and checked directly.
    """
    from pinneapple_data.cae.model import CellBlock, Mesh
    from pinneapple_data.cae.quality import element_metrics, surface_checks

    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be (n, 3), got a shape of {pts.shape}")
    blocks = {str(t): np.asarray(c, int) for t, c in cells.items()}
    if not blocks:
        raise ValueError("cells is empty: there is nothing to rate")
    mesh = Mesh(points=pts, blocks=[CellBlock(t, c) for t, c in blocks.items()])
    dim = mesh.dim
    m = element_metrics(mesh)
    metrics: dict[str, Any] = {}
    # ``element_metrics`` answers in global cell order and leaves the blocks that are not of the mesh's dimension
    # as NaN: keep the slice of each top-dimensional block and let the NaN filter do the rest
    top = np.zeros(mesh.n_cells, bool)
    start = 0
    for b in mesh.blocks:
        if b.dim == dim:
            top[start:start + len(b.conn)] = True
        start += len(b.conn)
    for key, worst in (("scaled_jacobian", np.nanmin), ("element_skewness", np.nanmax), ("edge_ratio", np.nanmax)):
        v = m[key][top]
        if np.isfinite(v).any():
            metrics[key] = float(worst(v))
    checks: dict[str, Any] = {"dim": dim, "n_cells": mesh.n_cells, "n_nodes": mesh.n_points}
    if dim == 3:
        boundary = _boundary_faces(pts, blocks)
        surf = Mesh(points=pts, blocks=[CellBlock(t, c) for t, c in boundary.items() if len(c)])
        sc = surface_checks(surf)
        metrics["watertight"] = bool(sc.get("watertight", False))
        checks.update({k: sc.get(k) for k in ("open_edges", "nonmanifold_edges", "shells", "degenerate_faces")})
    elif mesh.is_surface:                                     # a shell: closedness is a property of the input
        sc = surface_checks(mesh)
        if sc:
            metrics["watertight"] = bool(sc.get("watertight", False))
            checks.update({k: sc.get(k) for k in ("open_edges", "nonmanifold_edges", "shells", "degenerate_faces")})
    else:
        # a planar 2-D mesh has an open boundary by construction; asking it to be watertight would fail every one
        checks["planar"] = True
    if np.isfinite(m["scaled_jacobian"]).any():
        checks["inverted_elements"] = int(np.sum(m["scaled_jacobian"] < 0))
    return {"name": name, "mesher": mesher, "dim": dim, "n_cells": mesh.n_cells, "n_nodes": mesh.n_points,
            "metrics": metrics, "boundary_tags": list(tags), "checks": checks,
            "source": {"adapter": "element_metrics + surface_checks"}}


def physical_groups(msh: str | Path) -> list[dict[str, Any]]:
    """The physical groups a gmsh ``.msh`` file declares, read from its ``$PhysicalNames`` block.

    ``[{"dim": 2, "tag": 1, "name": "wall"}, ...]``, in file order; an empty list when the file declares none (which
    is the usual reason a mesh cannot be given boundary conditions). Both the 2.2 and the 4.1 file formats use the
    same block, and a file whose block is malformed raises rather than returning a half-read list.
    """
    path = Path(msh)
    if not path.is_file():
        raise FileNotFoundError(f"no such mesh file: {path}")
    text = path.read_text(errors="replace")
    start = text.find("$PhysicalNames")
    if start < 0:
        return []
    end = text.find("$EndPhysicalNames", start)
    if end < 0:
        raise ValueError(f"{path.name}: $PhysicalNames without $EndPhysicalNames")
    lines = [ln.strip() for ln in text[start:end].splitlines()[1:] if ln.strip()]
    if not lines:
        raise ValueError(f"{path.name}: $PhysicalNames with no count line")
    try:
        n = int(lines[0])
    except ValueError:
        raise ValueError(f"{path.name}: $PhysicalNames count {lines[0]!r} is not an integer") from None
    out: list[dict[str, Any]] = []
    for i, line in enumerate(lines[1:1 + n], start=1):
        parts = re.findall(r'"([^"]*)"', line)
        head = line.split('"')[0].split()
        if len(head) < 2 or not parts:
            raise ValueError(f"{path.name}: physical group line {i} is {line!r}, expected `<dim> <tag> \"<name>\"`")
        out.append({"dim": int(head[0]), "tag": int(head[1]), "name": parts[0]})
    if len(out) != n:
        raise ValueError(f"{path.name}: $PhysicalNames says {n} groups, {len(out)} could be read")
    return out


# ------------------------------------------------------------------------------------------- helpers
def _int(value: float | None) -> int | None:
    return None if value is None else int(value)


def _boundary_faces(points: np.ndarray, cells: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The faces that belong to exactly one cell, grouped by their node count (the boundary of a volume mesh)."""
    from pinneapple_data.cae.model import CELL_FACES

    faces = [c[:, list(f)] for t, c in cells.items() for f in CELL_FACES.get(t, [])]
    out: dict[str, np.ndarray] = {}
    for k in sorted({f.shape[1] for f in faces}):
        f = np.concatenate([x for x in faces if x.shape[1] == k])
        _, inv, cnt = np.unique(np.sort(f, 1), axis=0, return_inverse=True, return_counts=True)
        out["triangle" if k == 3 else "quad" if k == 4 else f"{k}-gon"] = f[cnt[inv.ravel()] == 1]
    return out


def _checkmesh_patches(text: str) -> list[str]:
    """The patch names from checkMesh's patch table (`Checking patch topology for multiply connected surfaces`)."""
    start = text.find("Checking patch topology")
    if start < 0:
        return []
    names: list[str] = []
    for line in text[start:].splitlines()[1:]:
        if not line.strip():
            if names:
                break
            continue
        m = re.match(r"^\s+(\S+)\s+\d+\s+\d+\s+\S", line)
        if m and m.group(1) not in ('".*"', '"."'):        # the aggregate of every patch is not a patch
            names.append(m.group(1))
        elif names:
            break
    return names
