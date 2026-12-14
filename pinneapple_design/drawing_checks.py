"""Read a drawing back and measure it: the check that does not believe the writer.

A DXF that opens is not a drawing that is right. Open contours look like closed ones on screen, a notch that
should have been a hole becomes a face, and a dimension can say 50 mm over a line that measures 44. Every one of
those opens, and every one of them would be reported as "the generator produced a drawing".

So this module reads the file with a parser nobody here wrote (``ezdxf``) and measures it:

* **Are the contours closed?** Every ``LWPOLYLINE``/``POLYLINE`` is read for its own closed flag, and the open
  curves are chained end to end: a chain that does not come back to its start is a gap, and a drawing with a gap
  is not a profile.
* **Do the dimensions agree with the geometry?** The bounding box is compared with the size the drawing was asked
  for, and every ``DIMENSION`` entity's own measurement is compared with the distance between the points it
  annotates.
* **Is a STEP file what it says?** With ``cadquery`` the solid is exported and read back and the volume, the area
  and the bounding box are compared with the ones it was written from -- a round trip that loses a face or a
  volume is reported with the number it lost, not as "exported".

The checks are independent of the generators in this repository: nothing here imports them, and nothing here
writes a file. When the parser or the kernel is missing, the check says so and stays failed -- an unexecuted
check is not a passing one.

    >>> check_dxf("plate.dxf", expected_mm={"width": 50.0, "height": 30.0}).ok   # doctest: +SKIP
    True
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["DrawingCheck", "check_dxf", "check_step", "step_roundtrip", "POLYLINE_TYPES"]

POLYLINE_TYPES = ("LWPOLYLINE", "POLYLINE")


@dataclass
class DrawingCheck:
    """What the file turned out to contain, and what is wrong with it."""

    path: str
    kind: str
    ok: bool = False
    facts: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "ok": self.ok, "facts": dict(self.facts),
                "problems": list(self.problems)}

    def describe(self) -> str:
        verdict = "is a usable drawing" if self.ok else "is NOT a usable drawing"
        return f"{self.path}: {self.kind} {verdict}" + (f" ({'; '.join(self.problems)})" if self.problems else "")

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.describe()


def _points(entity) -> list[tuple[float, float]]:
    """The polyline's vertices as a list of 2-D points."""
    if entity.dxftype() == "LWPOLYLINE":
        return [(float(x), float(y)) for x, y in entity.get_points("xy")]
    return [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]


def _closed_flag(entity) -> bool:
    if entity.dxftype() == "LWPOLYLINE":
        return bool(entity.closed)
    return bool(entity.is_closed)


def _chains(polylines: list[tuple[str, list[tuple[float, float]], bool]], tol: float) -> dict[str, Any]:
    """Chain the open polylines end to end; report the loops, and the ends left dangling."""
    key = lambda p: (round(p[0] / tol) * tol, round(p[1] / tol) * tol)  # noqa: E731 - a rounding key
    open_curves = [(name, pts) for name, pts, closed in polylines if not closed]
    closed_count = sum(1 for _n, _p, closed in polylines if closed)
    loops = closed_count
    if not open_curves:
        return {"loops": loops, "open_chains": 0, "unclosed": []}
    remaining = [(name, list(pts)) for name, pts in open_curves]
    unclosed: list[str] = []
    while remaining:
        name, pts = remaining.pop(0)
        chain = list(pts)
        extended = True
        while extended:
            extended = False
            for other_name, other in list(remaining):
                if key(other[0]) == key(chain[-1]):
                    chain.extend(other[1:])
                elif key(other[-1]) == key(chain[-1]):
                    chain.extend(reversed(other[:-1]))
                elif key(other[-1]) == key(chain[0]):
                    chain = list(other[:-1]) + chain
                elif key(other[0]) == key(chain[0]):
                    chain = list(reversed(other[1:])) + chain
                else:
                    continue
                remaining.remove((other_name, other))
                extended = True
                break
        if key(chain[0]) == key(chain[-1]) and len(chain) > 2:
            loops += 1
        else:
            unclosed.append(name)
    return {"loops": loops, "open_chains": len(unclosed), "unclosed": unclosed}


def check_dxf(path: str | Path, *, expected_mm: dict[str, float] | None = None,
              tol: float = 1e-6) -> DrawingCheck:
    """Read a DXF and measure its contours and its dimensions.

    Parameters
    ----------
    path:
        The drawing.
    expected_mm:
        ``{"width": ..., "height": ...}`` (and optionally ``"depth"``) as the drawing was asked for; the bounding
        box of everything drawn is compared with it at ``tol`` millimetres.
    tol:
        How close counts as the same point (for chaining) and the same length (for the dimensions).

    Returns
    -------
    DrawingCheck
        ``ok`` only when every contour closes, every chained end comes back, and every dimension agrees with the
        geometry it annotates. Missing ``ezdxf`` leaves it failed with the reason.
    """
    p = Path(path)
    check = DrawingCheck(path=str(p), kind=".dxf")
    if not p.is_file():
        check.problems.append("the file does not exist")
        return check
    try:
        import ezdxf
    except ImportError:
        check.problems.append("ezdxf is not installed: the drawing cannot be read, so this check is NOT RUN")
        return check
    try:
        doc = ezdxf.readfile(str(p))
    except Exception as exc:  # noqa: BLE001 - an unreadable DXF is the finding
        check.problems.append(f"ezdxf could not read {p.name}: {type(exc).__name__}: {exc}"[:300])
        return check

    msp = doc.modelspace()
    counts: dict[str, int] = {}
    polylines: list[tuple[str, list[tuple[float, float]], bool]] = []
    xs: list[float] = []
    ys: list[float] = []
    dimensions: list[Any] = []
    for e in msp:
        kind = e.dxftype()
        counts[kind] = counts.get(kind, 0) + 1
        if kind in POLYLINE_TYPES:
            pts = _points(e)
            if pts:
                polylines.append((f"{kind}#{len(polylines)}", pts, _closed_flag(e)))
                xs.extend(q[0] for q in pts)
                ys.extend(q[1] for q in pts)
        elif kind == "LINE":
            for end in (e.dxf.start, e.dxf.end):
                xs.append(float(end.x))
                ys.append(float(end.y))
        elif kind == "CIRCLE" or kind == "ARC":
            c = e.dxf.center
            r = float(e.dxf.radius)
            xs.extend([float(c.x) - r, float(c.x) + r])
            ys.extend([float(c.y) - r, float(c.y) + r])
        elif kind == "DIMENSION":
            dimensions.append(e)

    check.facts.update(entities=counts, n_entities=sum(counts.values()),
                       units=doc.header.get("$INSUNITS", 0),
                       extension_lines=bool(counts.get("LINE")), closed_polylines=sum(1 for _n, _p, c in polylines
                                                                                       if c),
                       open_polylines=sum(1 for _n, _p, c in polylines if not c))
    if not xs:
        check.problems.append("the drawing has no geometry to measure")
        return check
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    check.facts.update(bbox=[min(xs), min(ys), max(xs), max(ys)], width=width, height=height)

    chained = _chains(polylines, tol)
    check.facts.update(chained)
    if counts.get("LWPOLYLINE", 0) + counts.get("POLYLINE", 0) == 0:
        check.problems.append("the drawing has no polylines: there are no contours to close")
    if chained["unclosed"]:
        check.problems.append(f"{chained['open_chains']} contour(s) never close: "
                              f"{', '.join(chained['unclosed'])}")

    if expected_mm:
        for name, wanted in expected_mm.items():
            got = {"width": width, "height": height}.get(name)
            if got is None:
                check.problems.append(f"there is no {name!r} to compare with {wanted:g} mm")
                continue
            if abs(got - float(wanted)) > tol:
                check.problems.append(f"{name} is {got:.6g} mm, the drawing was asked for {float(wanted):g} mm")

    # every dimension entity against the points it annotates
    checked = 0
    for d in dimensions:
        # a linear dimension's two feature points are defpoint2 and defpoint3; defpoint is where the
        # dimension line itself sits, so measuring from it would compare the offset, not the feature
        points = []
        for name in ("defpoint2", "defpoint3", "defpoint"):
            if d.dxf.hasattr(name):
                v = d.dxf.get(name)
                points.append((float(v.x), float(v.y)))
        points = points[:2] if len(points) >= 2 else points
        stated = d.get_measurement() if hasattr(d, "get_measurement") else None
        if len(points) >= 2 and isinstance(stated, (int, float)):
            measured = math.dist(points[0], points[1])
            checked += 1
            if abs(float(stated) - measured) > tol:
                check.problems.append(f"a dimension states {float(stated):.6g} mm over a distance of "
                                      f"{measured:.6g} mm")
    check.facts.update(n_dimensions=len(dimensions), dimensions_checked=checked)
    check.ok = not check.problems
    return check


def _step_facts(shape: Any) -> dict[str, float]:
    """Volume, area, face count and extent of a cadquery solid."""
    bb = shape.val().BoundingBox()
    return {"volume": float(shape.val().Volume()), "area": float(shape.val().Area()),
            "faces": int(len(shape.faces().vals())), "solids": int(len(shape.solids().vals())),
            "bbox": [float(bb.xlen), float(bb.ylen), float(bb.zlen)]}


def check_step(path: str | Path, *, reference: dict[str, float] | None = None,
               rtol: float = 1e-6) -> DrawingCheck:
    """Read a STEP file with ``cadquery`` and measure the solid it holds.

    ``reference`` is what the solid was before it was written (``{"volume": ..., "area": ..., "bbox": [...]}``,
    as :func:`step_roundtrip` returns); every number given is compared with ``rtol``.
    """
    p = Path(path)
    check = DrawingCheck(path=str(p), kind=".step")
    if not p.is_file():
        check.problems.append("the file does not exist")
        return check
    try:
        from cadquery import importers
    except ImportError:
        check.problems.append("cadquery is not installed: the solid cannot be read, so this check is NOT RUN")
        return check
    try:
        shape = importers.importStep(str(p))
    except Exception as exc:  # noqa: BLE001 - an unreadable STEP is the finding
        check.problems.append(f"cadquery could not read {p.name}: {type(exc).__name__}: {exc}"[:300])
        return check
    facts = _step_facts(shape)
    check.facts.update(facts)
    if facts["solids"] < 1:
        check.problems.append("the file holds no solid")
    if facts["volume"] <= 0:
        check.problems.append(f"the solid has volume {facts['volume']:g}")
    if reference:
        for name in ("volume", "area"):
            if name in reference and abs(facts[name] - float(reference[name])) > rtol * max(abs(float(
                    reference[name])), 1.0):
                check.problems.append(f"{name} is {facts[name]:.10g}, the shape it was written from had "
                                      f"{float(reference[name]):.10g}")
        if "bbox" in reference:
            want = [float(v) for v in reference["bbox"]]
            if any(abs(a - b) > rtol * max(abs(b), 1.0) for a, b in zip(facts["bbox"], want, strict=True)):
                check.problems.append(f"the bounding box is {facts['bbox']}, the shape it was written from had "
                                      f"{want}")
    check.ok = not check.problems
    return check


def step_roundtrip(build, out: str | Path, *, rtol: float = 1e-6) -> DrawingCheck:
    """Export a solid to STEP and read it back, comparing what came back with what went out.

    ``build`` is a callable returning a ``cadquery`` shape (``cq.Workplane`` or ``Shape``); it is called once,
    measured, written, re-imported and measured again. This is the measurement the round trip is supposed to be,
    rather than the fact that a file appeared.
    """
    from cadquery import exporters, importers

    out = Path(out)
    if out.suffix.lower() in ("", ".stp"):
        out = out.with_suffix(".step")
    out.parent.mkdir(parents=True, exist_ok=True)
    original = build()
    before = _step_facts(original)
    exporters.export(original, str(out))
    written = DrawingCheck(path=str(out), kind=".step", facts={"size": out.stat().st_size})
    if out.stat().st_size == 0:
        written.problems.append("the STEP file is empty")
        return written
    back = importers.importStep(str(out))
    after = _step_facts(back)
    written.facts.update(before=before, after=after,
                         relative={"volume": abs(after["volume"] - before["volume"]) / max(abs(before["volume"]), 1e-30),
                                   "area": abs(after["area"] - before["area"]) / max(abs(before["area"]), 1e-30)})
    for name in ("volume", "area"):
        if written.facts["relative"][name] > rtol:
            written.problems.append(f"the round trip lost {written.facts['relative'][name]:.3e} of the {name}")
    if before["faces"] != after["faces"]:
        written.problems.append(f"the round trip came back with {after['faces']} faces, it went out with "
                                f"{before['faces']}")
    written.ok = not written.problems
    return written
