# 03 — Unified Geometry API (CAD)

A drawing or a solid read back and **measured**, independently of the code that wrote it. `pp.geometry` binds the
CSG primitives and `pinneapple_core.Geometry` (a region with named boundary parts); the verification half comes
from `pinneapple_design.drawing_checks`, which parses the file with `ezdxf` and `cadquery` — packages nothing in
this repository wrote. Reach for it when a drawing or a STEP file has to be *checked* rather than produced: a DXF
that opens is not a drawing that is right, and a STEP that appears is not a solid that survived the write.

Needs `ezdxf` and `cadquery` (the `[design]` extra). Neither is imported by the module until the call; with one
missing, the check comes back **failed with the reason** — an unexecuted check is not a passing one.

## Template

```python
import tempfile
from pathlib import Path

import cadquery as cq
import ezdxf

import pinneapple as pp

folder = Path(tempfile.mkdtemp())

# a plate, drawn by ezdxf directly: the check must not trust this file just because we wrote it
drawing = ezdxf.new()
modelspace = drawing.modelspace()
modelspace.add_lwpolyline([(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)], close=True)
modelspace.add_linear_dim(base=(0.0, -3.0), p1=(0.0, 0.0), p2=(20.0, 0.0)).render()
plate = folder / "plate.dxf"
drawing.saveas(plate)

right = pp.geometry.check_dxf(plate, expected_mm={"width": 20.0, "height": 10.0})
wrong = pp.geometry.check_dxf(plate, expected_mm={"width": 50.0, "height": 10.0})
print(right.ok, right.facts["width"], right.facts["height"], right.facts["loops"], right.facts["dimensions_checked"])
print(wrong.ok, wrong.problems)

# a solid written to STEP and read back: volume, area and face count compared with what went out
roundtrip = pp.geometry.step_roundtrip(lambda: cq.Workplane("XY").box(20.0, 10.0, 5.0), folder / "box.step")
reread = pp.geometry.check_step(folder / "box.step", reference=roundtrip.facts["before"])
print(roundtrip.ok, round(roundtrip.facts["before"]["volume"], 6), roundtrip.facts["before"]["faces"],
      roundtrip.facts["relative"], reread.ok)
```

**What to expect.**

```
True 20.0 10.0 1 1
False ['width is 20 mm, the drawing was asked for 50 mm']
True 1000.0 6 {'volume': 0.0, 'area': 0.0} True
```

`check_dxf` chains the open curves end to end (two halves that meet are one contour, a gap is reported by name),
compares the bounding box with the size the drawing was asked for, and checks each `DIMENSION` entity's stated
measurement against the distance between the two points it annotates. The 20 × 10 × 5 mm box measures 1000 mm³ and
6 faces before and after the STEP write, with a relative change of exactly 0. `check_step` is what an *arriving*
STEP gets: give it the numbers it was written from and every one is compared at `rtol` (1e-6 by default).

A refusal, from a contour that does not close:

```python
import tempfile
from pathlib import Path

import ezdxf

import pinneapple as pp

folder = Path(tempfile.mkdtemp())
drawing = ezdxf.new()
drawing.modelspace().add_lwpolyline([(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 9.0)], close=False)
open_plate = folder / "open.dxf"
drawing.saveas(open_plate)

report = pp.geometry.check_dxf(open_plate, expected_mm={"width": 20.0, "height": 10.0})
print(report.ok)
print(report.problems)
```

**What to expect.**

```
False
['1 contour(s) never close: LWPOLYLINE#0']
```

The fourth edge stops 1 mm short of its start, so the outline is an open chain and the check names the entity that
does not close rather than calling it a contour.

## Where it lives

- `pinneapple_design/drawing_checks.py` — `check_dxf`, `check_step`, `step_roundtrip`, `DrawingCheck`.
- `pinneapple/geometry.py` — the namespace, plus `CSGRectangle`/`CSGCircle`/`CSGUnion`/`CSGDifference`/
  `CSGIntersection`/`CSGPolygon` from `pinneapple_design.geometry`.
- `pinneapple_core/geometry.py` — `Geometry` (a `Domain` with named boundary parts) and its simple mesher.
- `pinneapple_llm/cad_*` — requirements-to-DXF (PR #3547). Its example, `examples/requirements_to_dxf.py`, needs a
  live multimodal endpoint (`CAD_API_KEY`, `CAD_BASE_URL`, `CAD_MODEL`) and is not exercised here.
- Tests: `tests/test_drawing_checks.py` (10), `tests/test_requirements_to_dxf.py`, `tests/test_cad_quality_and_solid.py`.
