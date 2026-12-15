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
