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
