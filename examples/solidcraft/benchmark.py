"""Run 50 independent SolidCraft and FreeCAD box jobs; no synthetic timings."""
import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

from pinneapple_tools.automation.adapters.solidcraft import generate_box

FREECAD_SCRIPT = """
import FreeCAD as App
import Part
import json
from pathlib import Path
import os
p = Path(os.environ["PINNEAPPLE_CAD_JOB"])
d = App.newDocument("Benchmark")
shape = Part.makeBox(10, 5, 2)
obj = d.addObject("Part::Feature", "Box")
obj.Shape = shape
d.recompute()
d.saveAs(str(p / "box.FCStd"))
shape.exportStep(str(p / "box.step"))
(p / "volume.json").write_text(json.dumps({"volume_mm3": shape.Volume}))
"""


def main():
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--freecad", default="FreeCADCmd")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(args.runs):
        for backend in (("solidcraft", "freecad") if i % 2 == 0 else ("freecad", "solidcraft")):
            path = root / f"{backend}-{i:03d}"
            start = time.perf_counter()
            row = {"backend": backend, "run": i}
            try:
                if backend == "solidcraft":
                    result = asyncio.run(generate_box(path, 10, 5, 2))
                else:
                    path.mkdir()
                    script = path / "job.py"
                    script.write_text(FREECAD_SCRIPT)
                    subprocess.run([args.freecad, str(script)], check=True, timeout=120,
                                   env={**os.environ, "PINNEAPPLE_CAD_JOB": str(path)},
                                   capture_output=True)
                    result = json.loads((path / "volume.json").read_text())
                volume = result["volume_mm3"]
                row.update(volume_mm3=volume, relative_error=abs(volume-100)/100,
                           passed=abs(volume-100)<1e-4 and (path/"box.step").stat().st_size>0)
            except Exception as exc:
                row.update(passed=False, error=str(exc))
            row["seconds"] = time.perf_counter()-start
            rows.append(row)
            (root/"results.json").write_text(json.dumps(rows, indent=2))
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
