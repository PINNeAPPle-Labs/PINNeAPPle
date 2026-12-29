"""Independent FreeCAD/OCC reference cases for SolidCraft qualification.

Run the worker in a Python interpreter compatible with FreeCAD's installed
extension modules (not necessarily the interpreter running PINNeAPPle).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

REFERENCE_VOLUMES_MM3 = {
    "box": 100.0,
    "boolean_cut": 100.0 - 2 * math.pi,
    "extrusion": 100.0,
    "loft": 56.0,  # square frustum: h/3 * (A1+A2+sqrt(A1*A2))
    "sweep": 10 * math.pi,  # circular profile along a straight centreline
    "multi_body": 300.0,  # disjoint components; not a constraint-solving test
}


def run_reference(output: Path, case: str = "box", *,
                  python: str | None = None, module_dir: str | None = None,
                  freecadcmd: str = "freecadcmd", timeout: float = 120) -> dict:
    """Run one fresh process and independently re-read its STEP artifact."""
    if case not in REFERENCE_VOLUMES_MM3:
        raise ValueError(f"Unknown CAD reference case: {case}")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PINNEAPPLE_CAD_JOB": str(output),
           "PINNEAPPLE_CAD_CASE": case, "QT_QPA_PLATFORM": "offscreen"}
    if module_dir:
        env["PINNEAPPLE_FREECAD_MODULE_DIR"] = module_dir
    command = [python or freecadcmd, str(Path(__file__).resolve())]
    with (output / "freecad.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, env=env, cwd=output, stdout=log,
                       stderr=subprocess.STDOUT, timeout=timeout, check=True)
    result_file = output / "volume.json"
    if not result_file.is_file():
        raise RuntimeError("FreeCAD returned without a result; see freecad.log. "
                           "Try --freecad-python with a compatible interpreter.")
    result = json.loads(result_file.read_text(encoding="utf-8"))
    for key in ("native", "step"):
        path = output / result[key]
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing FreeCAD {key} artifact")
    if not result["passed"]:
        raise RuntimeError(f"FreeCAD reference checks failed: {result}")
    return result


def _worker() -> None:
    import sys

    module_dir = os.environ.get("PINNEAPPLE_FREECAD_MODULE_DIR")
    if module_dir:
        sys.path.insert(0, module_dir)
    import FreeCAD as App
    import Part

    case = os.environ["PINNEAPPLE_CAD_CASE"]
    output = Path(os.environ["PINNEAPPLE_CAD_JOB"])
    v = App.Vector

    def rectangle(x, y, z, dx, dy):
        corners = [v(x, y, z), v(x + dx, y, z), v(x + dx, y + dy, z),
                   v(x, y + dy, z)]
        return Part.makePolygon(corners + [corners[0]])

    box = Part.makeBox(10, 5, 2)
    if case == "box":
        shapes = [box]
    elif case == "boolean_cut":
        shapes = [box.cut(Part.makeCylinder(1, 2, v(5, 2.5, 0)))]
    elif case == "extrusion":
        shapes = [Part.Face(rectangle(0, 0, 0, 10, 5)).extrude(v(0, 0, 2))]
    elif case == "loft":
        shapes = [Part.makeLoft([rectangle(-2, -2, 0, 4, 4),
                                 rectangle(-1, -1, 6, 2, 2)], True, True)]
    elif case == "sweep":
        profile = Part.Wire([Part.makeCircle(1, v(0, 0, 0), v(0, 0, 1))])
        spine = Part.Wire([Part.makeLine(v(0, 0, 0), v(0, 0, 10))])
        shapes = [spine.makePipeShell([profile], True, False)]
    elif case == "multi_body":
        shapes = [Part.makeBox(10, 5, 2, v(15 * i, 0, 0)) for i in range(3)]
    else:
        raise ValueError(case)
    doc = App.newDocument("Reference")
    for i, shape in enumerate(shapes):
        obj = doc.addObject("Part::Feature", f"Part{i}")
        obj.Shape = shape
    doc.recompute()
    compound = Part.Compound(shapes) if len(shapes) > 1 else shapes[0]
    doc.saveAs(str(output / "box.FCStd"))
    compound.exportStep(str(output / "box.step"))
    reopened = Part.read(str(output / "box.step"))
    expected = REFERENCE_VOLUMES_MM3[case]
    volume = float(compound.Volume)
    roundtrip = float(reopened.Volume)
    solids = len(reopened.Solids)
    checks = {
        "valid": bool(compound.isValid() and reopened.isValid()),
        "closed": all(s.isClosed() for s in compound.Solids + reopened.Solids),
        "solid_count": solids == len(shapes) == len(compound.Solids),
        "analytic_volume": math.isclose(volume, expected, rel_tol=1e-6),
        "step_volume": math.isclose(roundtrip, expected, rel_tol=1e-6),
    }
    result = {"backend": "freecad", "version": ".".join(App.Version()[:3]),
              "case": case, "native": "box.FCStd", "step": "box.step",
              "volume_mm3": volume, "step_volume_mm3": roundtrip,
              "expected_volume_mm3": expected, "n_solids": solids,
              "checks": checks, "passed": all(checks.values())}
    (output / "volume.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    App.closeDocument(doc.Name)


if __name__ == "__main__":
    _worker()
