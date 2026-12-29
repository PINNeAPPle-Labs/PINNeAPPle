"""Compare independent SolidCraft and FreeCAD box jobs; no synthetic timings."""
import argparse
import asyncio
import json
import platform
import time
from pathlib import Path

from pinneapple_tools.automation.adapters.freecad_reference import REFERENCE_VOLUMES_MM3, run_reference
from pinneapple_tools.automation.adapters.solidcraft import generate_box
from pinneapple_tools.automation.adapters.solidcraft_cases import reference_recipe
from pinneapple_tools.automation.adapters.solidcraft_recipe import run_recipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--freecad", default="freecadcmd")
    parser.add_argument("--freecad-python", help="Python interpreter with FreeCAD bindings")
    parser.add_argument("--freecad-module-dir", help="Directory containing FreeCAD.so, Part.so, etc.")
    parser.add_argument("--solidcraft", default="solidcraft-cli")
    parser.add_argument("--backend", choices=("both", "solidcraft", "freecad"), default="both")
    parser.add_argument("--case", choices=tuple(REFERENCE_VOLUMES_MM3), default="box")
    parser.add_argument("--recipe", type=Path,
                        help="Trusted SolidCraft commands JSON for the selected non-box reference")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    commands = json.loads(args.recipe.read_text()) if args.recipe else None
    if args.case != "box" and args.backend != "freecad" and commands is None:
        try:
            commands = reference_recipe(args.case)
        except ValueError as exc:
            parser.error(str(exc))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "manifest.json").write_text(json.dumps({
        "platform": platform.platform(), "python": platform.python_version(),
        "case": args.case, "runs_per_backend": args.runs, "requested_backend": args.backend,
        "expected_volume_mm3": REFERENCE_VOLUMES_MM3[args.case],
        "recipe": commands, "time_scope": "cold process, construction, measurement and native/STEP export; "
        "FreeCAD includes STEP reimport, so timing is not a pure CAD kernel speed comparison",
    }, indent=2))
    rows = []
    for i in range(args.runs):
        order = ("solidcraft", "freecad") if i % 2 == 0 else ("freecad", "solidcraft")
        for backend in order:
            if args.backend not in ("both", backend):
                continue
            path = root / f"{backend}-{i:03d}"
            start = time.perf_counter()
            row = {"backend": backend, "run": i, "case": args.case}
            try:
                if backend == "solidcraft":
                    if commands is None:
                        result = asyncio.run(generate_box(path, 10, 5, 2, executable=args.solidcraft))
                    else:
                        result = asyncio.run(run_recipe(
                            path, commands, executable=args.solidcraft,
                            expected_volume_mm3=REFERENCE_VOLUMES_MM3[args.case],
                            expected_bodies=3 if args.case == "multi_body" else 1))
                else:
                    result = run_reference(path, args.case, python=args.freecad_python,
                                           module_dir=args.freecad_module_dir, freecadcmd=args.freecad)
                volume = result["volume_mm3"]
                expected = REFERENCE_VOLUMES_MM3[args.case]
                row.update(volume_mm3=volume, relative_error=abs(volume-expected)/expected,
                           version=result["version"], passed=abs(volume-expected)/expected <= 1e-6)
                if backend == "freecad":
                    row.update(step_volume_mm3=result["step_volume_mm3"], checks=result["checks"])
            except Exception as exc:
                row.update(passed=False, error=str(exc))
            row["seconds"] = time.perf_counter()-start
            rows.append(row)
            (root / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
