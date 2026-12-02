"""Explicit, optional CLI orchestration of the upstream fixed-2D CAD compiler."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def train_cad(cad, settings, output, *, unit, mesh_size_mm,
              executable="formamech", timeout=3600, plan_only=False):
    """Import, inspect, prepare, compile and verify a candidate bundle.

    Output must not exist. Boundary identifiers in settings must correspond
    to the imported CAD. A nonzero upstream exit stops the workflow.
    """
    cad, settings, root = (Path(p).resolve() for p in (cad, settings, output))
    if cad.suffix.lower() not in {".step", ".stp", ".dxf"}:
        raise ValueError("Expected STEP or DXF")
    if not cad.is_file() or not settings.is_file():
        raise FileNotFoundError("CAD and settings files required")
    if mesh_size_mm <= 0 or timeout <= 0:
        raise ValueError("Positive mesh size and timeout required")
    root.mkdir(parents=True, exist_ok=False)
    logs = []
    def run(*args):
        command = [executable, *map(str, args)]
        result = subprocess.run(command, cwd=root, capture_output=True,
                                text=True, timeout=timeout, check=False)
        logs.append({"command": command, "returncode": result.returncode,
                     "stdout": result.stdout, "stderr": result.stderr})
        (root / "execution.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
        result.check_returncode()
    run("cad", "import", cad, "--unit", unit, "--mesh-size-mm", mesh_size_mm,
        "--output", "geometry")
    run("cad", "inspect", "geometry")
    args = ["cad", "prepare", "--project", "geometry", "--settings", settings,
            "--output", "inputs"]
    if not plan_only:
        args.append("--execution-profile")
    run(*args)
    args = ["compile", "--spec", "inputs/problem.json", "--config",
            "inputs/config.json", "--output", "model-run"]
    if plan_only:
        args.append("--plan-only")
    run(*args)
    if plan_only:
        return {"status": "PLANNED", "output": str(root)}
    bundle = root / "model-run/candidate-bundle"
    run("bundle", "verify", bundle)
    return {"status": "CANDIDATE_NOT_VERIFIED", "bundle": str(bundle),
            "report": str(root / "model-run/report.json")}
