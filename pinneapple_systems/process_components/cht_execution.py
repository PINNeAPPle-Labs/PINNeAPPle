"""Trusted local workflow helper; not an HTTP command execution interface."""
import re
from pathlib import Path


def mesh_verdict(log):
    """Require explicit success, not merely a zero process exit code."""
    if re.search(r"FOAM FATAL|Failed\s+[1-9]\d*\s+mesh checks|Mesh has .* errors",log,re.I):
        return False
    return bool(re.search(r"^\s*Mesh OK\.\s*$",log,re.M))


def preflight_commands():
    """Fixed commands, distinct logs, no caller-provided shell fragments."""
    return ["blockMesh","splitMeshRegions -cellZones -overwrite",
            *[f"checkMesh -region {r} -allTopology -allGeometry" for r in ("hot","wall","cold")]]


def verify_region_logs(case):
    root=Path(case)
    checks={}
    for region in ("hot","wall","cold"):
        path=root/f"log.checkMesh.{region}"
        checks[region]=path.is_file() and mesh_verdict(path.read_text(errors="replace"))
    return {"checks":checks,"mesh_verified":all(checks.values()),
            "qualification":"not_qualified"}


def guarded_solver_commands():
    """Adapter commands are trusted constants. Shell guard runs before solver."""
    commands=["blockMesh","splitMeshRegions -cellZones -overwrite"]
    for region in ("hot","wall","cold"):
        # The adapter redirects the outer command to its own log.
        # Keep per-region evidence in separate files.
        commands.append(f"bash -c 'checkMesh -region {region} -allTopology -allGeometry > log.checkMesh.{region} 2>&1 && grep -Eq \"^[[:space:]]*Mesh OK\\.[[:space:]]*$\" log.checkMesh.{region} && ! grep -Eiq \"FOAM FATAL|Failed[[:space:]]+[1-9][0-9]*[[:space:]]+mesh checks|Mesh has .* errors\" log.checkMesh.{region}'")
    # Deliberate stop: actual coupled patch mapping must be inspected separately.
    return commands


def preflight_adapter_params(case_directory):
    return {"case":str(Path(case_directory).resolve()),"solver":"chtMultiRegionFoam",
            "commands":guarded_solver_commands()}
