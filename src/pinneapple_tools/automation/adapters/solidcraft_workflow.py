"""Register the SolidCraft workflow actions and evidence-bound CAE handoff."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

from .base import ActionFailed, ActionResult, Adapter, StepContext, register
from .solidcraft import available
from .solidcraft_recipe import run_recipe, sha256


def _verified_step(evidence_path: Path) -> tuple[dict, Path]:
    """Check trusted CAD evidence and return its exact single-domain STEP."""
    evidence_path = Path(evidence_path).resolve()
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if evidence.get("backend") != "solidcraft" or evidence.get("geometry_check") != "reference_matched":
        raise ValueError("A SolidCraft recipe with an independent volume reference is required")
    # Multi-body simulation requires separate domain/assembly contact and interface assignment.
    if evidence.get("body_count") != 1:
        raise ValueError("A single closed simulation domain is required; assemblies need explicit interfaces")
    step_info = evidence["artifacts"]["step"]
    step = (evidence_path.parent / step_info["path"]).resolve()
    if step.parent != evidence_path.parent or step.suffix.lower() not in (".step", ".stp"):
        raise ValueError("Invalid STEP path in CAD evidence")
    if sha256(step) != step_info["sha256"]:
        raise ValueError("STEP digest does not match the CAD evidence")
    return evidence, step


def mesh_recipe(evidence_path: Path, output: Path, *, h_m: float, volume_rtol: float = 0.02,
                max_elements: int = 200_000) -> dict:
    """Mesh the exact STEP exported by a qualified recipe with the existing mesher.

    Explicitly convert CAD millimetres to SI. This produces geometry/mesh
    evidence, not simulation labels, BC assignments, or a validated surrogate.
    """
    if not math.isfinite(h_m) or h_m <= 0:
        raise ValueError("h_m must be finite and positive")
    if not math.isfinite(volume_rtol) or not 0 < volume_rtol <= 0.05:
        raise ValueError("volume_rtol must be in (0, 0.05]")
    if type(max_elements) is not int or max_elements < 1:
        raise ValueError("max_elements must be positive")
    evidence_path = Path(evidence_path).resolve()
    evidence, step = _verified_step(evidence_path)
    step_info = evidence["artifacts"]["step"]
    expected_m3 = float(evidence["volume_mm3"]) * 1e-9
    if not math.isfinite(expected_m3) or expected_m3 <= 0:
        raise ValueError("CAD volume must be finite and positive")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from pinneapple_design.geometry.mesh.generate import generate_mesh

    mesh = generate_mesh(geometry=str(step), scale=1e-3, h=h_m, out_dir=str(output),
                         max_elements=max_elements)
    mesh_volume = float(mesh["volume"])
    sicn_min = float(mesh["sicn_min"]) if mesh.get("sicn_min") is not None else None
    n_elements = int(mesh["n_elements"])
    checks = {
        "volume_mesh": mesh["dim"] == 3 and 0 < n_elements <= max_elements,
        "element_quality": sicn_min is not None and math.isfinite(sicn_min) and sicn_min > 0,
        "volume_agreement": math.isfinite(mesh_volume) and math.isclose(
            mesh_volume, expected_m3, rel_tol=volume_rtol),
    }
    files = {}
    for kind, name in mesh.get("files", {}).items():
        path = Path(name).resolve()
        if path.is_file():
            if not path.is_relative_to(output):
                raise RuntimeError("Mesher returned an artifact outside its output directory")
            files[kind] = {"path": path.relative_to(output).as_posix(), "sha256": sha256(path)}
    checks["mesh_artifact"] = "msh" in files
    result = {"status": "mesh_checked" if all(checks.values()) else "rejected",
              "cad_evidence_sha256": sha256(evidence_path), "step_sha256": step_info["sha256"],
              "geometry_units": "m", "expected_volume_m3": expected_m3, "mesh_volume_m3": mesh_volume,
              "volume_rtol": volume_rtol, "sicn_min": sicn_min, "n_elements": n_elements,
              "backend": mesh.get("backend"), "h_m": h_m, "checks": checks, "artifacts": files,
              "solver_ready": False, "missing": ["named boundary groups", "physics and material/BC contract",
                                                 "solver convergence", "independent physics reference"]}
    (output / "mesh_evidence.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if not all(checks.values()):
        raise RuntimeError(f"CAD mesh rejected: {checks}")
    return result


def _path(path: str, ctx: StepContext) -> Path:
    return Path(path) if Path(path).is_absolute() else ctx.run_dir / path


class SolidCraftAdapter(Adapter):
    name = "solidcraft"
    mode = "api"
    actions = ("recipe", "mesh", "openfoam_geometry")

    def available(self, toolchain) -> tuple[bool, str]:
        ok = available() and importlib.util.find_spec("mcp") is not None
        return ok, "ok" if ok else "missing solidcraft-cli or Python MCP SDK"

    def do_recipe(self, params: dict[str, Any], ctx: StepContext) -> ActionResult:
        from ..record import Check, Evidence

        target = ctx.step_dir / "cad"
        try:
            result = asyncio.run(run_recipe(
                target, params["commands"], timeout=ctx.timeout_s,
                expected_volume_mm3=params.get("expected_volume_mm3"),
                expected_bodies=params.get("expected_bodies"), visualize=bool(params.get("visualize", False)),
            ))
        except Exception as exc:
            raise ActionFailed(f"SolidCraft CAD failed: {exc}") from exc
        paths = {kind: target / meta["path"] for kind, meta in result["artifacts"].items()}
        evidence = target / "evidence.json"
        return ActionResult(
            outputs={**result, **{kind: str(path) for kind, path in paths.items()},
                     "evidence": str(evidence)},
            artifacts=[*paths.values(), evidence],
            checks=[Check("CAD has a positive volume and closed measured bodies", True,
                          source="SolidCraft measure"),
                    Check("CAD volume has an independent reference",
                          result["geometry_check"] == "reference_matched",
                          source="SolidCraft measure vs caller reference")],
            evidence=[Evidence(ctx.rel(paths["png"]), "render", "SolidCraft model render")]
            if "png" in paths else [],
            actions=["Ran the isolated SolidCraft MCP CAD recipe"],
        )

    def do_mesh(self, params: dict[str, Any], ctx: StepContext) -> ActionResult:
        from ..record import Check

        target = ctx.step_dir / "mesh"
        try:
            result = mesh_recipe(_path(params["evidence"], ctx), target, h_m=float(params["h_m"]),
                                 volume_rtol=float(params.get("volume_rtol", 0.02)),
                                 max_elements=int(params.get("max_elements", 200_000)))
        except Exception as exc:
            raise ActionFailed(f"SolidCraft mesh failed: {exc}") from exc
        paths = {kind: target / meta["path"] for kind, meta in result["artifacts"].items()}
        return ActionResult(
            outputs={**result, **{kind: str(path) for kind, path in paths.items()},
                     "evidence": str(target / "mesh_evidence.json")},
            artifacts=[*paths.values(), target / "mesh_evidence.json"],
            checks=[Check(name, passed, source="PINNeAPPle CAD mesh handoff")
                    for name, passed in result["checks"].items()],
            actions=["Converted STEP millimetres to SI, meshed with PINNeAPPle, checked volume and quality"],
        )


    def do_openfoam_geometry(self, params: dict[str, Any], ctx: StepContext) -> ActionResult:
        """Translate audited STEP into the existing patch-resolved OpenFOAM CAD contract."""
        from pinneapple_simulation.pipelines.freecad_openfoam.steps import cad_step

        from .pipeline import pipeline_call

        evidence, step = _verified_step(_path(params["evidence"], ctx))
        if not params.get("patches"):
            raise ActionFailed("Explicit patch rules are required for OpenFOAM")
        values = {"step": str(step), "expected_volume_mm3": evidence["expected_volume_mm3"],
                  "backend": "freecad", "patches": params["patches"],
                  "flow": params.get("flow", "internal"),
                  "tolerance_mm": float(params.get("tolerance_mm", 0.05))}
        result = pipeline_call(cad_step, values, ctx)
        if not all(check.passed for check in result.checks):
            raise ActionFailed("Independent STEP or surface/patch validation failed")
        return result

register(SolidCraftAdapter())
