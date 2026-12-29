"""Execute and qualify trusted CAD recipes in isolated SolidCraft MCP sessions."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_measurements(measurements: dict, *, expected_volume_mm3: float | None = None,
                          expected_bodies: int | None = None, volume_rtol: float = 1e-6) -> dict:
    """Reject incomplete/open/non-finite CAD before it reaches CAE.

    A volume match is a geometry check, not physical or assembly validation.
    """
    if not math.isfinite(volume_rtol) or not 0 < volume_rtol <= 0.05:
        raise ValueError("volume_rtol must be in (0, 0.05]")
    if expected_volume_mm3 is not None and (
        not math.isfinite(expected_volume_mm3) or expected_volume_mm3 <= 0
    ):
        raise ValueError("expected volume must be finite and positive")
    if expected_bodies is not None and (type(expected_bodies) is not int or expected_bodies < 1):
        raise ValueError("expected_bodies must be a positive integer")
    total = measurements["total"]
    count = measurements["body_count"]
    volume = float(total["volume_mm3"])
    bodies = measurements["bodies"]
    if (type(count) is not int or count < 1 or len(bodies) != count
            or measurements.get("truncated") or measurements.get("unmeasured_bodies")
            or measurements.get("warnings") or total.get("open_bodies_skipped", 0)
            or any(body.get("closed") is not True or body.get("error") for body in bodies)
            or not math.isfinite(volume) or volume <= 0):
        raise RuntimeError("CAD measurement is incomplete, invalid or contains open bodies")
    if expected_bodies is not None and count != expected_bodies:
        raise RuntimeError(f"Expected {expected_bodies} closed bodies, measured {count}")
    if expected_volume_mm3 is not None and not math.isclose(
        volume, expected_volume_mm3, rel_tol=volume_rtol
    ):
        raise RuntimeError("CAD volume does not match the analytic reference")
    return {"volume_mm3": volume, "body_count": count, "expected_volume_mm3": expected_volume_mm3,
            "expected_bodies": expected_bodies, "volume_rtol": volume_rtol,
            "geometry_check": "reference_matched" if expected_volume_mm3 is not None else "measurement_only"}


async def run_recipe(output: Path, commands: list[dict], *,
                     executable: str = "solidcraft-cli", timeout: float = 180,
                     expected_volume_mm3: float | None = None, expected_bodies: int | None = None,
                     volume_rtol: float = 1e-6, visualize: bool = False, stem: str = "design") -> dict:
    """Run trusted commands, verify measurements, export SC/STEP and optionally GLB/PNG.

    Command schemas are release-specific; consult describe_command before
    constructing recipes. This is not a sandbox for untrusted command input.
    The caller must supply a new directory. No desktop design is opened.
    """
    if not commands or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Nonempty recipe and positive finite timeout required")
    if stem not in ("design", "box"):
        raise ValueError("Unsupported output stem")
    for item in commands:
        if (not isinstance(item, dict) or not isinstance(item.get("command"), str)
                or not item["command"].strip() or not isinstance(item.get("params"), dict)):
            raise ValueError("Each command requires a name and parameter dictionary")
    # Check JSON serializability and reject NaN/Infinity before contacting the engine.
    json.dumps(commands, allow_nan=False)
    if shutil.which(executable) is None:
        raise RuntimeError(f"SolidCraft CLI not installed: {executable}")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    native, step = output / f"{stem}.sc", output / f"{stem}.step"

    async def run():
        server = StdioServerParameters(command=executable, args=[
            "mcp", "--headless", "--allow-path", str(output), "--require-allow-path"])
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                info = await session.initialize()

                async def call(name, arguments):
                    result = await session.call_tool(name, arguments)
                    if result.is_error:
                        raise RuntimeError(f"SolidCraft {name}: {result.content}")
                    return result

                def payload(result):
                    for block in result.content:
                        if getattr(block, "type", None) == "text":
                            try:
                                value = json.loads(block.text)
                            except (TypeError, ValueError):
                                continue
                            if isinstance(value, dict):
                                return value
                    raise RuntimeError("SolidCraft returned no JSON object")

                await call("new_design", {"name": "PINNeAPPle recipe"})
                batch = payload(await call("batch", {"commands": commands, "rollback": True}))
                if batch.get("ok") is not True or batch.get("completed") != len(commands):
                    raise RuntimeError(f"SolidCraft batch incomplete: {batch}")
                measured = payload(await call("measure", {}))
                qualification = validate_measurements(
                    measured, expected_volume_mm3=expected_volume_mm3, expected_bodies=expected_bodies,
                    volume_rtol=volume_rtol)
                await call("save", {"path": str(native)})
                await call("export", {"path": str(step), "format": "step"})
                artifacts = {"native": native, "step": step}
                render_info = None
                if visualize:
                    glb, png = output / "design.glb", output / "design.png"
                    await call("export", {"path": str(glb), "format": "glb", "quality": "fine"})
                    screenshot = await call("screenshot", {"path": str(png), "view": "iso", "source": "model",
                                                           "width": 1200, "height": 900,
                                                           "grid": False, "axes": False})
                    render_info = payload(screenshot)
                    artifacts.update(glb=glb, png=png)
                    if glb.read_bytes()[:4] != b"glTF" or png.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
                        raise RuntimeError("Invalid SolidCraft visual artifact")
                if any(not p.is_file() or p.stat().st_size == 0 for p in artifacts.values()):
                    raise RuntimeError("Missing CAD artifacts")
                evidence = {"backend": "solidcraft", "version": info.server_info.version,
                            "commands": commands, "measurements": measured, **qualification,
                            "native": native.name, "step": step.name, "render": render_info,
                            "artifacts": {k: {"path": p.name, "sha256": sha256(p)}
                                          for k, p in artifacts.items()}}
                (output / "evidence.json").write_text(
                    json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
                return evidence

    return await asyncio.wait_for(run(), timeout=timeout)
