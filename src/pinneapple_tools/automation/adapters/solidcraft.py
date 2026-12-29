"""Optional SolidCraft CAD backend using the documented headless MCP API."""
from __future__ import annotations

import asyncio
import json
import math
import shutil
from pathlib import Path


def available() -> bool:
    return shutil.which("solidcraft-cli") is not None


async def generate_box(
    output: Path, length: float, width: float, height: float,
    *, executable: str = "solidcraft-cli", timeout: float = 120,
) -> dict:
    """Create a fresh parametric box (mm), save native CAD and STEP, measure volume.

    Output must be a new directory. No desktop session is accessed.
    Requires the optional PINNeAPPle MCP extra and a SolidCraft installation.
    """
    dimensions = (length, width, height)
    if any(not math.isfinite(x) or x <= 0 for x in dimensions):
        raise ValueError("Dimensions must be finite and positive")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be finite and positive")
    if shutil.which(executable) is None:
        raise RuntimeError("SolidCraft CLI is not installed")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    native, step = output / "box.sc", output / "box.step"

    async def run():
        server = StdioServerParameters(
            command=executable,
            args=["mcp", "--headless", "--allow-path", str(output),
                  "--require-allow-path"],
        )
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                info = await session.initialize()

                async def call(name, arguments):
                    result = await session.call_tool(name, arguments)
                    if result.is_error:
                        raise RuntimeError(f"SolidCraft {name}: {result.content}")
                    return result

                await call("new_design", {"name": "PINNeAPPle box"})
                await call("execute", {"command": "solid.box", "params": {
                    "length": length, "width": width, "height": height}})
                measured = await call("measure", {})
                volume = float(json.loads(measured.content[0].text)["total"]["volume_mm3"])
                expected = length * width * height
                if not math.isclose(volume, expected, rel_tol=1e-6, abs_tol=1e-9):
                    raise RuntimeError("CAD volume does not match analytic reference")
                await call("save", {"path": str(native)})
                await call("export", {"path": str(step)})
                if any(not p.is_file() or p.stat().st_size == 0 for p in (native, step)):
                    raise RuntimeError("SolidCraft did not produce both CAD artifacts")
                return {"backend": "solidcraft", "version": info.server_info.version,
                        "volume_mm3": volume, "expected_volume_mm3": expected,
                        "native": str(native), "step": str(step)}

    return await asyncio.wait_for(run(), timeout=timeout)
