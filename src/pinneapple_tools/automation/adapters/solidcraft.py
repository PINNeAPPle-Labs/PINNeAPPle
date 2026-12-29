"""Optional SolidCraft CAD backend using the documented headless MCP API."""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from .solidcraft_recipe import run_recipe


def available() -> bool:
    return shutil.which("solidcraft-cli") is not None


async def generate_box(
    output: Path, length: float, width: float, height: float,
    *, executable: str = "solidcraft-cli", timeout: float = 120,
) -> dict:
    """Create a fresh parametric box (mm), save native CAD and STEP, measure volume."""
    dimensions = (length, width, height)
    if any(not math.isfinite(x) or x <= 0 for x in dimensions):
        raise ValueError("Dimensions must be finite and positive")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be finite and positive")
    output = Path(output).resolve()
    result = await run_recipe(
        output, [{"command": "solid.box", "params": dict(zip(("length", "width", "height"), dimensions, strict=True))}],
        executable=executable, timeout=timeout, expected_volume_mm3=length * width * height,
        expected_bodies=1, stem="box")
    return {**result, "native": str(output / result["native"]), "step": str(output / result["step"])}
