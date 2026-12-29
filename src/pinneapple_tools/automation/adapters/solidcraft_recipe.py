"""Execute explicit CAD recipes in isolated SolidCraft MCP sessions."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path


async def run_recipe(output: Path, commands: list[dict], *,
                     executable: str = "solidcraft-cli", timeout: float = 180) -> dict:
    """Run trusted engine commands and export native CAD and STEP.

    Command schemas are release-specific; use upstream describe_command before
    constructing recipes. This is not a sandbox for untrusted command input.
    """
    if not commands or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Nonempty recipe and positive finite timeout required")
    for item in commands:
        if not isinstance(item.get("command"), str) or not isinstance(item.get("params"), dict):
            raise ValueError("Each command requires a name and parameter dictionary")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    native, step = output / "design.sc", output / "design.step"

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

                await call("new_design", {"name": "PINNeAPPle recipe"})
                for item in commands:
                    await call("execute", item)
                measured = await call("measure", {})
                measurements = json.loads(measured.content[0].text)
                await call("save", {"path": str(native)})
                await call("export", {"path": str(step)})
                if any(not p.is_file() or p.stat().st_size == 0 for p in (native, step)):
                    raise RuntimeError("Missing CAD artifacts")
                evidence = {"backend": "solidcraft", "version": info.server_info.version,
                            "commands": commands, "measurements": measurements,
                            "native": native.name, "step": step.name}
                (output / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
                return evidence

    return await asyncio.wait_for(run(), timeout=timeout)
