"""Qualification recipes based on the upstream MCP example (not native validated)."""
from __future__ import annotations


def reference_recipe(case: str) -> list[dict]:
    """Built-in box, extrusion and through-hole recipe; additional schemas are release-specific."""
    if case == "box":
        return [{"command": "solid.box", "params": {"length": 10, "width": 5, "height": 2}}]
    if case not in ("extrusion", "boolean_cut"):
        raise ValueError(f"Provide a SolidCraft release-specific recipe for {case}")
    commands = [
        {"command": "sketch.create", "params": {"plane": "XY"}},
        {"command": "sketch.rectangle.two_point", "params": {"p0": [0, 0], "p1": [10, 5]}},
        {"command": "sketch.finish", "params": {}},
        {"command": "solid.extrude", "params": {"distance": 2}},
    ]
    if case == "boolean_cut":
        commands.extend([
            {"command": "sketch.create", "params": {"plane": "XY"}},
            {"command": "sketch.circle.center", "params": {"center": [5, 2.5], "radius": 1}},
            {"command": "solid.extrude", "params": {"distance": 2, "operation": "cut"}},
        ])
    return commands
