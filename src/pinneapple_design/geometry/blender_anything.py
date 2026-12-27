"""Import TiElixir/blender-anything solves without requiring Blender."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .core.mesh import MeshData


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite data with shape {shape}")
    return a


@dataclass
class Reconstruction:
    """Coordinates and component standard errors in original scene units."""

    names: tuple[str, ...]
    xyz: np.ndarray
    stderr: np.ndarray
    solution: dict
    report: str | None = None

    def room_mesh(self, *, meters_per_unit: float) -> MeshData:
        """Extrude a strictly convex CCW room into a closed metric shell."""
        room = self.solution.get("room")
        if not room:
            raise ValueError("This solve has no room footprint")
        scale = float(_array(meters_per_unit, ()))
        height = float(_array(room["height"], ()))
        n = len(room["corners"])
        xy = _array(room["corners"], (n, 2))
        if n < 3 or scale <= 0 or height <= 0:
            raise ValueError("Need three corners, positive height and confirmed scale")
        # All other corners must lie strictly left of each directed edge.
        faces = []
        for i in range(n):
            j = (i + 1) % n
            dx, dy = xy[j] - xy[i]
            x, y = (xy - xy[i]).T
            if np.any(np.delete(dx * y - dy * x, [i, j]) <= 0):
                raise ValueError("Expected a strictly convex counterclockwise room")
            faces.extend([(i, j, j + n), (i, j + n, i + n)])
        for i in range(1, n - 1):
            faces.extend([(0, i + 1, i), (n, n + i, n + i + 1)])
        base = np.column_stack((xy, np.zeros(n)))
        vertices = np.vstack((base, base + [0, 0, height])) * scale
        return MeshData(vertices=vertices, faces=np.asarray(faces))


def load_scene(path: str | Path) -> Reconstruction:
    """Read solve_scene.py output, preserving camera and plane metadata."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("points"), dict) or not data["points"]:
        raise ValueError("Expected solved JSON with named 3D points")
    names = tuple(data["points"])
    errors = data.get("stderr")
    if not isinstance(errors, dict) or errors.keys() != data["points"].keys():
        raise ValueError("Expected standard errors for every solved point")
    shape = (len(names), 3)
    xyz = _array(list(data["points"].values()), shape)
    stderr = _array([errors[name] for name in names], shape)
    if np.any(stderr < 0):
        raise ValueError("Negative standard error")
    return Reconstruction(names, xyz, stderr, data)


def solve_scene(config: str | Path, *, checkout: str | Path, timeout: float = 600) -> Reconstruction:
    """Run a trusted local checkout on an annotated scene and retain its diagnostics."""
    script = Path(checkout).resolve() / "skills/blender-anything/scripts/solve_scene.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    with TemporaryDirectory() as folder:
        output = Path(folder) / "solution.json"
        process = subprocess.run(
            [sys.executable, str(script), str(Path(config).resolve()), str(output)],
            check=True, stdout=subprocess.PIPE, text=True, timeout=timeout,
        )
        scene = load_scene(output)
        scene.report = process.stdout
        return scene
