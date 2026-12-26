"""Run python examples/visualization/offline_flange.py with trimesh, Pillow and Blender.

Inspect the same procedural pipe flange in Cycles, a GLB and an offline WebGL
dashboard. Dimensions in metres.
Tested with Blender 4.3.2 and trimesh 5.2.6. Open _out/flange/index.html
and select Live 3D to orbit. The rendered tab works without WebGL. No external meshes or textures are required.
"""
from pathlib import Path

import numpy as np
import trimesh

from pinneapple_tools.visualization.dashboard import Dashboard
from pinneapple_tools.visualization.dashboard.html import scene3d_payload
from pinneapple_tools.visualization.studio import Scene, render_headless


def main():
    out = Path(__file__).parent / "_out" / "flange"
    out.mkdir(parents=True, exist_ok=True)
    # Revolve a closed radial section to keep the bore open through the hub.
    section = [[0.05, 0], [0.118, 0], [0.12, 0.002], [0.12, 0.02],
               [0.118, 0.022], [0.078, 0.022], [0.061, 0.05],
               [0.061, 0.075], [0.05, 0.075], [0.05, 0]]
    mesh = trimesh.creation.revolve(section, sections=96)
    scene = Scene.from_arrays(mesh.vertices, mesh.faces, name="Flange", material="steel", axes="z_up")
    scene.save(str(out / "flange.glb"))
    frames = []
    for index, sign in enumerate((1, -1)):
        frame = out / f"view-{index}.png"
        render_headless(scene, str(frame), size=(960, 540), samples=32, denoise=False, background="studio",
                        view=(-4.5 * sign, -4.5 * sign, 2.6), colorbar_on=False)
        frames.append(str(frame))
    part = (mesh.vertices, mesh.faces, [0.64, 0.69, 0.74])
    poses = (np.zeros((2, 3)), [[1, 0, 0, 0], [0, 0, 0, 1]])
    db = Dashboard("Pipe flange", [0, 1], frames, subtitle="Bore 100 mm · Outside diameter 240 mm")
    db.scene3d = scene3d_payload({"flange": [part]}, {"flange": poses}, studio=True)
    db.to_html(str(out / "index.html"))


if __name__ == "__main__":
    main()
