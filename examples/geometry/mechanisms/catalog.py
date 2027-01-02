"""List and load the six visual studies from this directory."""
from pathlib import Path

import trimesh

MODELS = ("Gen1", "Gen2", "Gen3", "Raptor1", "Raptor2", "Raptor3")


def load_model(name: str, *, cutaway: bool = False) -> trimesh.Scene:
    if name not in MODELS:
        raise ValueError(name)
    suffix = "_corte.glb" if cutaway else ".glb"
    return trimesh.load_scene(Path(__file__).with_name(name + suffix))


if __name__ == "__main__":
    import numpy as np
    for name in MODELS:
        for cut in (False, True):
            scene = load_model(name, cutaway=cut)
            assert all(np.isfinite(m.vertices).all() for m in scene.geometry.values())
            x, y, z = scene.extents
            assert x < .85 and 1.7 < y < 1.82 and z < (.35 if name.startswith("Gen") else .85)
            if cut:
                assert any(k.startswith("Exterior") for k in scene.geometry)
                assert any(k.startswith(("Atuador", "Rotor")) for k in scene.geometry)
            print(name, cut, len(scene.geometry))
