# Humanoids and engines | Visual geometry catalog

![Six cutaway studies](Mecanismos.jpg)

Each of Gen1, Gen2, Gen3, Raptor1, Raptor2 and Raptor3 has an exterior GLB and an open-front GLB. These are illustrative reconstructions from a single view. Internal assemblies are conjectural. The three engines share one illustrative core. Heights are normalized for display. Open surfaces and intersecting meshes make these unsuitable for simulation or manufacturing.

From this directory with trimesh 5.2.6 and NumPy installed, run `python catalog.py` to check all twelve files.

```python
from catalog import load_model
scene = load_model("Gen2", cutaway=True)
scene.show()  # requires a trimesh viewer backend
```

To regenerate in a scratch directory, copy the Python files there. Install the PINNeAPPle source tree, scipy and shapely. Run `python modelos.py` for exteriors and `python internos.py` for cutaways. Run `blender -b -P montar.py` in Blender 4.3.2 to create the layered scene. Toggle Exterior in the Outliner. Generation overwrites matching filenames.
