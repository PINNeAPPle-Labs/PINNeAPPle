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

## Evidence audit (pilot for #4244)

Run `python audit.py > audit.json` and `python -m unittest test_audit` here.
The report fingerprints each GLB and compares multisets of internal instances
after applying scene transforms. Exact identity requires the same vertex and
triangle order. It ignores materials and cannot establish design equivalence.
Open surfaces are expected in the cuts. Individual closed parts can overlap.
These checks do not cover collision, scale, joint motion or physical accuracy.

The humanoid cuts include illustrative wrist axes, thumb links and segmented
fingers. Gen2 and Gen3 add illustrative tactile and plantar elements.
The assemblies are static. No independent dimensional measurements or calibrated
camera views are included. All assets remain L0, concept only.
