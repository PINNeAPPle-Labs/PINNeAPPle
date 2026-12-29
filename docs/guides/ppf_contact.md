# ZOZO PPF contact results

Use the [external solver](https://github.com/st-tech/ppf-contact-solver) for a fixed-topology contact simulation. In its Python environment, install PINNeAPPle and read a completed frame using the [session getter](https://github.com/st-tech/ppf-contact-solver/blob/main/frontend/_session_inspect_.py). No Blender add-on or PPF dependency is imported by PINNeAPPle.

For a single triangular sheet, let V be its undeformed world coordinates in metres, F its zero-based triangle indices, and ids the session vertex indices in sheet node order. Obtain the mapping from scene assembly. Only use np.arange(len(V)) if the solver kept that exact order. A permutation with valid indices cannot be detected automatically.

```python
from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.schema import run_gates
from pinneapple_data.schema.ppf import bundle_from_ppf

reference = Mesh(points=V, blocks=[CellBlock("triangle", F)])
bundle = bundle_from_ppf(
    session.get, 7, reference, vertex_ids=ids, length_unit="m",
    license=dataset_license, inputs=source_files,
)
print(run_gates(bundle, gates=["integrity", "units"]))
bundle.save("sheet/frame_0007")
```

Supply the dataset licence separately from the solver licence. For traceability include paths to the reference mesh, index map, run configuration with solver revision and raw frame in source_files. Repeat per saved frame and keep trajectories together when splitting training and evaluation data.

The output keeps reference nodes and line, triangle or tetra cells and adds nodal DISP (current minus reference, xyz). Existing fields, sets and boundary tags are omitted. Coordinates must already share a basis and scale (m, cm or mm). Frame numbers are indices, not physical times. These checks do not establish nonpenetration, forces, energy balance or physical accuracy.
