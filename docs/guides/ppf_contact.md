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

## Run a contact case

Use a configured PPF Python environment with its native solver and NVIDIA GPU. Install this PINNeAPPle checkout there and make the PPF repository root importable. Record the PPF revision with each experiment. From the PINNeAPPle checkout run the following with DATASET_LICENSE set to the licence you chose for your outputs.

```bash
python scripts/ppf_drape.py results/drape --license "$DATASET_LICENSE"
```

The script runs a sheet pinned at two corners above a fixed triangulated sphere for 50 frames. It reads six snapshots using the per-object solver indices from PPF's internal frontend._session_.kept_vertex_order. Upstream API changes may require updating this helper. Use the single-frame reader with verified explicit indices for other versions.

For an existing built session use the same reference mesh as above.

```python
from pinneapple_data.schema.ppf_run import run_ppf_series

index = run_ppf_series(
    session, reference, [1, 5, 10], "results/sheet", object_name="sheet",
    length_unit="m", license=dataset_license, inputs=source_files, execute=False,
)
```

Use execute=True only for a new, idle session. The call blocks until the upstream solver returns. A failed export leaves upstream solver outputs intact. Retry export with execute=False after completion. Each output directory must be new.

Read series.json for ordered bundle paths, digests and maximum displacement. vertex_ids.npy records the mapping. The drape case also reports maximum pin drift and minimum nodal gap in metres. Negative gap means a node lies inside the ideal sphere. Account for faceting and contact thickness before interpreting this value. A positive gap cannot exclude face intersections. Check drift against a declared numerical tolerance and repeat at finer resolution before drawing physical conclusions. No experimental comparison is included.
