`docs/MODELS_AND_DATASETS.md` carries a figure for every model and dataset that has something to draw, and the page
is rendered in ChordIQ's palette (`chordiq.net`): black ground, `#e07291` accent, the logo on the cover.

`scripts/zoo/figures.py` generates them from the artifacts, never from a mock-up: a design-space model predicts the
held-out design the release ships and draws it beside the reference it is scored against; a tabular surrogate gets its
parity plot on the stored split; a dataset is drawn in the plane it lives in. The 3-D ones are drawn in 3-D, and where
the geometry is real the surface goes through the library's own photoreal path -- `pp.viz` over Blender Cycles, the
same renderer as the Studio's views. The Ahmed body is rendered from the wall patch of the decomposed run (its own
`polyMesh`, merged over the four processors, coloured by the velocity magnitude of the owner cell), and the
design-space Ahmed body from the held-out design's skin. The CRM corpus ships 2 048 surface points per design, which
is too few to reconstruct a skin without inventing one, so that body stays the point cloud it is and the caption says
so.

Cells-per-face/per-point fields are mapped onto the reconstructed skin by nearest neighbour before rendering, and a
machine without Blender falls back to a matplotlib drawing of the same data instead of failing the build.
