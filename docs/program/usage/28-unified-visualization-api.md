# 28 — Unified visualization API

One call for a field: `render_field` takes scalar, vector or tensor data on a 1-D, 2-D or 3-D domain, writes the
picture and the VTU of the same numbers, and can do it for a trajectory. Beside it, `verify` reopens the artifact
and measures whether it holds the data — a blank PNG, a VTU with the wrong arrays or a one-frame MP4 open fine and
are reported as failures. The namespace is `pp.visualize` (`pinneapple.visualize`), a door onto
`pinneapple_tools.visualization`.

## Template

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp

folder = Path(tempfile.mkdtemp())


def plate(points):                       # a two-component field on [0, 1]^2
    return np.column_stack([np.cos(2.5 * points[:, 0]) * points[:, 1], np.sin(points[:, 1])])


written = pp.visualize.render_field(plate, {"x": (0.0, 1.0), "y": (0.0, 1.0)},
                                    out=folder / "plate", field_names=("u", "v"))
print(written["kind"], written["n_points"])       # the width of the data decides: 2 columns is a vector
print({name: [round(bound, 3) for bound in span] for name, span in written["range"].items()})

mesh = pp.visualize.verify(folder / "plate.vtu")
print(mesh.ok, mesh.facts["n_points"], mesh.facts["arrays"])
picture = pp.visualize.verify(folder / "plate.png")
print(picture.ok, picture.facts["n_colors"] > 8, picture.facts["std"] > 1.0)
```

**What to expect.** `vector 4096` and the ranges `{'u': [-0.801, 1.0], 'v': [0.0, 0.841]}` — `kind="auto"` read
the width of the data, and an explicit `kind=` would override it — then `True 4096 ['u', 'v']`, because the VTU
carries both components on every point and not only the magnitude that was drawn, and `True True True` for the PNG:
it holds thousands of distinct colours, so it is a field and not a canvas.

A trajectory is every instant written, then joined into a clip:

```python
import shutil
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp

folder = Path(tempfile.mkdtemp())


def wave(t):
    return lambda points: np.column_stack([np.cos(2.5 * points[:, 0] - t) * points[:, 1]])


written = pp.visualize.render_field(
    None, {"x": (0.0, 1.0), "y": (0.0, 1.0)}, out=folder / "wave", n=1024,
    trajectory=[wave(t) for t in (0.0, 0.5, 1.0)], times=(0.0, 0.5, 1.0), fps=6)
print(len(written["frames"]), sorted(written))
print(pp.visualize.verify(written["gif"]).facts["frames"])
if shutil.which("ffmpeg"):
    print(pp.visualize.verify(written["mp4"]).facts["codec"], pp.visualize.verify(written["mp4"]).facts["frames"] > 1)
else:
    print("ffmpeg is not on PATH here, so no MP4 is written and none is claimed")
```

**What to expect.** `3 ['frames', 'gif', 'kind', 'mp4', 'vtu']`, then the GIF's frame count `3`, then `h264 True`.
The MP4 is reported only because `ffmpeg` is on `PATH`; without it the same call writes the frames and the GIF and
says nothing about an MP4 it did not produce.

One caveat, measured while writing this: `title=` on `render_field`/`write_vtu` writes the `<FieldData>` block
inside `<Piece>` instead of under `<UnstructuredGrid>`, and `meshio` — which `verify` reads a VTU with — refuses that
file (it exits rather than returning a check). Leave `title` unset, as both templates do, until the writer is fixed;
everything else about the VTU, including every field on every point, is written correctly.

## Where it lives

- `pinneapple_tools/visualization/fields.py` — `render_field`, `write_vtu`, the 1-D/2-D/3-D handling and
  `_field_kind` (the width-to-kind rule).
- `pinneapple_tools/visualization/artifacts.py` — `verify` (PNG, GIF, MP4, VTU, GLB, glTF, HTML, JSON) and
  `verify_in_browser`; `ArtifactCheck.describe()` is the verdict in one line.
- `pinneapple/visualize.py` — the `pp.visualize` namespace; `pp.viz.field_view` remains the higher-level door for a
  mesh and its named fields.
- Tests: `tests/test_visualization_artifacts.py` (14), including the cases that prove the checks fail on a blank
  PNG, a degenerate GLB and a VTU that does not hold what was written.
