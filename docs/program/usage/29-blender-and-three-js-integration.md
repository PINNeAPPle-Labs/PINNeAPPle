# 29 — Blender and Three.js integration

Two ways out of the library into a viewer: a self-contained Three.js page for a mesh and its fields, and a numbered
`.ply` sequence Blender imports natively as an animation. Both sides are checked by reopening the artifact — the
page in headless Chromium with the screenshot measured, the GLB by parsing its container and the extent each
accessor declares — so "it exported" is never the claim. The Three.js half is
`pinneapple_tools.visualization.studio` behind `pp.visualize.verify`/`verify_in_browser`; the Blender half is
`pinneapple_blender`.

## Template

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_tools.visualization.studio.scene import Scene, Surface, read_gltf
from pinneapple_tools.visualization.studio.web import web_viewer

n = 12
x, y = np.linspace(0.0, 2.0, n), np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x, y, indexing="ij")
vertices = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
faces = []
for i in range(n - 1):                                  # a triangulated plate on [0, 2] x [0, 1]
    for j in range(n - 1):
        a = i * n + j
        b, c, d = a + 1, a + n, a + n + 1
        faces += [[a, b, d], [a, d, c]]
field = np.cos(2.5 * X.ravel()) * Y.ravel()

scene = Scene([Surface("plate", vertices, np.asarray(faces, dtype=np.int64), "copper",
                       fields={"pressure": field})])
folder = Path(tempfile.mkdtemp())

page = web_viewer(scene, str(folder), single_file=True, filename="view.html")   # one file, three.js inlined
print(pp.visualize.verify(page, expect={"pressure": "pressure"}).facts["has_three"])

glb = folder / "plate.glb"
glb.write_bytes(scene.to_glb())
check = pp.visualize.verify(glb)
print(check.ok, check.facts["n_vertices"], [sorted(span) for span in check.facts["extent"]])
print([surface.name for surface in read_gltf(str(glb))])       # the library reads its own export back
```

**What to expect.** `True` for the page (three.js and the `pressure` payload are in it), then `True 144
[[0.0, 1.0, 2.0]]` — the file's vertex count is the plate's and its three spans are the plate's 2 x 1 x 0, which is
what a degenerate export would fail — and `['plate']` from reading the GLB back.

Opening the page in a browser is the check that the rest of this rests on. It needs `playwright` and its bundled
Chromium; without them `verify_in_browser` reports the missing piece and does not pass:

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_tools.visualization.studio.scene import Scene, Surface
from pinneapple_tools.visualization.studio.web import web_viewer

n = 12
x, y = np.linspace(0.0, 2.0, n), np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x, y, indexing="ij")
vertices = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
faces = []
for i in range(n - 1):
    for j in range(n - 1):
        a = i * n + j
        b, c, d = a + 1, a + n, a + n + 1
        faces += [[a, b, d], [a, d, c]]

folder = Path(tempfile.mkdtemp())
scene = Scene([Surface("plate", vertices, np.asarray(faces, dtype=np.int64), "copper",
                       fields={"pressure": np.cos(2.5 * X.ravel()) * Y.ravel()})])
page = web_viewer(scene, str(folder), single_file=True, filename="view.html")

check = pp.visualize.verify_in_browser(page, out_png=folder / "browser.png", size=(800, 600))
print(check.ok, check.facts.get("canvas"), check.facts.get("screenshot_colors", 0) > 8, check.problems)
```

**What to expect.** `True [800, 600] True []` — the page loaded from `file://`, no JavaScript error was raised,
`window.studio` became truthy, the canvas is 800x600 and the screenshot holds more than eight distinct colours, so
a blank canvas would fail here instead of passing. On a machine without playwright the same call returns
`ok=False` with `playwright is not available` in `problems`.

The Blender side writes numbered `.ply` frames with nothing but numpy; building the `.blend` scene is the step that
needs a local Blender:

```python
import shutil
import tempfile
from pathlib import Path

import numpy as np

import pinneapple_blender

folder = Path(tempfile.mkdtemp())
n = 20
x, y = np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x, y, indexing="ij")
points = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
frames = pinneapple_blender.export_trajectory(
    points, [np.sin(3.0 * X.ravel()) * np.cos(2.0 * Y.ravel() + 0.5 * t) for t in range(3)],
    str(folder), field_name="u")

header = Path(frames[0]).read_text().splitlines()[:2]
print(len(frames), Path(frames[0]).name, Path(frames[-1]).name, header)
print("u" in Path(frames[0]).read_text()[:300])

if shutil.which("blender"):                        # the second half of the bridge: a real Blender, headless
    blend = Path(pinneapple_blender.build_scene(str(folder), output_blend=str(folder / "scene.blend")))
    print(blend.name, blend.stat().st_size > 10_000)
else:
    print("blender is not on PATH here: build_scene() is the step this machine cannot run")
```

**What to expect.** `3 frame_0000.ply frame_0002.ply ['ply', 'format ascii 1.0']` and `True` (`u` is a declared
vertex property, so the field survives into Blender's geometry nodes rather than being baked into colour alone),
then, Blender 5.2 being on `PATH` here, `scene.blend True` — a real `.blend` of the imported sequence. On a machine
without Blender the same call raises `FileNotFoundError` naming the executable, and the branch above prints
`blender is not on PATH here: build_scene() is the step this machine cannot run`.

## The third viewer: a Unity project

Blender and the browser both open a file. Unity opens a *project*, so the exporter writes one: an `Assets/` tree with
the mesh, the numbers and a menu item, the package manifest that lets Unity read a `.glb`, and the project version it
was written for.

```python
import tempfile
from pathlib import Path

import numpy as np

from pinneapple_tools.visualization.studio import Scene, export_unity

grid = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
scene = Scene.from_arrays(grid, np.array([[0, 1, 2], [0, 2, 3]]), name="plate")
scene.surfaces[0].fields["PRESSURE"] = np.array([0.0, 250.0, 500.0, 750.0])
scene.labels["PRESSURE"] = "wall pressure (Pa)"

folder = Path(tempfile.mkdtemp()) / "unity"
export_unity(scene, str(folder), field="PRESSURE")
for path in sorted(folder.rglob("*")):
    if path.is_file():
        print(path.relative_to(folder))
```

**What to expect.**

```
Assets/PINNeAPPle/Editor/PINNeAPPleImporter.cs
Assets/PINNeAPPle/PINNeAPPleField.shader
Assets/PINNeAPPle/field.json
Assets/PINNeAPPle/geometry.glb
Assets/PINNeAPPle/manifest.json
Packages/manifest.json
ProjectSettings/ProjectVersion.txt
README.md
```

Open the folder with *Open Project* and pick `PINNeAPPle/Import field scene`: the mesh arrives, `field.json` paints
the vertex colours through the same colormap the report and the Blender render use, the material is created beside the
assets and the scene view frames the result.

The `.cs` is **not run** by this repository's tests, and on this machine it cannot be: the editor is installed
(Unity 6000.0.85f2 and 6000.6.8f1 under `/Applications/Unity/Hub/Editor`) but not activated, and a batch run stops
with `No valid Unity Editor license found. Please activate your license.` What the suite does check, in
`tests/test_unity_csharp_compiles.py`, is that the exporter writes a C# file Roslyn accepts: it compiles the generated
`PINNeAPPleImporter.cs` against `tests/data/unity/UnityStubs.cs`, stand-ins written from the importer's own call
sites. That catches what a generator actually gets wrong — a brace that lost its doubling in the template, a name
that drifted from the payload, an argument list that no longer lines up. It does not prove the Unity API matches, and
it does not prove the import runs. `tests/test_studio_unity.py` covers the export half on its own.

## Where it lives

- `pinneapple_tools/visualization/studio/web.py` — `web_viewer(..., single_file=True)`, the one-page Three.js
  viewer.
- `pinneapple_tools/visualization/studio/scene.py` — `Scene`, `Surface`, `to_glb`, `read_gltf`.
- `pinneapple_tools/visualization/artifacts.py` — `verify_in_browser` (playwright + Chromium), `verify` for `.glb`,
  `.gltf` and `.mp4` (ffprobe).
- `pinneapple_blender/export.py` — `write_ply`, `export_scene`, `export_trajectory` (pure Python + numpy);
  `pinneapple_blender/render.py` — `build_scene`, the subprocess bridge to a local Blender.
- Tests: `tests/test_browser_field_view.py` (5, including the browser run with no skip where Chromium is present),
  `tests/test_visualization_artifacts.py` for the GLB and MP4 checks.
