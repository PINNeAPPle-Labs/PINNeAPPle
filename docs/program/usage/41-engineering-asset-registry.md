# 41 — Engineering asset registry

`pinneapple_core.artifact` is one container (`.ppx`) for every object a study is made of — solution, model, geometry,
mesh, problem, dataset, twin, report — with a manifest, a sha256 per member, provenance and migrations; `artifact_index`
addresses those files by content instead of by filename. Reach for it when a result has to be found again, checked
against what it claims, and traced to what it was built from.

## Template

```python
import hashlib
import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_core.artifact import Artifact, IntegrityError, save
from pinneapple_core.artifact_index import dependencies, digest, graph, index, verify
from pinneapple_core.mesh import Mesh

root = Path(tempfile.mkdtemp())
points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
mesh = save(Artifact.from_mesh(Mesh(points, np.array([[0, 1, 2]])), title="tri"), root / "mesh.ppx")
solution = pp.solve(pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01 / np.pi), "analytic")
study = pp.Artifact.from_solution(solution, title="burgers", units={"u": "1"}, samples=5, seed=0)
save(study, root / "burgers.ppx")

entries = index(root)
print(len(entries) - 1, "by address,", len(entries["__unlinked__"]), "unlinked")
print(digest(mesh) == hashlib.sha256(mesh.read_bytes()).hexdigest())
print(dependencies(study))
print("edges:", graph(root), "| verified:", len(verify(root)["verified"]))

altered = root / "altered.ppx"                       # rewrite one member, keep the manifest exactly as it was
with zipfile.ZipFile(mesh) as source, zipfile.ZipFile(altered, "w") as target:
    for item in source.infolist():
        data = source.read(item.filename)
        if item.filename.endswith("points.npy"):
            buffer = io.BytesIO()
            np.save(buffer, np.load(io.BytesIO(data)) * 2.0)
            data = buffer.getvalue()
        target.writestr(item, data)
altered.replace(mesh)
try:
    pp.load(mesh)
except IntegrityError as exc:
    print("refused:", str(exc).split(";")[0])
print("verify now:", verify(root)["failures"][0]["error"].split(":")[0])
```

**What to expect.** `2 by address, 1 unlinked` — both `.ppx` files keyed by the sha256 of the file, and the one whose
manifest names no input reported as unlinked rather than guessed into an edge. `True` is `digest` being the sha256 of
the bytes. `dependencies(study)` reads the manifest's stated provenance, not a reconstruction:
`[{'kind': 'problem', 'id': 'burgers_1d_default', 'sha256': ''}]` — a `(kind, id, sha256)` triple. `edges: [] | verified: 2` — no edge, because a problem is not an artifact and an edge
from it would be invented, and both artifacts loaded and matched their manifests.

The last two lines are the property the whole registry rests on: the file cannot disagree with its own manifest.
`refused: the artifact does not match its own manifest: arrays/points.npy: sha256 088eef78… does not match the
manifest (8864167d…)`, and `verify` — which loads every artifact in a directory — reports the failure as
`IntegrityError` rather than letting a user find out downstream. The twin is stored as the ids of its parts, never a
second copy, so the dependency graph stays honest.

## Where it lives

- `pinneapple_core/artifact.py` — `Artifact`, `KINDS` (eight), `from_geometry`/`from_mesh`/`from_problem`/
  `from_dataset`/`from_solution`/`from_twin`/`from_report`, `save`, `load`, `IntegrityError`, `ArtifactError`.
- `pinneapple_core/artifact_index.py` — `digest`, `dependencies`, `index`, `graph`, `verify`.
- `pinneapple_core/registry.py` — the ten kinds the registry knows; `pinneapple_hub`, `pinneapple_lab.manifest` —
  the hub side and the experiment manifest.
- Tests: `tests/test_artifact_index.py`, `tests/test_artifact_kinds.py` (20), `tests/test_artifact_contracts.py`,
  `tests/test_artifact_registry.py`.
