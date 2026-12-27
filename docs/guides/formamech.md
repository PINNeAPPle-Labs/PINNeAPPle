# FormaMech structural backend

Install with `python -m pip install -e '.[formamech]'` on Python 3.11–3.13.
The optional extra pins [FormaMech](https://github.com/BBahtiri/formamech) 0.4.0
(MIT, PI-GINOT contributors). Its FEM and runtime extras require NumPy >=1.26,<2.3,
SciPy, scikit-fem, SymPy, Torch >=2.6,<3 and safetensors. No CAD/GPL extra,
source or weights are bundled. Review transitive binaries and individual model
terms before redistribution. A missing dependency blocks execution.

## Reproduce the extension test

```python
from pinneapple_simulation.external_solvers import get_solver, formamech as fm
from pinneapple_veriphysics.ledger import EvidenceLedger

from formamech.contracts import CanonicalQuantity, MaterialSpec, Unit
from formamech.fem.backend_3d import DirichletBC3D, FemRequest3D, TractionBC3D
from formamech.geometry.mesh3d import make_brick_tet4_mesh

mat = MaterialSpec("brick", "compressible_neo_hookean", {
    "elastic_modulus": CanonicalQuantity(50., Unit.MPA),
    "poisson_ratio": CanonicalQuantity(.3, Unit.ONE),
})
request = FemRequest3D("extension", make_brick_tet4_mesh(10., 5., 5., 2, 1, 1), mat,
                    (DirichletBC3D("fixed", ("x_min",), ("x", "y", "z"), (0., 0., 0.)),),
                    (TractionBC3D("pull", ("x_max",), (.1, 0., 0.)),))

ledger = EvidenceLedger()
solver = get_solver("formamech")
solver.prepare(fm.fem_case(request, engine="torch-fem-3d", ledger=ledger))
solver.run()
result = solver.results()
print(result.scalars, ledger.entries[-1].passed)
```

The native FemRequest3D owns all material, face and loading data (mm, MPa).
The opaque SolverCase avoids conflating finite strain with linear elasticity.
Results preserve mesh order and use metres and Pa. For a custom LPM simulator,
return `fm.displacement_case(result, points=surface_m, normals=outward_normals, spec=spec)`.
The target is the three-component displacement at all volume nodes. Supply
the same body and frame as the request. Split by geometry before benchmarking.

Run `python -m pytest tests/test_formamech.py` to compare CPU Torch and
scikit-fem TET4 displacement at rtol 1e-5, atol 1e-10 m, check the clamp
and extension direction, and exercise refusal paths. Both engines share
constitutive kernels. The ledger records numerical sanity checks only.
The upstream request hash omits some settings and material values, so archive
the full request separately. Independent solver and experimental checks remain open.
Execution is synchronous and has no timeout support.

## PI-GINOT inference

From a trusted upstream checkout with the published example weights available:

```python
import json
from pathlib import Path
from pinneapple_simulation.external_solvers.formamech import predict_bundle

path = "bundles/notched-v1-cp-freeze"
doc = json.loads(Path("bundles/requests/notched-in-domain.json").read_text())
print(predict_bundle(path, doc)["verdict"])
print(predict_bundle(path, {})["verdict"])
```

The upstream example returned IN_DOMAIN and REFUSED respectively during local
testing. Keep the full document for review. Neither upstream claim levels nor
successful numerical checks confer PINNeAPPle validation. No automatic fallback
or model retraining occurs.
