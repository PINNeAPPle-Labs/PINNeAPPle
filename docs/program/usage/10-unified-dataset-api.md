# 10 — Unified Dataset API

A physics dataset as **one schema**, and the gates that decide whether it can be used. `pp.dataset` is the door onto
`pinneapple_data.schema` — a `PhysicsDataBundle` with a manifest (units, node/cell location, licence, the SHA-256 of
every input) and the arrays it points at — plus `run_gates`, which is the seven gates the schema defines:
`integrity`, `units`, `location`, `frame`, `provenance`, `conservation`, `reference`. The rule the gates keep is
that a check which *cannot* be asked is `not run` and says so, rather than passing by default. Reach for this when
you have arrays and a provenance story, and you need the two to be checkable before anyone trains on them.

## Template

```python
import numpy as np

import pinneapple as pp

x = np.linspace(0.0, 1.0, 8)
y = np.linspace(0.0, 1.0, 8)
temperature = 300.0 + 100.0 * np.meshgrid(x, y, indexing="ij")[0]


def bundle(**provenance):
    return pp.dataset.PhysicsDataBundle.from_arrays(
        {"axis:x": x, "axis:y": y, "field:T": temperature},
        axes=[pp.dataset.AxisSpec(name="x", unit="m"), pp.dataset.AxisSpec(name="y", unit="m")],
        fields=[pp.dataset.Field.from_array("T", temperature, unit="K", axes=["x", "y"])],
        source="bar, steady temperature", **provenance)


report = pp.dataset.run_gates(bundle(license="CC-BY-4.0", kind="simulation"))
print(bundle(license="CC-BY-4.0", kind="simulation").manifest.id, report.ok, report.failed)
print([result.check_id for result in report.results])
for result in report.results:
    if result.passed is None:                 # not run: the gate says why, and does not count as a pass
        print(f"{result.check_id:<12} {result.passed!s:<5} {result.detail.split(' (')[0]}")

unsigned = pp.dataset.run_gates(bundle())
print(unsigned.ok, unsigned.failed)
print(unsigned.get("provenance").detail.split(" (")[0][:104])
```

**What to expect.**

```
bar-steady-temperature True []
['integrity', 'units', 'location', 'frame', 'provenance', 'conservation', 'reference']
conservation None  no conserved field was named for this bundle
reference    None  no reference array was given
False ['provenance']
licence is 'unknown': the data cannot be redistributed until it is known; no citation and no url: an ext
```

Two of the seven gates are `None` — *not run* — because `conservation` needs a field you name as conserved and a
time axis, and `reference` needs an array to compare against. `None` is not a pass: `ok` is true when at least one
gate ran and every gate that ran passed. The second bundle is the honest refusal, with every reason at once rather
than one per attempt: no licence, no citation or url, no input hash for a bundle declared to come from a file. A
`provenance` gate that passed on that bundle would be worse than no gate.

What the digest is: `PhysicsDataBundle.digest()` hashes the canonical manifest *of the content* — the arrays with
their dtype, shape and bytes in sorted key order, the schema version, the geometry identity, the mesh, the physics,
the fields, the checks, and of the provenance the source, the licence and the inputs with their hashes. `created_at`
is the one thing left out, on purpose: hashing the moment of writing gave the same dataset two addresses depending on
the second it was written, which is the opposite of a content address. Measured: two bundles of the same arrays built
a second apart digest the same and compare equal, and a bundle whose licence differs does not. `verify()` recomputes
the digest against the one stored in the manifest and reports the arrays whose shape, dtype or bytes no longer match,
so the address is a content address and a mutation detector at once.

The format table is a measurement, and the geometry identity is what keeps a split from leaking:

```python
import numpy as np

import pinneapple as pp

found = pp.dataset.formats()
print(sum(info["available"] for info in found.values()), "of", len(found), "readable",
      sorted(name for name, info in found.items() if not info["available"]))
print({name: info["reader"] for name, info in found.items() if info["reader"] not in ("core", "pinneapple")})

plate_a = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
plate_b = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
a = pp.dataset.GeometryIdentity.from_points(plate_a, name="plate_a")
b = pp.dataset.GeometryIdentity.from_points(plate_b, name="plate_b")
data = pp.dataset.VariableMeshDataset((a, a, b))
print(data.geometry_ids(), data.groups(), data.check())

leaking = pp.dataset.VariableMeshDataset((a, pp.dataset.GeometryIdentity.from_points(plate_b, name="plate_a")))
print(leaking.check())
```

**What to expect.**

```
11 of 11 readable []
{'torch': 'torch', 'hdf5': 'h5py', 'zarr': 'zarr', 'netcdf': 'netCDF4', 'parquet': 'pyarrow', 'xlsx': 'openpyxl', 'vtk': 'vtk', 'vtu': 'meshio'}
('plate_a', 'plate_a', 'plate_b') {'plate_a': [0, 1], 'plate_b': [2]} []
["geometry 'plate_a' is associated with 2 different shapes; one name must mean one shape, or a split by name puts the same shape on both sides"]
```

`formats()` reports what `importlib` finds, so the answer is about this build: the eleven formats the program names,
each with the package that reads it, and a missing reader reads `available: False` with the reason instead of
disappearing from the table. All eleven are readable here (`netCDF4` is installed in this environment; where it is
not, `netcdf` is the one that drops out and says so). The digest behind `GeometryIdentity` rounds coordinates, so a
CAD re-export of the same shape digests the same way while a real change does not; `geometry_ids()` is the split key
that keeps one geometry off both sides of a train/test split, and `check()` reports the two ways the association goes
wrong — one name over two shapes, one shape under two names.

## Where it lives

- `pinneapple/dataset.py` — the namespace and `formats()` (measured with `importlib`, eleven named formats).
- `pinneapple_data/schema/bundle.py` — `PhysicsDataBundle`, `from_arrays`, `digest`, `verify`.
- `pinneapple_data/schema/gates.py` — `GATES`, `run_gates`, `GateReport`, `GateResult`, `GateNotApplicable`.
- `pinneapple_data/schema/models.py` — `Field`, `AxisSpec`, `ArrayRef`, `Provenance`, `Verification`.
- `pinneapple_data/geometry_identity.py` — `GeometryIdentity`, `VariableMeshDataset`, `KINDS`.
- `pinneapple_data/leakage` — the split the geometry ids feed.
- Tests: `tests/test_dataset_namespace.py`, `tests/test_geometry_identity.py`.
