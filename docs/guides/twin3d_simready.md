# the GPU vendor SimReady assets in PINNeAPPle

Three pieces, each one opt-in and none of them downloading anything at import time:

* `pinneapple_twin3d.simready` discovers and downloads **individual** OpenUSD SimReady packages from Hugging Face,
  against a pinned revision, with a licence acknowledgement and a provenance file.
* `pinneapple_twin3d.simready_package` reads a downloaded package: the packaging manifest, the dependency closure,
  the typed physics metadata and the validation evidence.
* `pinneapple_twin3d.simready_usd` converts the layers to browser geometry while keeping the original USD, the
  physics metadata and the licence separate from it.

Source: https://huggingface.co/datasets/nvidia/simready-assets
Official SimReady documentation:
https://docs.omniverse.nvidia.com/simready/latest/simready-central.html

## Find and download one asset

```bash
pip install huggingface_hub          # the catalogue adapter
pip install usd-core                 # OpenUSD (pxr): closure, physics metadata, conversion
```

```python
from pinneapple_twin3d.simready import resolve_revision, list_assets, download_asset

revision = resolve_revision()  # resolve once, save this immutable commit
assets = list_assets(revision=revision, limit=20)

# Review the source dataset and individual asset licensing first.
if assets:
    package = download_asset(assets[0], destination="data/simready", acknowledge_license=True)
```

This downloads the selected folder and records `pinneapple_provenance.json` (dataset, revision, asset, licence)
next to it. The dataset is CC BY 4.0; retain attribution to the GPU vendor and check each package's own licence and
third-party dependencies before redistribution. Do not commit large assets to the PINNeAPPle repository.

## Inspect the package: manifest, closure, physics

```python
from pinneapple_twin3d.simready_package import inspect_package, read_package, resolve_closure, read_physics

package = read_package("data/simready/Hinge_A01")        # parses com.nvidia.simready.packaging.json
print(package.name, package.version, package.vendor, package.license)
print([(a.role, a.kind, a.exists) for a in package.assets])

closure = resolve_closure(package)                        # sublayers, references, payloads, textures
print(closure.layers, closure.textures, closure.complete)
print([(f.severity, f.code, f.message) for f in closure.findings])

physics = read_physics(package.root / package.usd_assets[0].resolved)
print(physics.units, physics.colliders, physics.bodies, physics.joints, physics.materials)
print(physics.unknown_schemas, physics.unmapped_attributes)

report = inspect_package("data/simready/Hinge_A01", evidence_dir="out/evidence")   # all of the above, as JSON
```

What each part guarantees:

- **Manifest.** `com.nvidia.simready.packaging.json` (or any `*packaging*.json`) gives the package fields, the
  declared assets and the SimReady metadata block. Every key the reader does not map stays in
  `package.unknown`, dotted by level (`"package.x-vendor-field"`), and the whole document stays in `package.raw`.
- **Findings, not exceptions.** A missing manifest, invalid JSON, an asset declared but absent, a path that
  escapes the package, a file named two ways, two files with identical bytes, a reference that does not resolve
  and a layer OpenUSD cannot open are all `Finding`s with a severity. `closure.complete` is `True` only when the
  walk ran and nothing is an error.
- **The closure is USD's answer, not the manifest's.** Sublayers, references, payloads and asset-valued
  attributes are walked, so a texture the manifest never mentions is still checked.
- **Physics is typed and converted.** `metersPerUnit` and `kilogramsPerUnit` are applied: `mass_kg`,
  `center_of_mass_m`, `velocity_m_s`; inertia as `kg*m^2`. Colliders carry their `physics:approximation` and the
  physics material they bind; joints carry type, `body0`/`body1`, axis, DOF and the limit authored for that DOF
  (`lower_limit`/`upper_limit`, degrees for a rotation). Materials carry friction, restitution and the colliders
  bound to them.
- **Unknown schemas are preserved.** `PhysxSchema:*` and vendor schemas are applied by the GPU vendor's runtime, which
  plain `usd-core` does not register, so they are read from the authored `apiSchemas` metadata and kept in
  `unknown_schemas`; namespaced attributes (`physxRigidBody:linearDamping`, `omni:*`, `simready:*`) are kept with
  their values in `unmapped_attributes`.

## What "validated" means here, and what it does not

```python
from pinneapple_twin3d.simready_package import validate_package, simready_validator_available

evidence = validate_package(package, evidence_path="out/evidence")
print(evidence.openusd["run"], evidence.openusd["errors"])   # the official OpenUSD validators, really run
print(evidence.simready)                                     # the official SimReady profile, if one is installed
print(evidence.checks)                                       # PINNeAPPle's own structural checks
print(evidence.compliance_claimed)                           # always False
```

Three verdicts that are never merged into a compliance statement:

1. `openusd` -- every validator OpenUSD registers (`pxr.UsdValidation`, 30 of them in usd-core 26.11: stage
   metadata, composition, shading, geometry subsets and the `UsdPhysics` rigid-body / collider / joint /
   articulation checkers), with each error's validator name, type and message. Persisted verbatim.
2. `simready` -- the official SimReady Foundation profiles. They ship with the GPU vendor's a simulation platform Kit `omni.simready`
   extension and have no pip package. `simready_validator_available()` says whether one is here; when it is not,
   the evidence records `{"run": False, "reason": <why>}` and `compliant: None`. A standalone validator CLI can be
   named with `PINNEAPPLE_SIMREADY_VALIDATOR`; `run_simready_profile` runs it, and a non-zero exit is a failure
   with the code and output kept.
3. `checks` -- this library's own structural checks (manifest present, USD layer declared, closure complete,
   original assets retained, licence declared, mapped physics consistent, collision geometry declared). They are
   PINNeAPPle's checks, not a SimReady verdict.

`validate_package(..., evidence_path=...)` writes `simready_validation.json`, including the SHA-256 of every USD
layer and texture it read, so the evidence names the exact bytes it is about.

## Convert for the browser, keeping the source, the physics and the licence

```python
from pinneapple_twin3d.simready_usd import export_simready_twin, physics_geometry_source

report = export_simready_twin("data/simready/Hinge_A01/asset.usda", "out/simready/Hinge_A01")
print(report["license"]["attribution"])       # CC BY 4.0: creator, licence and source, from the provenance file
print(report["source_sha256"], report["source_retained"])
print(report["physics_authoritative"]["collision_prims"])
```

The export writes four things into one folder:

| file | what it is |
|---|---|
| `geometry.glb` | visual mesh for the viewer; `geometry_role: "visual-only"`, no physics data at all |
| `scene.json` | the Twin3D manifest, plus a `simready` block naming what is visual and what is physics |
| `physics_metadata.json` | the typed `UsdPhysics` record (colliders, mass, inertia, materials, joints, unmapped schemas) |
| `simready_import_report.json` | provenance: source path, size, SHA-256, catalogue revision, licence, attribution |

The original USD is not copied and not modified; its SHA-256 is taken before and re-checked after the export
(`source_retained`). Licence and attribution come from the catalogue provenance file or from the arguments, and
carry CC BY 4.0's creator / licence / source for as long as the geometry is redistributed.

## Visual geometry is never physics geometry

```python
from pinneapple_twin3d.simready_usd import physics_geometry_source, VisualGeometryError

source = physics_geometry_source("out/simready/Hinge_A01")           # the retained USD prim that is the collider
physics_geometry_source("out/simready/Hinge_A01", artifact="geometry.glb")   # VisualGeometryError
```

The separation is explicit and enforced:

- `geometry.glb` and every `geometry_lodN.glb` are refused as collision / CAE input by
  `visual_geometry_guard` (a `VisualGeometryError`); the decimation drops exactly the detail those meshes need and
  a GLB has no prim path to bind a `UsdPhysics` schema to.
- `physics_geometry_source` returns the source USD prim, checks the source is unchanged, and refuses a prim that
  is not a collider.
- `physics_metadata.json` is read from the USD stage, never derived from the GLB; the tests assert the GLB carries
  no `physics`/`UsdPhysics` token at all.

## Optional compression (offline, experimental)

Install `gltfpack` from meshoptimizer and run:

```python
from pinneapple_twin3d.compress import optimize_visual_assets
optimize_visual_assets("out/simready/Hinge_A01", texture_mode="none")
```

The command produces separate `*_meshopt.glb` files and a manifest entry. The bundled viewer does **not yet** load
compressed assets automatically: its GLTFLoader needs MeshoptDecoder, and KTX2 requires KTX2Loader and an
appropriate transcoder. The original geometry and USD remain unchanged.

## What is not done here

- **No bulk downloads.** The catalogue adapter fetches one package at a time and the tests are offline fixtures
  built with `pxr`; the online tests are gated behind `PINNEAPPLE_SIMREADY_ONLINE=1` with a pinned
  `PINNEAPPLE_SIMREADY_REVISION` and fetch one packaging manifest.
- **No SimReady compliance claim.** Without the official validator the evidence says so; it never reports a pass.
- **No browser benchmarks yet.** Meshopt/Draco and KTX2 decoder integration, and the bytes / memory / frame-time /
  load-latency measurements on a pinned subset, are not part of this change.
- **No physical reinterpretation.** SimReady physics metadata is reported as authored: it does not become a
  PINNeAPPle PDE model, a CFD case or a claim about solver suitability.
