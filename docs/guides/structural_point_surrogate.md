# Structural field surrogates through the shared PINNeAPPle APIs

No separate structural namespace, model registry, material model, mesh format,
training loop or checkpoint format is introduced. This example composes
`pp.fea`, `pp.cae`, `pp.problem`, `pp.dataset`, `pp.surrogate`,
`pp.arena` and `pp.veriphysics`. The existing `pp.structure` (dynamics)
is unchanged.

## 1. Ingest or solve

Use the existing `pp.fea.FEModel`, `pp.fea.Static` and `pp.fea.solve`
for a CalculiX study. The new adapter `pp.fea.to_cae(model, step, result, units="SI")`
returns the standard `pp.cae.Mesh`. It does not run a solver or guess units.
When result is absent the same adapter returns inputs only, for inference.

The CAE mesh is also the interchange contract for other solvers: undeformed
points, FE connectivity, nodal `fixed_dofs` (N,3 bool),
`prescribed_displacement` (N,3), `nodal_force` (N,3) with declared units,
and optionally target `displacement` (N,3), `stress` (N,6).
Declare `source["stress_components"]` as a permutation of
xx, yy, zz, xy, yz, xz. Supply the existing `pp.problem.Material` with
`young_modulus` and `poisson_ratio` and their units or record its
`model_dump()` in `mesh.source["material"]`. No duplicate material vocabulary.

Initial scope: homogeneous isotropic small-strain linear tetrahedra (C3D4),
explicit component displacement constraints and equivalent nodal forces.
The CalculiX bridge refuses pressure, gravity, nonlinear steps and unsupported
elements rather than discarding loads. Elemental stresses, shells, beams,
other elements, multiple materials, contacts, plasticity and dynamics require
verified adapters. The underlying existing solver APIs remain available.

## 2. Dataset and registered model

```python
import pinneapple as pp

# meshes are aligned, authorised CAE meshes with reference fields.
# case_ids and geometry_ids are supplied by the caller.
samples = [
    pp.cae.structural_field_sample(mesh, case_id=cid, geometry_id=gid)
    for mesh, cid, gid in zip(meshes, case_ids, geometry_ids, strict=True)
]
data = pp.dataset.FieldDataset("elasticity", samples, splits)
data.validate_grouped_splits()
assert "serialized_point_regressor" in pp.list_models()
```

The data is exactly the existing Arena FieldDataset/FieldSample. The strict
workflow requires nonempty explicit train/val/test splits covering each case
once. It reuses GeometryIdentity and the leakage audit to reject cross-split
geometry groups and equal unordered point clouds. The caller must assign
related designs/remeshes the same group ID; equal coordinate fingerprints do
not detect every geometrically related case.

The model is registered in ModelRegistry and declares the 3D point-cloud
capability, so it can also be instantiated by `pp.build_model` and
`pp.surrogate.build`. The backbone is not restricted to structural fields:
output and conditioning widths are configurable.

## 3. Train, benchmark and persist using pp.surrogate

```python
model = pp.surrogate.fit(
    data, architecture="serialized_point_regressor", seed=42,
    budget_seconds=30, workflow={"epochs": 20, "device": "cpu",
        "model_options": {"voxel_size": .01, "patch_size": 64}},
)
# Existing Surrogate handle: raw point-field inputs, physical-unit output.
prediction = model.predict(pp.cae.structural_inputs(meshes[0]))
model.save("private-run/model.pt")
restored = pp.surrogate.load("private-run/model.pt")
```

The generic FieldDataset route uses the existing mask-aware FieldBench
trainer (including target/conditioning statistics from the training split),
and preserves those statistics and field contract in the existing Surrogate
checkpoint. A FieldDataset-trained handle expects raw batches; low-level
untrained models still follow their own raw network contract. Raw network
TorchScript export is refused for this fitted path until preprocessing can
travel with it. The new generic fit route accepts registered batched 3D
set-to-set models (initially the serialized point regressor).

```python
report = pp.surrogate.benchmark(
    data, architectures=["serialized_point_regressor", "pointnet", "transolver"],
    seeds=(0, 1, 2), budget_seconds=30, workflow={"epochs": 20, "device": "cpu"},
)
```

All rows use the unified validation-first surrogate campaign and the existing
Arena field trainer. Test evaluation is explicit (`report.evaluate(data)` after
selection); no test score chooses the winner. The run is not physically
qualified until the relevant independent evidence is supplied. Verify
displacement and stress independently.

Use `pp.surrogate.auto` for a hyperparameter campaign instead of a fixed
comparison. For example, pass
`space={"serialized_point_regressor": {"width": [32, 64, 128], "depth": [2, 4], "heads": [4, 8], "patch_size": [32, 64]}}`
and a `pp.surrogate.budget(max_trials=12, rungs=(10, 40, 100))`. These are
candidate settings, not measured performance recommendations.

## 4. Verify with the existing VeriPhysics check report

```python
# For each held-out case; all limits must be supplied by the engineering team.
report = pp.veriphysics.surrogate_gates.run_structural_gates(
    mesh, prediction.detach().cpu().numpy()[0], reference=mesh,
    bc_atol_m=bc_tolerance, equilibrium_rtol=equilibrium_tolerance,
    constitutive_rtol=constitutive_tolerance,
    displacement_rtol=displacement_tolerance, stress_rtol=stress_tolerance,
)
print(report.render())
```

Returns the same CheckReport/CheckResult types used by structural dynamics
and other physics audits: displacement BC, free-DOF force equilibrium,
constitutive agreement, separate displacement and stress relative L2.
The stress tensor is nodal and cell means are used in the weak equilibrium
check. Missing checks are NOT RUN and reduce coverage; inspect coverage,
not just status. No applicability, uncertainty or engineering certification
is implied.

## Implementation provenance and qualification

This is an independent PTv3-inspired implementation (Wu et al., CVPR 2024,
https://arxiv.org/abs/2312.10035), with Morton ordering, alternating axis
orders, local patch attention, voxel pooling and skip decoding. It is not
the official PTv3 or its checkpoint format. Exact coincident nodes need
topology-aware treatment; full PTv3 parity and LPM independent-query
integration are future work (query-set dependent attention cannot be
silently used as a query-independent operator).

Historical code, newer code, weights and data are separate provenance records
(license metadata checked 2026-12-26):

| Record | Source and license metadata | Assessment |
| --- | --- | --- |
| Independent `serialized_point_regressor` | The implementation described above is independent; it does not incorporate the upstream PTv3 model code or weights. | Not official checkpoint-compatible; experimental/physical qualification **NOT_ASSESSED**. |
| Separate historical vendored PTv3 adapter | Pointcept [commit `3229e9b7de1770c8ad17c316f8e349982de509f8`](https://github.com/Pointcept/PointTransformerV3/tree/3229e9b7de1770c8ad17c316f8e349982de509f8), [source file](https://github.com/Pointcept/PointTransformerV3/blob/3229e9b7de1770c8ad17c316f8e349982de509f8/model.py) and [MIT license](https://github.com/Pointcept/PointTransformerV3/blob/3229e9b7de1770c8ad17c316f8e349982de509f8/LICENSE). The upstream license Git blob `cfab869a7238443a78ff1b2eabd09e8d5ded7618` matches the local vendored license. | Keep the historical pin and the repository's `NOTICE` (including the serialization authors' notices) and `src/pinneapple_neural/architectures/_vendor/point_transformer_v3/LICENSE`. This does not authorize a newer upstream update or imply that checkpoints are included. |
| Newer PointTransformerV3 upstream code | The upstream [license-change commit `6d2243ed609b13740c5e95ccf631ab3fae784318`](https://github.com/Pointcept/PointTransformerV3/commit/6d2243ed609b13740c5e95ccf631ab3fae784318) changed the terms. At inspected commit `4e277e6802eb3a6299fd71f707394d918b96f5fc`, [LICENSE](https://github.com/Pointcept/PointTransformerV3/blob/4e277e6802eb3a6299fd71f707394d918b96f5fc/LICENSE) is CC BY-NC 4.0; [NOTICE](https://github.com/Pointcept/PointTransformerV3/blob/4e277e6802eb3a6299fd71f707394d918b96f5fc/NOTICE) grants conditional research, evaluation and education permission, including organizations, while excluding commercially offered products/services. | No import of this newer code or commercial-use permission asserted. Check the actual terms separately before any future change. |
| Utonia code and model weights | The standalone [Utonia code license at commit `5fce241d3fd943bdef2db14fdd41fff8b090d98e`](https://github.com/Pointcept/Utonia/blob/5fce241d3fd943bdef2db14fdd41fff8b090d98e/LICENSE) is Apache-2.0. Its [model-card revision `9457f025e36c7001ee962a542f0d27a5b600e1e7`](https://huggingface.co/Pointcept/Utonia/blob/9457f025e36c7001ee962a542f0d27a5b600e1e7/README.md) labels the weights CC BY-NC 4.0. The newer PTv3 NOTICE above also records separate weight terms, including a conditional research permission for Utonia weights and MIT for the referenced PTv3 ScanNet weights. | Weight artifact provenance, permitted use and redistribution for this project **NOT_ASSESSED**; code terms do not automatically extend to weights. No weight files acquired, loaded, bundled or checked. Retain the separate license-approved research requirement. |
| Independent civilian data candidate | [Zenodo record 11257192 (version 1.0)](https://doi.org/10.5281/zenodo.11257192), university research data from Tröger et al., states CC BY 4.0 and explicitly distinguishes experimental measurements from interpolated and finite-element material. | Source metadata only; file-level rights, suitability, independent reference coverage, uncertainty and downstream use for this workflow **NOT_ASSESSED**. No data acquired or benchmark conducted. |

These records establish source and declared license metadata, not a new
license authorization, weight compatibility, reference benchmark or
qualification. The historical vendored code's license does not cover newer
code or separate model artifacts.

Before promotion run dependency-enabled tests, independently converged solver
references, multi-seed held-out geometry/load benchmarks, local stress hot
spots, latency/memory, OOD and calibrated uncertainty. Keep private inputs,
statistics, model checkpoints and reports within the authorised environment;
publish only reviewed generic algorithms and public/synthetic tests.

