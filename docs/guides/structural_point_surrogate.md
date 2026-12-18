# Static structural point-field surrogate (experimental)

This first slice of a unified structural API is intentionally separate from
`pp.structure` (dynamics). No client dataset, geometry, checkpoint, statistics,
or calibration is included; use the caller's authorised environment.

## Contract

- `pp.structural.Mesh` is the existing CAE Mesh (not a duplicate mesh type).
  The first slice accepts 3-D linear tetrahedral meshes only, with undeformed
  points and explicitly declared length units.
- `Material` is the existing ontology material with `young_modulus`
  and `poisson_ratio` and their units. Initial model: homogeneous isotropic,
  small-strain linear elasticity.
- `fixed` is an (N,3) boolean mask of prescribed displacement components,
  `prescribed` is (N,3) in metres, and `forces` is (N,3) in newtons
  (assembled equivalent nodal loads, including body/surface loads if applicable).
  These must be provided by the caller; there is no pressure-to-force guess.
- Result fields are nodal displacement (m) and Cauchy stress (Pa), with
  component order xx, yy, zz, xy, yz, xz. Elemental fields require an explicit,
  independently verified projection; the adapter refuses to invent one.
  Geometry must use the same undeformed node order.
- Shells, beams, multiple materials, contacts, plasticity, large deformation,
  dynamics and remeshing adapters are outside this initial implementation.

## Usage

```python
import numpy as np
import pinneapple as pp

s = pp.structural
points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
mesh = s.Mesh(points, [s.CellBlock("tetra", np.array([[0, 1, 2, 3]]))])
material = s.Material(name="synthetic", properties={"young_modulus": 2., "poisson_ratio": .25},
                      units={"young_modulus": "GPa", "poisson_ratio": "1"})
fixed = np.broadcast_to(points[:, :1] == 0, points.shape).copy()
u = points * np.array([.001, -.00025, -.00025])
force = np.zeros((4, 3))
force[1, 0] = 2e6 / 6
case = s.StructuralCase("example", "geometry_a", mesh, "m", material, fixed,
                        np.where(fixed, u, 0.), force)
truth = s.StructuralResult(u, np.tile([2e6, 0, 0, 0, 0, 0], (4, 1)))
audit = s.validate_static(case, truth, reference=truth, bc_atol_m=1e-12,
                          equilibrium_rtol=1e-10, constitutive_rtol=1e-10,
                          displacement_rtol=1e-10, stress_rtol=1e-10)
assert audit["decision"] == "CHECKS_PASSED"
assert not audit["certified"]
```

For a corpus, provide a list of cases, a mapping `results[case.id]` with
aligned references and explicit `splits = {"train": [...], "val": [...], "test": [...]}`.
All load cases/remeshes of one geometry must share its geometry_id; the split
validator refuses duplicate cases, unknown IDs, omitted cases, and cross-split
geometry IDs and identical unordered SI point clouds. Reliable group IDs for remeshes
and related designs still require provenance control.

```python
# cases, results, splits supplied by the caller
net, history = s.fit(cases, results, splits, epochs=30, seed=42,
                     model_options={"voxel_size": .01, "patch_size": 64})
prediction = s.predict(net, cases[0])
```

Use the same held-out geometries, training budgets and explicit physical
tolerances for `s.benchmark(..., tolerances=..., budget_seconds=...)`.
It includes PointNet and Transolver through Arena's existing trainer.
The generic Arena mixed-unit aggregate is diagnostic only; the returned
`structural_checks` contains separate displacement and stress error gates plus
physical checks per held-out case. Benchmark multiple seeds before drawing conclusions.
Persist the model architecture, weights, exact fieldbench standardisation
statistics and data provenance together in a private registry. There is
currently no standalone serialization API in this facade.

## Model and evidence

The native PyTorch backbone draws on the publication *Point Transformer V3:
Simpler, Faster, Stronger* (Wu et al., CVPR 2024,
https://arxiv.org/abs/2312.10035): Morton-like spatial serialization,
alternating axis orders, bounded patch self-attention, voxel pooling and skip
decoding to original point order. It processes each valid cloud separately,
excluding padded tokens. The head emits nine continuous field channels rather
than labels. It does **not** reproduce official PTv3 exactly (no Hilbert,
sparse convolution, official pooling or official checkpoint compatibility);
the voxel_size is a physical length in metres and must fit the mesh scale.
Exact coincident points have an input-order-dependent tie break; handle
coincident mesh interfaces explicitly in a future topology-aware adapter.
The attention positional term and the pooling/decoder are independent
implementation choices, not official PTv3 code.

No Pointcept code or weights are bundled/downloaded. Check the code's separate
license and notice (https://github.com/Pointcept/PointTransformerV3), and the
Utonia weights' CC BY-NC 4.0 terms (https://huggingface.co/Pointcept/Utonia).
An optional Utonia benchmark is a separate, explicitly authorised research
task using properly permitted data; it is not part of a commercial workflow.

The synthetic affine test has an analytic uniaxial reference. It checks
prescribed-component displacement, weak nodal force balance on free DOFs,
volume-weighted constitutive agreement and separate relative L2 for each field.
With no reference or unassessable checks the result is REVIEW, not a pass;
even CHECKS_PASSED does not assess OOD, mesh convergence, uncertainty, stress
hot spots, material validity, or engineering fitness for service.

## Private validation before promotion

1. Authorised data inventory: element types, units, material regions,
   stress component/association, force assembly, load and mesh families;
   reject unsupported cases rather than silently converting them.
2. Establish mesh convergence and trustworthy solver references; freeze
   geometry-family/load-regime holdouts and all preprocessing from training only.
3. Compare independent backbone, PointNet and Transolver at matched budgets
   across seeds, record fieldwise relative L2, peak and local hot-spot errors,
   latency/memory and physics gates. Set acceptance thresholds with the
   engineering team, including OOD and uncertainty requirements.
4. Only after an independent review promote generic improvements. Do not
   publish client data, filenames, derived statistics, checkpoints or reports.
   The public prototype is experimental, and has no claim of industrial validation.
