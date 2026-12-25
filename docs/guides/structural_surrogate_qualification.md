# Structural simulation-to-surrogate qualification

This guide demonstrates a **research-stage civilian mounting pedestal** in
`pinneapple_simulation.pipelines.usd_structural_surrogate`. It is not a general
finite-element modeller, a substitute for a qualified engineer, or a certificate
of safe use. A physically valid numerical solver run is necessary but insufficient
for reliable engineering decisions.

## Sequence of work

1. **Define the intended quantities and applicability.** For this fixed problem:
   isotropic linear elastic steel (210 GPa, Poisson ratio 0.3), clamped bottom,
   positive horizontal x-directed total nodal force distributed on the top,
   controlled plate/column/flare/height geometry. Coordinates/displacements are
   in metres, stress in Pa, force in N. Different materials, support/load
   configurations, nonlinearity, fatigue, welds, connections and real structures
   require another problem definition, datasets and review. Select engineering
   tolerances for the decision (displacement, stress averaging/hotspots, etc.).
2. **Solve the native reference.** For each geometry, generate a fresh Gmsh
   tetrahedral mesh and actual CalculiX input, test finite coordinates, valid
   connectivity and nondegenerate corner volumes. Reject failed native exit,
   missing final fields, misaligned IDs, nonfinite values, or equilibrium/
   clamped-face errors. Retain the mesh, exact deck, FRD and log with SHA-256.
   Verify independent analytic references for simpler relevant physics and mesh
   convergence of each intended quantity across at least three useful levels;
   an unconverged stress peak cannot be certified by converged displacement.
3. **Evaluate data transfer.** Keep native node fields and the raster grid
   separately. Test analytic solid versus voxel occupancy, plate-layer count,
   strict element interpolation coverage, and displacement/stress projection
   back onto original native nodes. The grid loses sub-cell/high-order features.
   Explicit `projection_limits` reject unacceptable raster labels while preserving
   the raw native evidence. Prefer native-mesh/point models for local stress
   concentration when raster resolution cannot meet the intended tolerance.
4. **Read the data card.** Hash-verify resumed samples against the unchanged
   design, solver and grid contract. Inspect failed designs, missing regimes,
   projection errors, and numerical mesh evidence; never substitute an old file
   or synthetic field for failed native results. An unchanged manifest can
   resume, changed contract requires a fresh study. No automatic approval.
5. **Train and select** on distinct geometry groups, including transitive
   duplicate design and voxel-equivalent geometry. Fix the split seed separately
   from model seed; fit scaling only on training fields, keep full indices and
   dataset hash, use development metrics and a training-only baseline. Test
   labels remain outside training/selection. To continue, require the same
   content/split/scale; changing a model/dataset requires new evidence.
6. **Evaluate the immutable locked test**, not a random tail or training cases.
   Compare in physical units against native reference and mean-field baseline,
   assess worst case, per-field, clamped support, stress quantiles and literal peak/node-level errors against the original native nodes. Missing native targets are a verification failure. Missing
   or nonfinite required checks fail. Calibrate uncertainty on independent
   development/calibration data and evaluate coverage on a separate final
   holdout before deployment; this adapter currently provides no calibrated
   intervals, experimental validity or commercial approval.
7. **Use only approved scope.** The geometry-only model cannot know arbitrary
   CalculiX deck constraints, material, loads or ignored keywords, so its
   virtual CCX route refuses and explicit `--fallback` invokes real CCX.
   Dashboard estimates are research-only, different loads require actual solve,
   and in-place refinement is disabled. Return to a versioned campaign instead.

## Reproducible small research case

Native tools required: Gmsh and CalculiX, plus optional PhysicsNeMo for FNO
training. A missing tool is not replaced with another solver.

```python
from pathlib import Path
from pinneapple_simulation.pipelines.usd_structural_surrogate import DesignSpace
from pinneapple_simulation.pipelines.usd_structural_surrogate.campaign import (
    build_campaign, dataset_card, load_samples, default_grid,
)

space = DesignSpace(plate_diameter=.28, reference_load=600.)
grid = default_grid(space)
out = Path("run/structural")
# Example research thresholds, not universal industry tolerances.
campaign = build_campaign(space, 6, out, grid=grid, parallel=1, seed=81,
                          projection_limits={"relative_l2_displacement": .05, "relative_l2_vm": .15})
card = dataset_card(out)
print(card["status"], card["issues"])
samples = load_samples(out, require_projection_limits=True)
```

If a requested raster tolerance is not met, inspect the retained native files
and revise the grid or select a native mesh representation. Bound the refinement plan (for example, at most two grid refinements, doubling selected axis counts only when the intended QoI transfer error is too high and resources allow). Record every level and recheck the exact same native fields; start a new campaign for a changed grid. This adapter provides the explicit projection gate and measurements, not an automatic retry or universal error tolerance. A six-geometry
campaign is only a smoke test. More independent and representative cases,
validation of the quantity/conditions, sufficient calibration cases, and
qualified engineering review are essential. Do not change tolerances just to
make failed tests pass. The original strict linearity criterion is retained
and numerical evidence may fail it.

```python
from pinneapple_analysis.cost.equal_budget import ComputeBudget
from pinneapple_simulation.pipelines.usd_structural_surrogate.surrogate import train
from pinneapple_simulation.pipelines.usd_structural_surrogate.checks import report
sur = train(samples, grid, space, budget=ComputeBudget(steps=30),
            seed=0, split_seed=0, threads=2, require_projection_evidence=True)
sur.save(out/"surrogate")
# Use native nodal reference as well as grid targets:
samples_with_nodes = load_samples(out, fields=("design","occupancy","u","vm","nodes","elements","u_nodes","vm_nodes"))
review = report(sur, samples_with_nodes)
print(review["comparison"]["status"], review["comparison"]["failed"])
```

Legacy campaign manifests and surrogate artifacts without immutable holdout and
native evidence cannot be used to claim new locked validation. Rerun the
campaign under the current contract; old files remain untouched.

This workflow distinguishes reproducible numerical reference evidence from
physical model fidelity and fit-for-purpose qualification.
