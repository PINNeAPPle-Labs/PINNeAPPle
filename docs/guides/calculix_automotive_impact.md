# Native explicit automotive component impact with CalculiX

This is a controlled, guided low-speed **elastic material coupon** impact into a fixed
barrier. It is a component-scale numerical verification example for civilian automotive
safety work. It does not implement a full vehicle, irreversible crush, crumple-zone
optimization, fracture/erosion, airbag/restraint or occupant injury model.

The existing [crash coupon and surrogate benchmark](crash_and_surface_benchmarks.md)
uses PINNeAPPle's internal explicit engine, while the existing OpenRadioss bridge accepts
native decks with a local solver distribution. This example adds actual native CalculiX
structural dynamics to the checked [native study API](calculix_native_studies.md), not a
relabeling of a static solver or a replacement of those existing paths. OpenRadioss and
LS-DYNA were **not** executed here.

## Run a configurable native analysis

```python
from pinneapple_simulation.external_solvers.calculix.automotive_impact import (
    GuidedImpact, run_guided_impact,
)

case = GuidedImpact(speed=2.0, young_modulus=1e8, density=1000,
                    nx=20, max_time_increment=1e-6, output_every=10, end_time=0.001)
result = run_guided_impact(case, "runs/bumper_material_coupon", threads=2)
print(result.metrics)
```

[Executable example](../../examples/calculix_guided_impact/run.py): configure geometry,
density, stiffness, initial speed, clearance, mesh divisions, penalty factor, maximum
increment, duration and output cadence through `GuidedImpact`. The built deck uses
`*INITIAL CONDITIONS, TYPE=VELOCITY`, `*DYNAMIC, EXPLICIT=2`, `NLGEOM`, C3D8 solid
bricks and face-to-face penalty contact. The moving coupon is constrained laterally but
not pushed in its axial direction after launch; the barrier is fully fixed. No requested
mass scaling, applied body force or prescribed crushing displacement. The very small
minimum increment is bounded separately from the maximum; the solver controls increments.

The abstract homogeneous material has Poisson's ratio zero to make the independent
one-dimensional elastic wave reference meaningful, and does not represent fitted foam,
steel or a certified automotive material. The guided small-strain/low-speed scope is
explicitly enforced. For other engineering models, use trusted native decks via `NativeCase`
and carry out their own convergence and physical validation. See [CalculiX 2.20 manual,
§6.9.7 and §7.21](https://www.dhondt.de/ccx_2.20.pdf) for the native explicit-dynamic
procedure and contact definition.

## Verified outputs and reference

For mass \(m=\rho A L\), the independent elastic one-dimensional wave speed is
\(c=\sqrt{E/\rho}\); the ideal rigid-wall contact plateau is \(F=\rho A c v\) and
complete elastic reversal has signed support impulse \(-2mv\). Initial kinetic energy
is \(mv^2/2\). The real FE force has a transient contact pulse and oscillations, so its
maximum is not compared to the ideal constant plateau as though they were the same
quantity. Tests independently compare mean force over an interior contact interval,
measured initial energy, impulse and rebound; numerical screens compare integrated
support force with measured coupon momentum change, total energy with its initial value
and native work, and check nonzero contact and limited penetration. These are explicitly
scoped numerical screens, not experimental/production validation or a VeriPhysics gate.

Actual native CalculiX 2.20 results:

| Configuration | 20 cells, 2 m/s, E=100 MPa | 40 cells, 2 m/s, E=100 MPa | 20 cells, 1 m/s, E=200 MPa |
|---|---:|---:|---:|
| Max time increment (µs) | 1 | 0.5 | 1 |
| Native output frames | 100 | 100 | 100 |
| Initial kinetic energy (J) | 0.08 | 0.08 | 0.02 |
| Peak stored internal energy (J) | 0.07531 | 0.07763 | 0.01884 |
| Peak compressive support force (N) | 286.33 | 285.65 | 202.87 |
| Integrated support impulse (N·s) | -0.15900 | -0.15905 | -0.07938 |
| Independent ideal rebound impulse (N·s) | -0.16000 | -0.16000 | -0.08000 |
| Final mean velocity (m/s) | -1.97875 | -1.98283 | -0.98850 |
| Max FE compression (µm) | 606.8 | 619.1 | 214.3 |
| Max contact penetration (µm) | 35.8 | 17.9 | 12.7 |
| Max energy residual / initial energy | 0.531% | 0.263% | 0.542% |
| Momentum residual / initial momentum | 0.183% | 0.335% | 0.408% |

All three native cases passed the documented scoped numerical screens. Internal energy
here is predominantly **stored elastic** energy, not measured irreversible absorbed crash
energy. The material rebounds; residual energy differences include numerical dissipation.
Two discretizations are a refinement observation, not a formal mesh-convergence study.
The emitted actual pulse, stress and compression fields are available for comparison.

## Data and provenance

`run_guided_impact` runs the checked native solver in a newly created directory. It
requires an explicit-dynamics log, matches actual frame times between FRD fields, native
energy log and support-reaction DAT data, verifies native node IDs and coordinates,
compares summed nodal forces against printed support totals, and fails on missing,
nonfinite, incomplete or inconsistent output. The native log and deck, FRD/DAT/STA artefacts
and their hashes are retained in `run.json` by the existing native runner. The additional
`impact_fields.npz` contains time, IDs, undeformed coordinates, fixed-topology displacements,
velocities, named stresses, contact and nodal forces, energies, support pulse, compression
and penetration; `impact_metrics.json` records SI units in names and contact/stress component
metadata, results, screening flags, native-manifest hash and the NPZ hash. This is source
material for further field comparisons; no trained model or test certification is implied.

```sh
PYTHONPATH=src UCX_VFS_ENABLE=n python -m pytest -o addopts='' -q \
    tests/pinneapple_simulation/test_calculix_automotive_impact.py \
    tests/pinneapple_simulation/test_calculix_native.py
```

Native tests require a real CalculiX executable. No substitute solver is run when absent.
During development, attempted explicit and implicit elastoplastic contact variants on
CalculiX 2.20 produced native plastic-convergence failures (and invalid energy in some
explicit runs). They were rejected instead of disguised as valid output; therefore this
example deliberately provides **no validated plastic crash capability**. Such an extension
needs an independent material/mesh/contact benchmark with verified native energy accounting.
