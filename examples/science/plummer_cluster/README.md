# Collisionless stellar cluster: Plummer equilibrium

A self-consistent, isotropic stellar distribution evolving in its **fixed
smooth mean gravitational field**. It is a synthetic physical model, not a
direct self-gravitating N-body calculation, not a surrogate, and not a
comparison against an actual observed globular cluster. Encounters, binaries,
stellar evolution, dark matter and external tides are outside scope.

```python
from pinneapple_physics.astro.plummer_cluster import sample_equilibrium, evolve, virial_ratio
x, v = sample_equilibrium(12000, seed=20261226)
result = evolve(x, v, duration=8.0, steps=800, snapshots=4)
print(result.max_relative_energy_error, virial_ratio(result.position[-1], result.velocity[-1]))
```

Units: length a, mass M, velocity sqrt(GM/a), time sqrt(a³/GM),
density M/a³, surface density M/a². In-code G=M=a=1.
No dimensional calibration is implied.

Run from repository root (NumPy, SciPy, Matplotlib and Blender 4.3 tested):

```sh
python examples/science/plummer_cluster/run.py --out cluster_out
blender -b -t 2 --python examples/science/plummer_cluster/blender_scene.py -- cluster_out
python -m pytest tests/test_astro_plummer_cluster.py -q
```

The full 3D dataset is reproducible with the seed in run.py: five time
snapshots (positions and velocities, shape 5×12000×3, in cluster.npz);
CSV final-state positions and velocities' magnitudes; JSON metrics;
quantitative PNG plot; editable .blend and PNG.
Rendering shows 11,640 actual simulated centers inside r<=7a at t=8; equal
glyph radius 0.02a is illustrative, and glyph color is speed, not photometry,
spectral temperature, stellar size or observational imagery.

Verification: initial/final/other snapshots checked against analytic
3D and projected CDFs, projected dispersion, isotropic phase-space sampling,
and the virial relation. Individual orbital energy and angular momentum checks
cover every timestep. An independent DOP853 integrator (same physical
acceleration, distinct algorithm) gives ~second-order time convergence.
The Monte Carlo convergence study uses eight independent replicates for each
N, distinct from the primary run. Tests additionally integrate the density,
projection and Jeans dispersion by independent quadrature.

Measured primary run: maximum relative individual energy error 0.000260402,
max absolute specific angular momentum error 2.9021e-14, virial estimator range
0.993155–1.009904; half-mass radius across snapshots 1.294528–1.305897a
vs exact 1.304766a. Four time refinements yield observed orders
2.00032, 2.00008, 2.00002; aggregate state error vs DOP853 drops
0.0013644 to 0.000021312. Eight-seed average 3D KS statistic from 1000,
4000 and 16000 stars: 0.02583, 0.01256, 0.00631. Four regression tests pass.

Reference: Plummer (1911) density distribution as used in
*Protoplanetary disc evolution affected by star–disc interactions in young stellar clusters*,
MNRAS 441(3), 2094, 2014 (https://academic.oup.com/mnras/article/441/3/2094/1113630);
isotropic phase-space distribution as described in Evans & An (2005),
*Hypervirial models of stellar systems*, MNRAS 360(2), 492
(https://academic.oup.com/mnras/article/360/2/492/964955).
The equation f(E) proportional to (-E)^(7/2) and the isotropic phase-space
volume imply a Beta(3/2,9/2) conditional squared speed fraction.
No external datasets copied; all generated evidence uses original
simulation code. Numerical agreement is verification, not observational validation.
