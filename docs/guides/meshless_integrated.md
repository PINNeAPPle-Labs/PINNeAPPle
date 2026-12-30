# Experimental integrated meshless Poisson rows

Inspired by [Bezić et al. (2026)](https://doi.org/10.1016/j.jcp.2026.115665).
This is a constrained GFDM alternative based on the published abstract and
excerpts. It does not reproduce FIRM's LDD renormalisation or surface detector.

```python
import numpy as np
from scipy.sparse.linalg import spsolve
from pinneapple_simulation.meshless.integrated import Plane, assemble_poisson

for m in (12, 24, 48):
    grid = (np.indices((m, m)).reshape(2, -1).T + 0.5) / m
    walls = [Plane(n, b, "dirichlet", 0) for n, b in
             [((-1, 0), 0), ((1, 0), 1), ((0, -1), 0), ((0, 1), 1)]]
    errors = []
    for seed in range(17):
        x = grid.copy()
        if seed:
            x += np.random.default_rng(seed).uniform(-0.3, 0.3, x.shape) / m
        p = np.sin(np.pi*x).prod(axis=1)
        A, b = assemble_poisson(x, -2*np.pi**2*p, walls, 2.5/m)
        errors.append(np.linalg.norm(spsolve(A, b)-p)/np.linalg.norm(p))
    print(m, errors[0], np.median(errors[1:]))
```

At each site, fit differences to a scaled quadratic with zero intercept.
Write wall equations as C a = data - diag p_i for Taylor coefficients a.
Project onto the null space of C before fitting poly6-weighted differences.
Eliminate the constrained part locally. The matrix can be nonsymmetric.
The optional ghosts=True adds reflected samples before the fit, using
a midpoint approximation that is exact for affine fields. Repeated column
indices collapse in CSR. Check convergence separately when enabling images.

Use convex 2D or 3D domains with known supporting lines and enough independent
neighbors. Supply wall data extended past vertices for projections and
images. Flux means outward derivative. Pure Neumann, interfaces, concavities,
time evolution and implicit off-site free surfaces are unsupported. Local rank
checks do not guarantee global stability or conservation.

## LDD sum, free surfaces and one Helmholtz–Hodge step

The separate ldd_sum API implements the sum Laplacian of
[Bašić et al.](https://www.sciencedirect.com/science/article/pii/S0021999117308306)
using [Halada et al., equations 88–89](https://arxiv.org/abs/2509.20056).
For scaled offsets Z and diagonal poly6 weights W, compute
G = (ZᵀWZ)⁻¹ZᵀW and a = w − GᵀZᵀw. Apply G/h to field differences
for the gradient. Scale a by 2d divided by its physical radial second
moment for the Laplacian. This entry point implements sum only. See below for inversion. It does not implement
the newer FIRM trace variant.

Unlike the prescribed planes, free-surface sites lie on the sampled
boundary. The detector checks whether the origin lies strictly inside
the convex hull of local unit directions. Known walls contribute their
outward direction when the reflected center lies inside support.
Small neighborhoods, holes and rough or concave surfaces can cause
misclassification. Inspect op.surface before solving. The target is
pinned directly, without the FIRM activation or kernel-strength rule.

For a partially filled tank, pass the same walls and radius to
ldd_sum(x, h, walls=walls) for inspection and
assemble_poisson(x, f, walls, h, free_surface=0.0) for the solve.
Exposed sites take priority at contact lines. Remaining sites within
h of a wall use constrained GFDM, others use LDD sum. See test_tank in
tests/test_meshless_ldd.py. Use the default free_surface=None for closed
domains with a prescribed value anchor.

For an all-exposed boundary with zero potential, reproduce the interior
relative divergence measurement with the following code.

```python
import numpy as np
from pinneapple_simulation.meshless.ldd import ldd_sum

for d in (2, 3):
    for m in (6, 10, 16):
        x = np.indices((m,)*d).reshape(d, -1).T/(m-1)
        op = ldd_sum(x, 2.5/(m-1))
        v = np.column_stack([
            np.pi*np.cos(np.pi*x[:, k])*np.sin(np.pi*np.delete(x, k, axis=1)).prod(axis=1)
            for k in range(d)])
        u, potential, residual = op.hodge(v)
        inside = ~op.surface
        print(d, m, np.linalg.norm(residual[inside])/np.linalg.norm(op.div(v)[inside]))
```

This is one correction, not an exact orthogonal projection. The discrete
Laplacian differs from div grad. The interior residual is their difference
applied to the potential up to linear solve error. This zero-trace API provides no impermeable-wall
projection or global conservation guarantee is provided.

## Alternative normalizations and impermeable walls

Use ldd(x, h, method="inversion") from the same module for full inversion
(Halada et al., equations 90–93). It fits the diagonal quadratic terms
after removal of the linear part. It can fail for singular stencils and
does not guarantee exact mixed terms. The independent experimental
method="trace_radial" replaces w with w/r² in the corrected sum weights while
retaining the original gradient. It rescales their second moment to
trace 2d. Use trace_radial to reproduce the earlier trace results. Equivalence to the FIRM trace formula is unverified.

For axis-aligned slip walls on sampled sites, op.hodge_walls(v, fixed)
accepts a boolean array of the same shape as v. Mark every constrained
normal component, including both axes at a 2D corner. This equal-mass
least-squares projection removes the row-space component of the discrete
divergence restricted to free columns. It uses the adjoint, not the
zero-trace Poisson solve. It returns velocity, not physical pressure.

## CPU tank regressions

```python
import numpy as np
from pinneapple_simulation.numerical_solvers.tank_sph import tank

for case in ("dam_break", "sloshing", "reservoir"):
    t, x, v = map(np.array, zip(*tank(case)))
    print(case, t[-1], x.shape, x[-1].mean(axis=0),
          np.sqrt(np.mean(np.sum(v[-1]**2, axis=1))))
```

Defaults use SI units, 3600 steps of 0.00035 s, output every 30 steps
and a closed 1.6 by 0.9 m box. The sloshing acceleration is 1.6 sin(3.2t).
The dam starts at 0.45 by 0.70 m. Other cases start at 0.30 m depth.
This separate CPU benchmark uses the repository's Torch kernels, Tait
pressure with no tension, artificial viscosity, short-range contact and
inelastic impacts including the lid. Every 90 steps the same slip projector
uses an SPH divergence with reference volumes and a heuristic density
cutoff (92% of reference) for interior rows. Set project_every=0 to
disable correction. This is not a FIRM pressure solve or activation.

Monitor wall adhesion, residual motion, density errors and timestep
sensitivity. The initially still reservoir settles by about 4.34 mm
(center of mass), with final RMS speed 0.0129 m/s at default settings.
These are numerical regressions without experimental calibration.

## Directional correction and 3D obstacle benchmark

The new method="trace" starts from trace_radial, then uses a local
weighted least-squares correction to enforce zero first moment and
second moment 2I in scaled coordinates. This includes all mixed terms,
unlike scalar normalization. It needs full quadratic rank and costs an
extra local solve. Increase support if the rank check fails. It does
not establish equivalence to FIRM or guarantee positive weights.

For the seeded jittered 11 sites/axis case in test_meshless_barriers,
the relative Laplacian L2 errors on sin(x+2y) and sin(x+2y+3z), including
boundary sites, are respectively 87.44% and 127.50% for trace_radial,
6.04% and 14.05% for trace, 46.43% and 46.41% for sum, and 9.18% and
8.76% for inversion. These are operator errors on one seed.

The following independent WCSPH case uses the Torch 3D kernels, gravity,
Tait pressure clipped at zero, artificial viscosity and short-range
repulsion. It does not use the LDD operator. SI units, spacing 0.06 m,
2400 steps of 0.0006 s, 2340 particles. The vertical obstacles are a
48-sided cylinder approximation, triangular prism and angled baffle.
Contact removes inward velocity and pushes centers to expanded faces.
Corners are mitered and the box is closed. The check below covers
post-step positions only. Wall accumulation and lack of experimental
calibration limit physical interpretation.

```python
from pinneapple_simulation.numerical_solvers.barrier_sph import DX, barriers, faces, release

solids = [faces(*pair) for pair in barriers()]
for t, x, v in release(stride=1):
    for normals, offsets in solids:
        assert (x @ normals.T - offsets).max(axis=1).min() >= DX/2 - 1e-10
```
