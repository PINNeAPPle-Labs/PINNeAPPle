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

Use convex 2D domains with known supporting lines and enough independent
neighbors. Supply wall data extended past vertices for projections and
images. Flux means outward derivative. Pure Neumann, interfaces, concavities,
automatic free surfaces and time evolution are unsupported. Local rank
checks do not guarantee global stability or conservation.
