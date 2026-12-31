# Research pilot: 3D density-based modal optimization

This pilot is a new 3D design-problem adapter for the existing `pinneapple_design.topology.optimize` driver. It uses ordinary small-strain isotropic Hex8 elasticity, consistent structural mass, optional fixed translational nodal masses, SIMP stiffness interpolation and linear mass interpolation. Frequencies are computed from constrained generalized eigenpairs. The scalar objective is the negative smooth minimum of fixed-scale eigenvalues over a retained mode set. The gradient includes both stiffness and mass derivatives.

Example: a generic bench support block, not a physical qualification or a production design.

```python
import numpy as np
from pinneapple_design.topology.modal3d import Hex8Grid, ModalDensity3D
from pinneapple_design.topology.driver import optimize
from pinneapple_design.topology.filters import DensityFilter

grid = Hex8Grid((4, 2, 2), (.02, .02, .02))  # metres
fixed = (3 * np.flatnonzero(grid.nodes[:, 0] == 0)[:, None]
         + np.arange(3)).ravel()
solid = grid.centroids[:, 0] < .02
void = np.zeros(grid.n_el, bool)
void[9] = True
masses = np.zeros(grid.n_nodes)
masses[-1] = .008  # kg, fixed translational nodal mass

p = ModalDensity3D(grid, 70e9, .32, 2700., fixed,
    fixed_solid=solid, fixed_void=void, n_modes=3,
    nodal_masses=masses)
volfrac = p.design_volfrac(.55)
filt = DensityFilter(p.centroids, .025, p.volumes)
x = np.full(p.n, volfrac)
p.evaluate(x)
print(p.last["frequencies_hz"])
res = optimize(p, volfrac, optimizer="mma", filt=filt,
               max_iter=12, tol=.001, move=.1, x0=x)
print(p.last["frequencies_hz"], p.full_density(res.x_phys).mean())
```

In the tiny 16-cell, 45-node numerical pilot, fundamental frequency changed from 2510.56 Hz to 3589.57 Hz (+42.98%), with a total nominal volume fraction of 0.549808 (target 0.55). The actual optimization remained continuous-density; this is not a manufacturable extracted solid, physical experiment or certification. The other retained modes moved 2723.40→3847.67 and 4257.92→4834.81 Hz. The maximum reported generalized modal residual was 2.98e−13. The solution used approximately 0.12 s of one-core local optimizer time. These are one-machine coarse-grid observations.

### Boundaries and limitations

- Use MMA rather than OC because modal objectives need not have monotone sensitivities.
- The filter operates on active cell centroids only; immutable masks do not enter the optimizer variables and cannot be modified by the filter or projection. Convert the total nominal material fraction to its active-domain equivalent before calling the existing driver.
- A fixed void is an ersatz low-stiffness/low-mass numerical region, not a removed physical element. Actual nominal material fraction excludes its artificial mass floor.
- Closely/repeated eigenvalues are smoothly aggregated only if the full cluster is included; the adapter rejects a cluster crossing the retained-mode boundary. Underconstrained rigid motion is rejected.
- No low-density spurious-mode rejection, robust uncertainty over material/loads, geometrical CAD extraction or smoothing, exact machined minimum wall, stress/fatigue/buckling/contact or physical experimental validation is implied. The matrix size and sparse factorization memory must be measured before increasing mesh resolution. The user must perform mesh, design and manufacturing verification independently.
- The API is a research pilot on structured Hex8 grids for generic civil supports. Its numerical tests cover consistent mass and translation invariance, finite-difference sensitivities, sparse/dense agreement, fixed masks and nominal budget, integration with the real driver, invalid geometry/masks, mode clusters and rigid motion rejection.
