# Opt-in developing rectangular duct reference

The original `channel_flow_3d` has a product-parabolic inlet, no-slip walls, and only
`dp/dn = 0` at the outlet; this does **not** have a certified reference solver. A periodic,
fully-developed rectangular duct would solve a different problem. The new option retains
the inlet and walls but explicitly changes the outlet to natural viscous-Laplacian traction
`(1/Re) ∂n U − p n = 0`. This is a well-defined open boundary in the mixed weak form and
sets its pressure reference. It is neither full symmetric Cauchy stress nor separate
pointwise prescribed pressure and normal velocity gradient.

Install the optional SciPy/scikit-fem backend:

```bash
python -m pip install 'pinneapple[duct]'
```

```python
import numpy as np
import pinneapple as pp

solution = pp.solve('channel_flow_3d', method='reference',
                    preset_kwargs={'outlet': 'natural_traction'})
assert solution.predict(np.array([[1.0, 0.5, 0.5]])).shape == (1, 4)
print(solution.info['diagnostics'])
```

The solution returns `(u,v,w,p)` and all three named axes, with explicit component
metadata. The same opt-in boundary contract is supported by the PINN compiler. The
reference-data sampler retains all fields rather than silently filling absent ones.

The numerical backend uses Taylor–Hood velocity/pressure (P2/P1) tetrahedral elements,
Picard iteration for convective momentum, and the nonlinear weak momentum and mixed
continuity equations. A failure to converge, non-finite values or excessive global
flux imbalance refuses to produce a reference. The diagnostics include the weak
momentum residual relative to momentum-term norms on unconstrained velocity DOFs,
weak continuity norm, volume RMS of divergence, signed face flux integrals, relative
net flux error, and outlet traction RMS. Finite element natural conditions are imposed
weakly, not claimed exact pointwise. The public regular-grid interpolator introduces
additional error, and the output grid samples the finite element fields four times per
coarse mesh interval.

Only a bounded laminar numerical scope is exposed (positive finite dimensions and
inlet amplitude, `0 < Re <= 100`, and at most 600 tensor subdivisions before tetrahedral
splitting). The default aspect ratio `L=2, H=W=1`, `Re=100`, `Umax=1` is the tested case,
not evidence of accuracy on all admissible parameters. Use mesh/length refinement and
an independent reference before engineering use. The development test measures
signed flux conservation and decreasing volume divergence on refinement. An independent
separated Fourier-series fully-developed square duct solution (with `p=0` and zero
axial velocity derivative at the outlet) validates the distinct analytical limit;
it is not substituted for the developing product-inlet solution.

See `tests/pinneapple_solvers/test_rectangular_duct_fem.py` for reproducible tests.

## Optional external OpenFOAM reference: fixed-pressure outlet

This is a **different** outlet condition, not a second implementation of the
natural-traction FEM boundary. Choose it explicitly:

```python
import numpy as np
import pinneapple as pp

sol = pp.solve(
    "channel_flow_3d", method="reference",
    preset_kwargs={"outlet": "fixed_pressure"},
    solver_config={"params": {"nx": 24, "ny": 12, "nz": 12}},
)
print(sol.predict(np.array([[1.0, 0.5, 0.5]])))  # u,v,w,p
print(sol.info["diagnostics"])
```

Install OpenFOAM separately and source its runtime environment before running
PINNeAPPle; both `blockMesh` and `simpleFoam` must be available on PATH. Tested
with OpenFOAM.com v1912 (Debian trixie package). No OpenFOAM package is bundled
with PINNeAPPle, and other distributions/versions are not yet verified.
The adapter builds a temporary serial case and removes it after execution.
It does not replace a missing executable with an approximate solver.

The explicit PINN and reference outlet are prescribed kinematic pressure
(p=0) and normal velocity derivatives ∂nU=0; they are **not** equivalent to
the FEM condition ν ∂nU − p n=0. The inlet velocity uses the full
product-parabolic function, evaluated at actual face centres discovered from
the generated blockMesh. It is not uniform. All four duct walls are no-slip.
The OpenFOAM pressure field uses the usual fixed-velocity-patch zero-gradient
discretization on inlet/walls. Lengths are metres, velocity m/s, and pressure
kinematic (m²/s², i.e. dynamic pressure divided by density); viscosity is
`1/Re` by the registered PDE convention. Only finite positive lengths and
Umax, 0 < Re ≤ 100, orthogonal uniform hexahedral grids (at most 100,000
cells), and the registered boundary values are supported.

The returned grid contains actual finite-volume cell centres in their
verified coordinate order plus a reconstructed boundary layer. Its velocity
at inlet face centres follows the prescribed profile; the outlet pressure and
wall velocities are exactly zero on grid boundary nodes. The extension of
outlet velocity and inlet/wall pressure is first order (nearest cell); public
off-node interpolation is trilinear, not exact continuous prescribed values.
This field grid is suitable for reference sampling within the documented
scope, but interpolation gradients are **not** the finite-volume fluxes.

A case must report SIMPLE convergence with residualControl p/U = 1e-7
before any reference data is returned. The extracted `phi` is volumetric
face flux, with owner/neighbour oriented accumulation. Global relative net
flux imbalance, summed absolute per-cell flux imbalance and summed absolute
wall flux, each normalized by the inlet flux magnitude, must be ≤ 1e-5.
The measured inlet flux must additionally agree with the midpoint quadrature
of the prescribed inlet to relative 1e-8. The public `Solution.info`
carries both the actual flux diagnostics and the exact continuous inlet
integral (4 U_{max} H W / 9) (not the midpoint approximation).

### Measured OpenFOAM v1912 evidence

Default example (L,H,W)=(2,1,1), Re=100, Umax=1, ν=.01. Steady laminar
developing flow, product inlet, fixed-pressure outlet.

| Cells | SIMPLE iterations | Inlet flux magnitude | Relative quadrature error | Relative net flux imbalance |
|---|---:|---:|---:|---:|
| 12×6×6 |154|.4568758573|2.7971%|1.839e-10|
| 24×12×12 |139|.4475362226|.69565%|3.376e-10|
| 36×18×18 |129|.4458172450|.30888%|3.118e-11|

Exact continuous inlet flux: .4444444444. All wall fluxes zero;
relative local flux imbalance below 5.65e-10. Cell divergence RMS from
signed face flux per cell volume was 6.138e-11, 2.063e-10, 1.905e-10 s⁻¹.

At the same 13×11×11 interior sample locations, with finer-grid field L2
norm as denominator, coarse-to-medium velocity/pressure discrepancies
were 3.9235%/7.9735%, medium-to-fine 1.3011%/1.7511%. These are
mesh-discrepancy estimates, not exact developing-flow errors.

Separately, using an independent fully developed rectangular Fourier
profile (odd terms through 99) as the inlet and exact linear pressure
gradient, relative cell-centre L2 errors for velocity/pressure were
2.5105%/9.6935% at 12×6×6, and .8915%/2.8265% at 24×12×12.
This is a separate exact limit benchmark, not the product-parabolic
developing case. No experimental validation or arbitrary geometry,
turbulence, other Reynolds number range, or alternate outlet contract
is claimed.
