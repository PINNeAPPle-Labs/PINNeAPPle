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
