# Explicit CalculiX reference for the canonical elastic box

With a native `ccx` executable available, use:

```python
import pinneapple as pp

sol = pp.solve('linear_elasticity_3d', method='calculix', n=6)
print(sol.predict([[1., .5, .5]]), sol.info)
# Or explicitly opt into CalculiX as the reference backend:
sol = pp.solve('linear_elasticity_3d', method='reference',
               solver_config={'name': 'calculix', 'params': {'n': 6}})
```

The adapter solves the canonical 3D small-strain isotropic elasticity preset in SI,
using C3D8I hex elements, the fixed x-min face, and a constant mapped traction at x-max.
Every loaded quad contributes its area times its traction divided among its four corners,
so edge and corner nodal loads are weighted correctly. Parsed FRD node IDs and coordinates
must correspond to the input mesh. The returned displacement grid refuses extrapolation,
and the clamp reaction check rejects force imbalances greater than the stated tolerance.

For arbitrary geometry and other explicit mechanical studies, use the existing `pp.fea`
workflow. This reference route does not substitute a 3D extrusion for a plane-stress
problem, support other boundary conditions or nonuniform loads, or change the preset's
original solver configuration. Reference data sampling for 3D grids requires the N-D
reference adapter. A missing solver or unsupported problem fails explicitly.

Validation with CalculiX 2.20: for a one-metre axial box with Poisson ratio zero and
1000 Pa uniform axial traction, the closed-form tip displacement is 1000 / 210e9 m;
27 elements reproduce 4.76190e−9 m with relative clamp force imbalance 1.30e−17.
For the default transverse traction, centre tip uz at 3/6/8 cells per axis is
−3.02229e−8 / −3.12926e−8 / −3.15271e−8 m; this is grid-to-grid evidence, not an
analytical cantilever comparison or plant validation. See the optional native tests.
