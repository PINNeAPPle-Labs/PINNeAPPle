# Civil ship side-shell plate structural FEA

An isolated rectangular plating bay between **idealized** frame/stiffener
edge supports, under static hydrostatic gauge pressure on its outer side.
This is a small civilian vessel service-load example, not a whole-hull
structural model or a certified design.

    python examples/civil_hull_panel/run.py --out runs/hull-panel --backend both --lpm-dataset

The example explicitly selects PINNeAPPle SolidFEM or native CalculiX
(requires installed ccx). Both use identical geometry, hexahedral mesh and
consistently integrated loads; no solver substitution is implicit. Options
--length, --height, --thickness, --depth-top and --cells nx ny nz configure
SI geometry, immersion and resolution. Each cell count must be even and
at least two. Choose a new output directory for each run.

## Mechanics

Local x is horizontal, y vertically upward and z the outward plate normal.
The outer +z face sees hydrostatic gauge pressure p(y) =
rho_water g (depth_top + height/2 − y), applied inward. The nodal force is
integrated by 2×2 Gauss quadrature over every actual outer-face Q1
quadrilateral. Constant and first pressure moments are checked
independently. All four edges have zero transverse displacement; two
mid-surface points remove in-plane rigid translations and rotation
without fully clamping the edges. Actual stiffeners, welds, corrosion,
hull curvature, global bending, live loads, self-weight, internal/cargo
pressure, fatigue, buckling and plasticity are not modeled. This is
explicitly **linear isotropic elastic** with a small-deflection indicator.

The library's own incompatible-mode C3D8I SolidFEM and native CalculiX
2.20 C3D8I produce full 3D displacement, extrapolated/averaged nodal
stress (xx,yy,zz,xy,yz,zx), von Mises, applied nodal force and support
reaction. Native result node IDs, coordinates and components are
verified before comparison. Force equilibrium must pass. Singular local
support stresses should not be used as class or allowable utilization
evidence.

The independent reference is the simply-supported Kirchhoff-Love thin
plate Navier series at the centre. For affine hydrostatic pressure the
antisymmetric component contributes zero centre deflection by symmetry,
so the analytical centre series uses mean pressure. Thin-plate theory
is approximate for a 3D solid, and is only reported in its declared
thin, small-deflection scope; it does not validate the full stress field.

## Actual numerical results

Panel 1.2 m × 0.6 m × 0.02 m, top depth 2 m, water density 1025 kg/m³,
E=210 GPa, nu=.3. Native pressure rises from 20.1036 to 26.1347 kPa;
resultant 16.64581 kN inward. Independent centre reference 0.19726174 mm.

| Mesh | SolidFEM centre [mm] | CalculiX centre [mm] | Relative displacement L2 | Relative stress L2 |
|---|---:|---:|---:|---:|
| 6×4×2 | 0.13989055 | 0.139891 | 1.322e-6 | 2.252e-5 |
| 12×8×2 | 0.19204451 | 0.192045 | 1.968e-6 | 2.290e-5 |
| 24×16×4 | 0.19816059 | 0.198161 | 1.683e-6 | 3.321e-5 |

Fine SolidFEM centre is 0.456% above the independent thin-plate
approximation; centre change from medium to fine 3.09%. Observed
convergence, not a rigorous mesh-independence bound. Relative force balance
≤1.417e-10 internal, ≤3.616e-6 native across three actual matched runs.
Medium mesh maximum nodal von Mises about 10.66 MPa: a field diagnostic,
not an allowable stress decision. No experimental, full-ship or classification
compliance claim.

## Data and design-space workflows

The output fields.npz retains node coordinates [m], 0-based hexahedra,
displacement [m], stress and von Mises [Pa], forces and reactions [N],
and support mask. evidence.json retains inputs, solver diagnostics, field
units and SHA-256. The native strict solver input/log/FRD and manifest stay
in native/. A result can return an existing PhysicalSample via to_upd().

    from pinneapple_simulation.naval.hull_panel import HullPanel, solve_hull_panel
    p = solve_hull_panel(HullPanel(), backend="solidfem")
    sample = p.to_upd()

The optional LPM dataset uses actual solved boundary face centres and
outward normals as geometry input, actual query nodes with ux, uy, uz [m]
and von Mises [Pa] as numerical target fields. No surrogate inference or
synthetic substitution during generation.

    import pinneapple as pp
    from pinneapple_simulation.naval.hull_panel import (
        hull_panel_lpm_case, hull_panel_lpm_problem,
    )
    problem = hull_panel_lpm_problem(backend="solidfem")
    pp.lpm.generate_dataset(problem, "runs/hull-lpm-dataset",
        n_geometries=2, conditions_per_geometry=2, seed=42,
        simulate=lambda spec: hull_panel_lpm_case(spec, cells=(6,4,2)))

Actual smoke run: four solved designs, two geometry IDs with two operating
points each, no failures/rejections, 88 surface samples and 105 query nodes
per design, four fields, manifest and hashes. No LPM training or accuracy
claim. Further geometry populations, discretization checks, held-out
conditions and appropriate industrial validation are required.
