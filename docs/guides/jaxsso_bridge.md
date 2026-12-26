# JaxSSO: external differentiable beam-frame mechanics

This is an optional bridge to the actual [JaxSSO](https://github.com/GaoyuanWu/JaxSSO)
package by Gaoyuan Wu. The wheel for JaxSSO 1.1.1 declares MIT and includes
the MIT license. The adapter does not copy or bundle upstream code,
install optional packages implicitly, or claim support for every JaxSSO
element or solver.

## Installation and use

The verified runtime is Python 3.12, Linux CPU, JAX/jaxlib 0.8.2,
JaxSSO 1.1.1. Use a separate environment if this conflicts with your
existing CAD/JAX/GPU dependencies. No PINNeAPPle core dependency or
automatic extra has changed.

    python -m pip install 'jaxsso==1.1.1' 'jax[cpu]==0.8.2'

    from pinneapple_simulation.external_solvers.jaxsso_bridge import (
        run_jaxsso_cantilever
    )

    result = run_jaxsso_cantilever(
        elements=4, length=1.5, radius=.04,
        young=70e9, poisson=.33, tip_force_y=-50.
    )
    print(result.displacement_rotation[-1], result.diagnostics)
    sample = result.to_physical_sample()

The actual upstream JaxSSO beam-column element and partitioned dense
solver execute the finite-element problem. The cantilever is a benign
small-deflection circular Euler–Bernoulli beam, fixed at x=0, transverse
tip force along y, linear elastic isotropic material. The benchmark
accepts slender L/r≥20 and |tip displacement|/L≤0.01. No continuum
stress field is synthesized from the beam result.

For other small static beam frames, supply actual nodal coordinates,
beam connectivity and material/section properties:

    from pinneapple_simulation.external_solvers.jaxsso_bridge import (
        run_jaxsso_frame, jaxsso_frame_model
    )

    result = run_jaxsso_frame(nodes, elements, properties, fixed_dofs, loads)
    mesh, params = jaxsso_frame_model(nodes, elements, properties, fixed_dofs, loads)

- nodes: (N,3) finite SI coordinates, 2–100 nodes.
- elements: (M,2) integer beam connectivity, at most 300 elements.
- properties: (M,6) rows [E,G,Iy,Iz,J,A], positive finite values.
- fixed_dofs: flat zero-displacement indices (zero-based, six per node).
- loads: (N,6) nodal forces/moments [Fx,Fy,Fz,Mx,My,Mz], SI.
- Result: native displacement/rotation per node [ux,uy,uz,rx,ry,rz],
  applied nodal loads and support reactions. PhysicalSample includes
  network geometry/connectivity, named nodal fields and the material
  and boundary records. Training-ready array export is tested, but no
  surrogate is trained in this integration.

The wrapper verifies connectivity, constraints, positive-definite/
scaled conditioning of the free stiffness system, finite output,
force/moment equilibrium, free-DOF residual, fixed supports and work/
energy consistency. It refuses an unconstrained frame, unknown package
version or missing runtime. Only the verified linear small-frame path
is exposed here; nonlinear geometry, shells, trusses, arbitrary
prescribed displacements, distributed loads, dynamic analysis,
contact, industrial qualifications and GPU performance are not
covered by this adapter. General callers must establish that their
material/geometry/load falls in small-strain, slender beam theory.

## JAX differentiation

The native upstream PyTree parameters and mesh from jaxsso_frame_model
can be used in JaxSSO's own solver. The host-checked wrapper and
PhysicalSample export are not differentiable; the native path is.

    import jax
    from JaxSSO.functional import fe_solve
    from pinneapple_simulation.external_solvers.jaxsso_bridge import (
        cantilever_arrays, jaxsso_frame_model
    )

    mesh, params = jaxsso_frame_model(*cantilever_arrays(elements=4))

    def tip(alpha):
        scaled = params._replace(
            prop_beamcols=params.prop_beamcols.at[:,:2].multiply(alpha)
        )
        return fe_solve(mesh, scaled, which_solver="dense")[-5]

    print(jax.grad(tip)(1.0))

Actual measured default circular beam derivative with respect to a
uniform E/G multiplier at 1: -3.233624240597133e-5 m. Centered finite
difference -3.233624241683302e-5 m; analytical -3.233624240597238e-5 m.
The native model uses the actual upstream solver, not an analytical
substitute. The closed form is an independent reference only.

## Measured independent reference tests

Analytic static Euler–Bernoulli end-load solution, circular section
I=πr⁴/4:

- u_y(x)=F x²(3L−x)/(6EI)
- rotation_z(x)=F x(2L−x)/(2EI)
- reaction_y=−F, reaction_moment_z=−FL
- strain energy = F u_y(L)/2

| elements | E (GPa) | F (N) | L (m) | radius (m) | actual tip displacement (m) | relative displacement L2 | relative rotation L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 210 | 100 | 1 | .05 | 3.233624240597237e-5 | 2.236e-16 | 2.499e-16 |
| 4 | 70 | -50 | 1.5 | .04 | -3.99663640576746e-4 | 1.549e-15 | 3.543e-15 |
| 8 | 110 | 250 | 2 | .05 | .001234656528228201 | 1.360e-13 | 1.311e-13 |

All three actual numerical cases met the independent support reaction
and energy checks. Relative free-DOF residual ≤6.141e-13, relative
force/moment imbalance ≤2.183e-13. These three conditions are
distinct, not a same-case convergence ladder. Exact agreement is
expected for the Euler–Bernoulli cubic interpolation and tip load.
No measured physical or continuum reference, experimental validation,
production certification or arbitrary-case accuracy is claimed.

Reproduce:

    pytest -q -s tests/test_jaxsso_bridge.py

The optional runtime cases skip when it is absent. The explicit
missing-runtime/invalid-input tests work without the optional package.

## Other solid-mechanics JAX packages

JAX-FEM was investigated separately. The exact PyPI wheel for
jax-fem 0.1.0 contains GPLv3 LICENSE and GPLv3 classifier. Its upstream
[README](https://github.com/deepmodeling/jax-fem) also requests contact
for commercial use. The solver imports PETSc/petsc4py unconditionally,
and mesh/quadrature bring gmsh and Basix. An isolated conda-forge
runtime installation was attempted but stopped while package index
shard retrieval stalled. It was never imported or executed; no
JAX-FEM bridge is implemented or verified by this change. A future
research-only external process should keep its runtime separately
installed and obtain appropriate license/commercial-use review before
distribution or commercial use. No JAX-FEM source/runtime is bundled.

The existing FluxFEM integration covers a different, 3D solid HEX8
patch benchmark; JaxSSO adds a native differentiable beam-frame
interface. These are not interchangeable discretizations.
