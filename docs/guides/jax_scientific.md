# Scientific JAX package interoperability

The scientific work here is delegated to installed upstream modules; this is
not an implementation of proprietary or undocumented SDKs. All integrations
are optional. The base package imports no JAX scientific dependency from
the new bridge at module import time. The tested package versions are checked
at execution; unsupported versions or missing packages raise, not fall back.

## Available integrations and honest scope

| Project | License / installation | PINNeAPPle role | Evidence |
|---|---|---|---|
| [JAX](https://github.com/jax-ml/jax) | Apache-2.0 | Existing JIT, vmap, autodiff, Torch round-trip (non-differentiable host boundary), JAX PINN backend; new explicit PyTree bridge | New PyTree test |
| [JAX-CFD](https://github.com/google/jax-cfd) | Apache-2.0, separate optional extra | Existing registered 2D periodic MAC solver | Existing tests; not re-run here |
| [JAX-Fluids](https://github.com/tumaer/JAXFLUIDS) | GPL-3.0, separately installed research-only bridge | Existing compressible 1D Sod solver/gradient; see [guide](jaxfluids.md) | Existing work; not re-run here |
| [PhiFlow](https://github.com/tum-pbs/PhiFlow) | MIT, 3.4.0 | **New:** actual JAX MAC velocity advection/diffusion/pressure projection, periodic 2D; was only a grid construction smoke test in Arena | Exact shear decay + spatial refinement |
| [Exponax](https://github.com/Ceyron/exponax) | MIT, 0.2.1 | **New:** native ETDRK4 vorticity stepper and forced Kolmogorov flow (2D periodic nonlinear NS) | Nonlinear short-run spatial/time refinement, energy budget, native derivative audit |
| [FluxFEM](https://github.com/kevin-tofu/fluxfem) | Apache-2.0, 0.3.10 | **New:** native 3D HEX8 elasticity assembly and actual tensile coupon with nodal displacement and quadrature stress export | Exact affine displacement/stress, force balance |
| [JAX-FEM](https://github.com/deepmodeling/jax-fem) | GPL-3.0; upstream README requests contact for commercial use | Investigated candidate only; no bundled runtime or bridge; separate future license/runtime review | Not installed or executed |

Other scientific packages may be integrated using the same native-callable
and host export contract. No unsupported claim is made about all functions
of any library or about an unrelated SDK.

## Installation

Tested Python 3.12 / Linux CPU, JAX and jaxlib 0.8.2, PhiFlow 3.4.0 /
PhiML 1.16.1, Exponax 0.2.1 / Equinox 0.13.8, and FluxFEM 0.3.10.
FluxFEM's distribution requires Python >=3.12,<3.14 and JAX/jaxlib 0.8.2;
its visualization dependencies may conflict with unrelated CAD/VTK stacks.
Use a fresh scientific environment, or install only the needed runtime.
Do not downgrade a production JAX, CAD or GPU environment to run this
experiment. The library's core dependencies are unchanged.

    python3.12 -m venv .venv-jax
    source .venv-jax/bin/activate
    python -m pip install 'jax[cpu]==0.8.2' 'phiflow==3.4.0' 'phiml==1.16.1' 'exponax==0.2.1' 'equinox==0.13.8' 'fluxfem==0.3.10' xarray
    # from source checkout, install normal PINNeAPPle dependencies as appropriate

No third-party source is copied or redistributed. Installed package LICENSE
files were inspected. Runtime functions enable JAX x64 before importing
the providers, matching the precision convention of the existing JAX
backend. PhiFlow uses a scoped PhiML JAX backend, not a NumPy fallback. GPU
execution and other package versions are not tested here.

## Native Exponax flow

    import numpy as np
    from pinneapple_simulation.external_solvers.jax_scientific import (
        run_exponax_vorticity, exponax_vorticity_stepper
    )

    n = 48
    x = np.arange(n) * 2*np.pi/n
    X, Y = np.meshgrid(x, x, indexing="ij")
    w = np.sin(2*X) + np.cos(3*Y) + .3*np.sin(2*X+3*Y) + .2*np.cos(X-4*Y)
    result = run_exponax_vorticity(w, dt=.005, steps=40, viscosity=.01,
                                   injection_mode=4)
    sample = result.to_physical_sample()
    print(sample.state, result.diagnostics)

With no injection_mode, the adapter selects Exponax's unforced 2D vorticity
Navier-Stokes solver. With an integer injection mode, the adapter selects its
Kolmogorov flow stepper with positive sinusoidal forcing in u and negative
or zero linear drag. This version's forcing uses an integer Fourier mode;
the forced adapter restricts the physical domain to length 2π to maintain
the forcing convention. Only even square periodic grids, mean-zero input,
positive viscosity and bounded trajectories are supported. Omega has units
1/s and velocities m/s. No pressure field is fabricated. Actual velocity
is reconstructed by spectral streamfunction inversion, and curl consistency
is verified; unrepresentable Nyquist content fails rather than silently
misstating the field. Reported divergence is a spectral diagnostic.

Use exponax_vorticity_stepper() to obtain the actual native channel-first
(1,n,n) stepper for JAX transformations or custom integration. The finite
host-validated trajectory wrapper does not claim differentiation through
its validation or export calls. Caller remains responsible for resolution
and timestep convergence and the intended application.

## Native PhiFlow

    from phi import flow as p
    from pinneapple_simulation.external_solvers.jax_scientific import run_phiflow_periodic

    result = run_phiflow_periodic(
        lambda x, y: p.math.stack([p.math.sin(y), 0*y], p.channel(vector="x,y")),
        shape=(32,32), viscosity=.1, dt=.02, steps=4
    )
    sample = result.to_physical_sample()

The initializer is evaluated by PhiFlow on actual staggered face coordinates.
Only 2D, fully periodic and initially discretely divergence-free fields are
supported. The bridge advances velocity via upstream semi-Lagrangian
advection, explicit diffusion and pressure projection. The wrapper checks
the explicit diffusion stability bound, native JAX array type, finite
outputs and actual face divergence. Export uses actual cell centres with
separate divergence measured on the native grid. Native projection
pressure is a correction potential and not mislabeled as physical pressure
in the exported fields. Use phiflow_periodic_step() with native periodic
staggered fields; verify stability and convergence if bypassing the wrapper.
A periodic pressure system has a constant gauge nullspace; the provider
emitted rank-deficiency warnings even with rank_deficiency=1 declared.
The warning is not hidden. Its converged divergence and exact shear errors
are reported; no general geometry or turbulence certification is claimed.

## FluxFEM civil elastic coupon

    from pinneapple_simulation.external_solvers.jax_scientific import run_fluxfem_tension

    result = run_fluxfem_tension(elements=(4,2,2), lengths=(1,.2,.2),
                                 young=1000., poisson=.3, traction=1.)
    sample = result.to_physical_sample()
    print(result.diagnostics, result.stress_voigt.shape)

On the three minimum faces, only each face's normal displacement is fixed.
This is not a fully clamped beam. On x=L the prescribed axial traction
produces the exact uniaxial state u=(T/E)x, v=−ν(T/E)y, w=−ν(T/E)z.
Use assemble_fluxfem_elasticity(mesh, young=..., poisson=...) for native
FluxFEM HEX8 matrix/space/constitutive objects with caller-owned loading.
The result carries actual nodal points/connectivity/displacement as well
as actual quadrature stresses [xx,yy,zz,xy,yz,zx]. PhysicalSample exports
nodal structured grid displacement and keeps quadrature stress and
topology separate in extras. SI units: m, Pa, N. Do not interpret the
quadrature fields as nodal or claim all element types are supported by
this adapter.

The bridge uses the actual FluxFEM weak-form assembly, surface force
integration and direct sparse solver. Assembly and stress quadrature are
native JAX; the tested spsolve path is a host direct solve, not an
end-to-end differentiable solve claim. Free-DOF residual and global
reaction force closure are checked. The exact linear patch is an
implementation check, not a non-affine or experimental validation.

## External point models

    import jax.numpy as jnp
    from pinneapple_veriphysics.jax_interop import jax_point_model
    from pinneapple_veriphysics.model_adapter import check_model

    def apply(params, x):
        return jnp.dot(params["w"], x) + params["b"]

    adapter = jax_point_model(
        apply, {"w":jnp.array([2.,3.]), "b":jnp.array(1.)},
        input_names=("x","y"), output_names=("z",),
        units={"x":"1","y":"1","z":"1"},
    )
    report = check_model(adapter, [[.2,.4],[.5,.8]])
    print(report.render())

This binds a fresh snapshot of the explicit array parameter PyTree and
uses the existing from_jax pointwise vmap/jacfwd bridge. This can receive an
actual framework-specific apply function without inferring its model format;
wrong output shapes fail, even when element count happens to agree. The
test uses independent repeated parameter snapshots and an analytic Jacobian
against finite differences. No Flax, Equinox or other model-training
framework integration is claimed merely by adapting a callable. Verification
status is not experimental validation or production authorization.

## Measured CPU evidence

PhiFlow, initial u=sin(y), v=0, ν=.1, t=.08, dt=.02, exact
u=exp(-νt)sin(y), on two square grids:

| grid | Relative L2 velocity vs independent exact solution |
|---|---:|
| 16² | 9.447879e-5 |
| 32² | 1.770992e-5 |

A separate 24² multi-mode nonlinear native PhiFlow step reduced actual face
divergence RMS from .005017755 before projection to 1.059214e-12 afterwards
(nonzero pressure correction max .001468555). This verifies that the
projection actually runs, not merely an exact zero-pressure shear mode.

Exponax forced nonlinear academic run: input from first example, L=2π,
ν=.01, forcing mode 4, amplitude 1, drag -.1, t=.2, dt=.005. This is a
short forced flow relevant to turbulence research, not evidence of
fully developed turbulence, industrial LES or converged DNS at high Re.

| grid | final energy | final enstrophy | max one-step trapezoid energy-balance defect | divergence RMS max |
|---|---:|---:|---:|---:|
| 24² | .0964062631462 | .6488386808434 | 4.644687e-9 | 5.5071e-16 |
| 48² | .0964062642562 | .6488386979998 | 4.644564e-9 | 1.18395e-15 |
| 96² | .0964062642562 | .6488386979998 | 4.644563e-9 | 2.54177e-15 |

Spatial discrepancy of vorticity on coincident points (fine norm as
denominator): 24²→48² 2.126342e-4, 48²→96² 3.488654e-8. Time refinement
at 48² and t=.2: dt .025→.0125 6.740804e-9; .0125→.00625 4.205831e-10.
The energy-budget defect decreased 5.78170e-7→7.24610e-8→9.06914e-9.
Reconstructed vorticity curl discrepancy ≤1.56e-15 in temporal ladder.
Native autodiff of mean squared vorticity in an independent single Fourier
mode agrees with centered finite difference and exact exp(-2νdt) derivative.

FluxFEM, T=1 Pa, E=1000 Pa, ν=.3 and volume 1×.2×.2 m³:

| HEX8 mesh | Relative displacement L2 vs analytic | max absolute stress error Pa | free-DOF relative residual | relative force balance |
|---|---:|---:|---:|---:|
| 2×2×2 | 2.18153e-15 | 2.88658e-15 | 5.01387e-15 | 3.07849e-15 |
| 4×2×2 | 3.87299e-16 | 2.22045e-15 | 4.17736e-15 | 1.59959e-15 |

Applied axial resultant .04 N; reaction −.04 N to rounding.

Reproduce tests using CPU processes separated by backend to limit
compilation/cache memory:

    pytest -q -s tests/test_jax_scientific_bridges.py -k 'not fluxfem and not nontrivial'
    pytest -q -s tests/test_jax_scientific_bridges.py -k nontrivial
    pytest -q -s tests/test_jax_scientific_bridges.py -k fluxfem

The primary non-structural process completed 4 tests; the separate structural
and nonlinear-projection checks each completed 1 test.
An earlier all-in-one run completed the first four tests and was killed
by the cloud memory limit (exit 137). After initializing x64 before
provider import, the independently run structural test passed. Optional
provider tests skip when not installed, but missing-dependency behavior
is independently tested. No whole-repository test suite, GPU benchmark,
commercial qualification, surrogate training or experimental measurement
is claimed here.
