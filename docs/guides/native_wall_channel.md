# Native 3D wall-aligned finite-volume channel

This is a first **native numerical solver increment**, not a wrapper around a
third-party CFD executable and not a general industrial qualification. It
complements the existing 3D staggered Stokes, immersed-boundary, LBM,
Taylor–Hood, and 2D thermal-channel modules. It solves low-speed, Newtonian,
constant-property incompressible Navier–Stokes with real nonlinear advection
in a rectangular laboratory channel.

## Public entry point

```python
from pinneapple_simulation.numerical_solvers.native_wall_channel import (
    WallChannelConfig, solve_wall_channel,
)

result = solve_wall_channel(WallChannelConfig(
    shape=(16, 16, 16), lengths_m=(1.0, 1.0, 1.0),
    density_kg_m3=1000.0, viscosity_pa_s=10.0,
    drive_m_s2=(0.001, 0.0, 0.0), duration_s=0.1, steps=50,
))
print(result.velocity_m_s.shape, result.pressure_pa.shape)
print(result.diagnostics["divergence_max_s_inv"].max())
```

Domain x and z are periodic; y=0 and y=H are impermeable stationary no-slip
walls. There is **no inlet/outlet boundary** or outlet flux renormalization.
A uniform imposed streamwise pressure gradient is represented by acceleration
in m/s² (equivalent to force per unit mass); the returned pressure in Pa is
periodic with zero mean and does not include that imposed linear gradient.
The solver accepts exact-shaped face initial velocities and a user callback
returning the three staggered acceleration fields. The callback replaces the
configured drive. Initial divergence projection adjustment is reported.

## Discretization and evidence

Cell pressure and the three velocity components inhabit a staggered MAC
grid. Momentum fluxes are centered on dual-control-volume faces, viscous
fluxes use second differences and no-slip wall ghosts, and face divergence
and pressure gradient are compatible discrete operators. Solve the discrete
pressure Laplacian by Fourier modes in x/z and a cosine transform in y,
with the constant mode removed only after checking the source compatibility.
The projected acceleration is integrated with explicit midpoint RK2. The
solver checks finite state, mass balance (face divergence), momentum update
defect and the pressure-projection tolerance; it does not silently replace
nonconverged or nonfinite states. It rejects CFL > 0.4, diffusion number
2νΔt Σh⁻² > 0.4, and maximum direction-wise cell Reynolds number > 2.
These are conservative laboratory scope screens, not universal nonlinear
stability guarantees. There is no turbulence model.

Snapshots retain each native face component and its coordinates, cell
velocity (face averages), gauge pressure, physical time, Cartesian cell
coordinates, HEX8 nodes/connectivity and SI diagnostics. The duplicate
geometrical end planes in the HEX8 visualization mesh are periodic in the
solver; the staggered x/z face arrays use unique periodic faces. Tangential
wall velocity is imposed by zero-valued midpoint ghost reflection, not
exported as an artificial cell-center value. Each step records max face
divergence, projection relative error, velocity update residual normalized
by max(acceleration, velocity/Δt), discrete energy, convective/viscous/body
force/pressure power and midpoint work-energy defect. The update residual
measures numerical arithmetic closure, not continuum PDE accuracy.

Run the independent analytic validation and export every numerical field:

```bash
PYTHONPATH=src python benchmarks/native_wall_channel/run.py --out wall_channel_evidence
PYTHONPATH=src python benchmarks/native_wall_channel/plot.py --out wall_channel_evidence
```

Manufactured nonzero three-component flow is the curl of two smooth analytic
potentials. Its body forcing comes from exact analytic derivatives in the
continuum equations, not the discrete solver. Joint grid/time refinement
(8³/16³/32³, 16/64/256 steps) reduced cell velocity relative L2
6.06695% → 1.52255% → 0.381039%; staggered face velocity
0.635939% → 0.161126% → 0.0404089%; pressure 6.04234% → 1.53703% →
0.391723%. Maximum face divergence 1.19e-15 s⁻¹. On fixed 16³, 16/32/64
step final velocity discrepancies against 128 steps were 9.51e-8,
2.26e-8, 4.51e-9 relative L2 (temporal self-convergence).

An independent parallel-plate startup solution uses odd sine Fourier modes of
the forced diffusion equation, zero initial velocity and constant uniform
body acceleration. With 8/16/32 wall-normal cells, field errors fell
4.421% → 2.778% → 0.7923%, and flow per unit span errors fell
4.453% → 1.721% → 0.4702%. No crossflow or spurious gauge pressure.
These are manufactured/analytical verification, not experimental validation.

## Limits and next steps

The low-cell-Re restriction, periodic rectangular mesh and fixed walls are
deliberate scope. No arbitrary CAD/mesh, open boundary treatment, higher-order
unstructured flux reconstruction, adaptive mesh/time integration, distributed
solver, multiphase, thermal coupling, LES/RANS or hardware acceleration.
Further verification and independent empirical data are necessary before
commercial engineering use. This API does not grant VeriPhysics approval.
