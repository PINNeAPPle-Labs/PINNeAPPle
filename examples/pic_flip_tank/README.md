# Experimental 2-D MAC PIC/FLIP water-column release

A separate native particle/grid method for an inviscid incompressible liquid in a rectangular tank, not the existing SPH, DFSPH, MPM or Eulerian free-surface solver.

```python
from pinneapple_simulation.numerical_solvers import PICFLIP2D, PICFLIPConfig

config = PICFLIPConfig(nx=30, ny=20, dx=0.04, flip_ratio=0.95)
sim = PICFLIP2D.rectangle(config, width_cells=9, height_cells=13)
sim.advance(0.3)
print(sim.history[-1])
# sim.positions, sim.velocities, sim.pressure
```

Run the reproducible demo:

```sh
python examples/pic_flip_tank/run.py --out /tmp/pic_flip_tank
pytest tests/pinneapple_solvers/test_pic_flip.py
```

The run exports a particle scatter plot from actual computed trajectories, compact NPZ snapshots, and numerical diagnostics JSON. The pressure field corresponds to the last projection before particle advection. The grid faces are staggered. Bilinear weights sum to one on each component face grid; mass and momentum are deposited before wall velocity enforcement. The pressure solve sets the air-cell centers to atmospheric gauge pressure and omits solid neighbors (free-slip, no normal velocity). PIC transfers the projected grid velocity; FLIP transfers the grid velocity increment to the old particle velocity. `flip_ratio=0` is PIC, `1` is FLIP, otherwise their mixture. Midpoint grid advection and a CFL-controlled substep are used.

The tests independently check divergence after random MAC projection, hydrostatic pressure in a flat half-filled tank, grid refinement (first-order pressure bias from identifying the surface at air-cell centers), still fluid at hydrostatic equilibrium, P2G conservation before walls, PIC/FLIP damping difference, and mass/containment/divergence/CFL during a release. The mass per particle is constant in a unit-depth extrusion; occupied-cell count is a marker, not a conservative volume reconstruction. Particle momentum may change through gravity, wall reactions, and numerical transfer; no global momentum-conservation claim applies to a bounded tank.

**Scope:** 2-D, uniform square grid, constant density and gravity, inviscid, single liquid with empty atmospheric air, fixed rectangular free-slip walls. No APIC, viscosity, surface tension, air inertia, complex solids, contact angle, adaptive grid, reseeding, or 3-D support. Particle clustering/holes and first-order interface location limit long-time and coarse-grid accuracy. Fully filled tanks are refused (the pressure reference would need a different contract). The demo is not a quantitative experimental dam-break validation or an industrial sizing recommendation.
