# Native particle simulation examples

Run these small CPU examples directly from the PINNeAPPle repository (Python with the project dependencies, notably NumPy and PyTorch):

```bash
PYTHONPATH=src python examples/particle_methods/run.py --out /tmp/pp-particles
```

Outputs: `checks.json` (named criterion, measured error, units, threshold, pass/fail) and `trajectories.npz` (real computed particle positions or energy series). No downloaded data, learned model, GPU or external solver is required.

| Civil use case / benchmark | Native numerical method | Verification included | Limitation |
| --- | --- | --- | --- |
| Water packet in free flight before impact | WCSPH, DFSPH, ISPH and differentiable SPHParticles | Analytic center-of-mass translation under gravity, finite positive density where available | A tiny packet over 1 ms, no walls; not hydrostatic, free-surface, pressure or divergence convergence validation. Density distribution is wide; DFSPH absolute pressure is not returned. |
| Soft block handling before contact | MLS-MPM/APIC | Analytic free flight | Elastic, no contact; not a material calibration. |
| Stockpile collapse proxy | Geomechanics MLS-MPM/APIC | Bounded normalized runout and low final speed using the established repository test range | Small 2D qualitative comparison; not an engineering-scale landslide or stockpile prediction. |
| Granular contact handling | Hertz DEM | Net momentum conservation in an isolated collision | Idealized two-sphere elastic contact, not a calibrated mill or hopper. |
| Dilute settling in a clarification tank | Lagrangian DEM and granular FluidCoupling | Terminal speed agrees with same drag-correlation force balance | Prescribed liquid, no resolved CFD or experimentally validated drag. Fluid feedback requires a separate coupled carrier solver. |
| Simple molecular material interaction | NVE Lennard-Jones molecular dynamics | Short-run energy drift in reduced units | Pair-potential toy, not atomistic chemical/material qualification. |
| Low-energy ion motion in a laboratory field | Boris particle pusher | Kinetic-energy invariant in uniform magnetic field | Ideal field, no particle feedback; not a self-consistent plasma model. |

## Method map and remaining gaps

- `src/pinneapple_simulation/numerical_solvers/{sph,dfsph,isph}.py` are registered native SPH solvers. A separate differentiable unit-mass SPH lives in `particle_dynamics/particles.py`.
- `particle_dynamics/{mpm,geo_mpm}.py` are native particle/grid MPM implementations, both with affine particle-in-cell (APIC) transfer. APIC transfer within MPM is not a standalone incompressible PIC/FLIP liquid solver; GeoMPM's existing `flip` parameter is not an active FLIP blend.
- `granular/` implements contact materials, rigid granular World, bonds, shapes and carrier-fluid coupling. The separate `numerical_solvers/particles.py` implements one-way Lagrangian settling/suspension with optional stochastic Ornstein–Uhlenbeck velocity fluctuations in prescribed turbulent carrier flow. Those fluctuations are not molecular Brownian diffusion.
- `particle_dynamics/molecular_dynamics.py` uses finite-cutoff Lennard-Jones pair forces with velocity-Verlet and periodic box support. This example is NVE, not a Langevin thermostat.
- `electromagnetics/particles.py` implements trajectories in externally specified fields.
- `external_solvers/worldparticle/` is an adapter, not a native independently verified WorldParticle solver. Native standalone PIC/FLIP and general Brownian/Langevin diffusion were not identified in the audited base revision.

These examples intentionally do not label any outputs as verified surrogates or validated equipment performance. A next industrial stage should add geometry-specific boundaries, convergence, independently measured references, uncertainty and separate held-out operating conditions before model training.

## Interacting process visualizations

Run `PYTHONPATH=src python examples/particle_methods/process_demos.py --out /tmp/pp-process` (also needs matplotlib).
This writes `process_checks.json`, `process_snapshots.npz`, and `process_snapshots.png` showing computed snapshots:

- WCSPH laboratory flume release (30 particles with pair interactions, explicit hard box boundary). The sampled front moves from 0.18 to approximately 0.407 m in 0.25 s; bounds and finite values hold, but density spans 746–1079 kg/m³. This is a coarse qualitative demonstration, not a validated water-front prediction.
- Granular receiving-bin drop (12 spheres with contact). The sampled center-of-mass height falls from 0.073 to 0.0288 m, with up to 12 contacts at sampled frames. At 0.25 s particles are still moving: this is not a settled angle-of-repose or calibrated discharge-rate result.

The measured example outputs from a CPU run are in [results/](results/). The checks are numerical/qualitative and should not be interpreted as an experimental validation or plant-specific design recommendation.
