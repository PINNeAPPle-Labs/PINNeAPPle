- `pinneapple_data.procedural`: APEBench-style PDE datasets generated on demand instead of downloaded -- periodic
  advection, diffusion, Burgers, KdV, Kuramoto-Sivashinsky, Gray-Scott and Swift-Hohenberg in 1/2/3-D from seeded
  random initial conditions, integrated with the repository's own `ETDRK4` (2/3-dealiased, `x` on the last axis like
  every dense-volume array here). `generate(scenario, seed=..., n=..., dt=...)` is deterministic: the same arguments
  give the same dataset bit for bit, which is what makes a table of runs reproducible without shipping the data.
- `pinneapple_data.procedural.extract_normalized_coefficients_from_difficulty` and `difficulty_from_coefficients`:
  APEBench's normalised difficulty `gamma_j = alpha_j N^j 2^(j-1) D`, `alpha_j = a_j dt / L^j`, in both directions --
  so the same problem can be quoted as one number at any resolution and time step, and `generate(difficulty=...)` sets
  the scenario's coefficients through it.
- `pinneapple_data.procedural.rollout_metrics` / `persistence_rollout`: nRMSE and VRMSE per rollout lead, averaged
  over samples and channels through the definitions `field_metrics` already publishes, with the persistence baseline
  as the reference an emulator has to beat.

The acceptance is numerical and is checked in `tests/pinneapple_data/test_procedural_datasets.py`: the linear
scenarios (advection, diffusion) reproduce the closed-form Fourier solution to 1e-10 in one, two and three
dimensions, against a reference built from the PDE's own dispersion relation rather than from the module. The
cross-check against Exponax trajectories is not in the suite: the cross-validation that exists is on the integrator
(the repository's Kuramoto-Sivashinsky setup agrees with Exponax to round-off), and comparing datasets would put JAX
in the data path.
