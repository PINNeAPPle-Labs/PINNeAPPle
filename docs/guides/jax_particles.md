# Optional JAX particle scientific references

These new bridges run upstream scientific libraries through explicit isolated CPU Python executables. They are separate from Arena's existing JAX-MD zero-displacement import/shift smoke. The host never installs packages or fetches sources, and a missing or failing runtime is an error, not a fallback simulation. Existing solver APIs and core dependencies are unchanged.

## Runtime setup

[JAX-MD](https://github.com/jax-md/jax-md) is Apache-2.0 licensed. Use a fresh Python 3.12 virtual environment, not the core PINNeAPPle environment:

```sh
python -m venv .venv-jax-md
.venv-jax-md/bin/pip install 'jax-md==0.2.29' 'jax==0.6.2' 'jaxlib==0.6.2' 'flax==0.10.7' 'optax==0.2.5' 'orbax-checkpoint==0.11.13'
```

The unpinned latest dependency resolver was observed to fail importing Flax (JAX private registry import); this tested version matrix resolves that incompatibility. No GPU acceleration is implied.

[JAX-SPH](https://jax-sph.readthedocs.io/en/stable/index.html) is MIT-licensed ([official repository](https://github.com/tumaer/jax-sph)). The package index available during this test did not provide a distribution, so the exact official checkout is required explicitly, using user-authorized package setup:

```sh
git clone https://github.com/tumaer/jax-sph.git
git -C jax-sph checkout 808f87489e2d4d1f39efa69709fda45118d8f7f3
python -m venv .venv-jax-sph
.venv-jax-sph/bin/pip install 'jax==0.6.2' 'jaxlib==0.6.2' ./jax-sph
```

The source declares version 0.1.0. The adapter requires that exact commit and clean selected source files; it does not vendor the upstream code. Install and run only trusted, authorized source.

## Public API and CLI

From the PINNeAPPle environment:

```python
from pinneapple_simulation.external_solvers.jax_particles import (
    run_jax_md_reference, run_jax_sph_reference,
)
md = run_jax_md_reference("md-output", python="/absolute/path/.venv-jax-md/bin/python")
sph = run_jax_sph_reference("sph-output", checkout="/absolute/path/jax-sph",
                            python="/absolute/path/.venv-jax-sph/bin/python")
```

Alternatively use `python -m pinneapple_simulation.external_solvers.jax_particles md --python /absolute/path/.venv-jax-md/bin/python --out md-output` and `sph --python /absolute/path/.venv-jax-sph/bin/python --checkout /absolute/path/jax-sph --out sph-output`. Each destination must not exist. Native logs, arrays, per-run config and SHA-256 artifact manifest and VeriPhysics checks are preserved. A failure preserves its log but creates no synthetic result.

## Numerical scope and observed results

- **JAX-MD:** actual upstream NVE velocity Verlet and upstream spring bond energy, a dimensionless inert symmetric pair with independent closed-form oscillator reference. 100/200/400 steps: maximum position errors 1.00903e-5, 2.51948e-6, 6.27297e-7; force discrepancy 2.776e-17; maximum relative energy drift 3.99954e-4, 9.99915e-5, 2.499998e-5. Zero net momentum/center drift in this symmetric test. VeriPhysics REVIEW: 17 pass, 0 fail, 2 not run.
- **JAX-SPH:** upstream standard WCSPH Taylor-Green periodic mathematical viscous benchmark, 100/400/1600 particles, five H5 states per case. Actual mass constant, momentum norm ≤4.821e-17, density 0.9892–1.0153, maximum relative velocity L2 error 5.22% against independent incompressible analytical solution. The 1600-particle final kinetic energy is 0.23460747 versus continuous analytical 0.23460439. The native upstream `traj_k` filename is written *after* k+1 steps; normalized time uses that actual saved time. End times differ by one timestep between grids, and final velocity errors are nonmonotonic, so no formal mesh-convergence claim is made. VeriPhysics REVIEW: 15 pass, 0 fail, 2 not run.

Both are short dimensionless reference studies, not measured materials/fluid experiments, physical certification, actual hardware, learned models, or unrestricted design tools. Native WCSPH density and pressure are approximate; kinetic energy is dissipative, not an NVE conservation assertion. No speedup claim is made. Optional focused tests use `PINNEAPPLE_JAX_MD_PYTHON`, `PINNEAPPLE_JAX_SPH_PYTHON` and `PINNEAPPLE_JAX_SPH_CHECKOUT`.
