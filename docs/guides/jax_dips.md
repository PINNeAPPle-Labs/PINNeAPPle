# Optional JAX-DIPS interface transport reference

[JAX-DIPS upstream](https://github.com/JAX-DIPS/JAX-DIPS) develops differentiable 3D interfacial methods (LGPL-2.1). This bridge independently runs its existing semi-Lagrangian level-set and geometric quadrature modules on a passive dimensionless moving sphere. It is a narrow interface-transport reference for scientific solid/fluid material boundaries, **not** a Poisson trainer, Navier–Stokes solver, full package integration, experimental qualification, or a learned model.

The alternative JAX-FVM finite-volume project uses GPLv3 and has compressible solver scope, outside this bridge. Its separate incompressible periodic spectral solver is not an FVM path. This integration does not vendor or link either project's sources into the PINNeAPPle core.

## Isolated tested setup

Create a user-controlled CPU environment and install from the exact authorized upstream checkout. The upstream 0.2.1 package declares many legacy CUDA/development/other optional requirements; only the dependencies necessary for the tested interface APIs were installed. Full-package `pip check` consequently reports the omitted upstream requirements, and unused APIs are not promised to work. This is an explicitly scoped installation.

```sh
git clone https://github.com/JAX-DIPS/JAX-DIPS.git
git -C JAX-DIPS checkout b9c8a95ee62381d9f4d3d087bb9280706d542ba4
python -m venv .venv-jax-dips
.venv-jax-dips/bin/pip install 'jax==0.6.2' 'jaxlib==0.6.2' 'numpy<3' scipy
.venv-jax-dips/bin/pip install --no-deps ./JAX-DIPS
```

The wrapper requires the pinned source checkout and version metadata and compares every installed Python source file against its counterpart in the checkout (55 verified during replay). No runtime installation, download or fallback happens automatically. Native logs are preserved on failure and the output directory must not already exist.

## API

```python
from pinneapple_simulation.external_solvers.jax_dips import run_jax_dips_reference
report = run_jax_dips_reference(
    "interface-output",
    python="/absolute/path/.venv-jax-dips/bin/python",
    checkout="/absolute/path/JAX-DIPS",
)
```

Equivalent from the host PINNeAPPle environment: `python -m pinneapple_simulation.external_solvers.jax_dips --out interface-output --python /absolute/path/.venv-jax-dips/bin/python --checkout /absolute/path/JAX-DIPS`.

The native solver advects the scalar level set in three spatial dimensions with a prescribed constant translation and no reinitialization. JAX-DIPS cut-cell surface and bulk quadrature calculate interface area and enclosed volume. The independent analytical comparison uses the translated sphere; the radial-flux identity compares the prescribed exact-sphere scalar normal integrand against a volume integral of constant divergence (not a numerical normal or solved flux). The narrowband metric excludes distant boundary extrapolation. Simultaneous space/time refinement is measured, not a separately isolated order-of-convergence claim.

## Actual results

| Grid | Time steps | Final narrowband RMS | Max area relative error | Max volume relative error | Relative volume drift |
|---:|---:|---:|---:|---:|---:|
| 17³ | 8 | 0.00277045 | 5.3972% | 8.9552% | 2.0141% |
| 25³ | 16 | 0.00130564 | 2.2195% | 3.7518% | 0.9312% |
| 33³ | 32 | 0.00075375 | 1.2017% | 2.0479% | 0.5447% |

Fine-grid prescribed radial identity relative discrepancy 0.8462%. Volume is **not** exactly conserved by the semi-Lagrangian algorithm; the observed drift is retained. VeriPhysics **REVIEW**, 18 passing checks, zero failing checks, three not-run categories (measurement, momentum/Poisson solve, surrogate training). Native NPZ archives contain coordinates, actual/exact level-set snapshots and per-cell area/volume, with hashes and ledger checks. Optional native pytest is enabled with `PINNEAPPLE_JAX_DIPS_PYTHON` and `PINNEAPPLE_JAX_DIPS_CHECKOUT`. No physical qualification, CFD speedup or training claim.
