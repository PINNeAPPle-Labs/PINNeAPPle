# JAX against PyTorch: parity, accuracy and cost

Python 3.11.16 on macOS-26.5.2-arm64-arm-64bit (arm64); torch 2.15.0, jax 0.10.2 (jaxlib 0.10.2), numpy 2.4.6. Budget: {'n_collocation': 512, 'hidden_dim': 32, 'n_layers': 3, 'epochs': 300}, seed 0.

## 1. Parity: the same network on both engines (float64)

One parameter tree, one set of collocation and condition points, one residual written once. A number here is a claim about arithmetic, not about training: it should be at round-off.

| case | worst relative difference | tolerance | verdict |
|---|---|---|---|
| 01 heat_1d | 6.08e-16 | 1.00e-08 | AGREES |
| 02 heat_2d | 4.47e-16 | 1.00e-08 | AGREES |
| 03 burgers_1d | 7.61e-16 | 1.00e-08 | AGREES |

## 2. Accuracy at the protocol budget, against the closed form

Each engine as it ships (torch trains the registry MLP, JAX a tanh stack), one seed. In-domain is the training window; extrapolation is outside it, and is the number that matters to a user.

| case | engine | in-domain rel. L2 | extrapolation rel. L2 | s/epoch | parameters |
|---|---|---|---|---|---|
| 01 | pytorch | 0.003 | 0.535 | 0.018 | 6305 |
| 01 | jax | 0.012 | 0.599 | 0.108 | 4289 |
| 02 | pytorch | 0.023 | 0.776 | 0.036 | 6305 |
| 02 | jax | 0.074 | 1.161 | 0.101 | 4321 |
| 03 | pytorch | 0.157 | 0.794 | 0.018 | 6305 |
| 03 | jax | 0.200 | 1.132 | 0.099 | 4289 |

## 3. Cost at equal epochs, alternating measurements

Seconds per epoch, steady state. `first call` is what the JAX compilation costs once; it is amortised over a long run and not over a short one.

| case | path | s/epoch | × slower than the fastest |
|---|---|---|---|
| 01 | torch | 0.0328 | 1.00 |
| 01 | jax_jit | 0.1356 | 4.13 |
| 01 | jax_eager | 0.5818 | 17.73 |
| 01 | jax first call (compile) | 2.3229 s total | -- |
| 02 | torch | 0.0335 | 1.00 |
| 02 | jax_jit | 0.1125 | 3.35 |
| 02 | jax_eager | 0.3071 | 9.15 |
| 02 | jax first call (compile) | 2.2648 s total | -- |
| 03 | torch | 0.0243 | 1.00 |
| 03 | jax_jit | 0.1045 | 4.30 |
| 03 | jax_eager | 0.2065 | 8.49 |
| 03 | jax first call (compile) | 3.1751 s total | -- |

## What these numbers do not say

* The accuracy rows compare **engines**, not implementations: the two backends build different networks, so a gap there is architecture plus optimiser, and the parity table is the only place where the two compute the same function.
* Timings are this machine's. They are published with the versions and the budget so that a reader can tell a slow host from a slow engine; no row claims a number for another machine.
* One seed. The published multi-seed numbers are in `benchmarks/cases/results.json` and `docs/benchmark_cases.md`, at the protocol's three seeds; this file exists to compare engines, and a variance study across engines is a different (longer) run.
