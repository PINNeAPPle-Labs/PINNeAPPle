# Physics in latent space: three models, and the residual that reaches them

PINNeAPPle had latent models and it had physics-informed networks, but nothing joined the two: no way to train or
regularise a model whose state is a *code* — an autoencoder bottleneck, a set of node features on a mesh, a vector of
ROM coefficients — with the governing equation. Issue
[#472](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/472) asked for the three cases where that gap bites, and
this page is what each one measured against its own data-only baseline at the same budget.

Everything here reuses what the library already had. There is no second autoencoder, no second mesh graph network, no
second reduced-order model and no second symbolic compiler: the pieces are
`pinneapple_neural.architectures.autoencoders`, `...graphnn`, `...rom`, `pinneapple_physics.symbolic_pde` and the
model registry, wired together by one small layer that knows how to score a residual on something a model decoded.

```python
from pinneapple_neural.architectures.latent_physics import (
    GridResidual, LatentPINN, MeshLaplacianResidual, PhysicsInformedMeshGraphNet,
    anchor_condition, fit_autoencoder, fit_latent_pinn, search_latent_code, value_condition,
)
from pinneapple_neural.architectures.rom import fit_physics_informed_rom
```

The reference for the first piece is Taufik & Alkhalifah, *LatentPINNs: Generative physics-informed neural networks via
a latent representation learning*, [arXiv:2305.07671](https://arxiv.org/abs/2305.07671) (2023). Their first stage is a
latent diffusion model; here it is an autoencoder, which is what `pinneapple_neural.architectures.autoencoders` gives,
and the same two-stage recipe: learn the code of the input family, then train the trunk on the residual over codes.

The numbers below were measured on the CPU with `torch.set_num_threads(1)`, in the configurations
`tests/pinneapple_neural/test_latent_physics.py` uses; the two tables the file does not assert (the 6000-epoch
budget, and the noisy-snapshot regime of item 3) were run from the same code with the budgets stated beside them.

## The residual layer

Three surfaces, one idea: the residual is evaluated **after** the decoder, on the field the code produces, so the
gradient reaches the latent state.

| Surface | For | How derivatives are taken |
|---|---|---|
| `GridResidual(pde, field, border=1)` | a field decoded onto a structured grid (a ROM trajectory) | `SymbolicPDE.to_grid_residual_fn` — the finite-difference or spectral backend, on the whole trajectory at once |
| `MeshLaplacianResidual(normalize=False, scale=None)` | a field decoded onto mesh nodes (a graph network's output) | `mesh_laplacian`, edge differences summed with the same `scatter_add` `MeshGraphNet` uses |
| `SymbolicPDE.to_residual_fn(model)` | a PINN that takes `(x, t, z)` | autograd through the trunk at scattered collocation points |

`anchor_condition(coords, decode)` and `value_condition(coords, values)` are the two `ResidualTarget`s that pin a code
to an instance: without one, a residual-only loss is free to ignore the code and settle on `u = 0`.

Both residual classes can be normalised, because a squared residual is in whatever units the equation is written in
and a bare weight on it is a number nobody can choose: `scale=<number>` divides by a value the caller measured (the
mean square of the source term, say — the term then reads as the fraction of the source the field fails to explain),
and `normalize=True` divides by the first call's value and keeps that divisor fixed.

### Known-answer check before anything is trained on it

The heat equation `u_t = 0.1 u_xx` on `x, t ∈ [0,1]` with `u(0) = u(1) = 0` and `u(x,0) = sin(πx) + 0.6 sin(2πx)` has
the closed form `Σ c_m exp(-0.1 m²π²t) sin(mπx)`. On a 32 × 40 interior grid:

| check | measured |
|---|---|
| RMS residual of the **exact** solution, finite-difference backend | `3.9e-3`, i.e. `2.9e-3` of the term scale `0.1 π² max\|u\|` — the floor is the time stencil's own truncation, `O(dt²)` |
| RMS residual of the same field with a 2 % perturbation | `5.6`, `1440×` the above |
| graph Laplacian of `sin(πx) sin(πy)` against the 5-point stencil on a 17 × 17 mesh | agree to `6e-5` absolute, on stencil values of order `20` — float32 accumulation over about a thousand edges, i.e. round-off |
| the same against the *continuous* Laplacian | `0.32 %` — the `O(h²)` truncation of the 5-point stencil, which is why the residual is a regulariser and not a solver |

## 1. LatentPINN — the residual over a distribution of codes

**Case.** The same heat equation, but as a *family*: the initial condition is a random sum of the first four sine
modes, `c ~ N(0, diag(1, 0.6, 0.45, 0.35))`, and the varying input the autoencoder sees is that initial condition
sampled at 32 interior points. Four modes, four latent numbers.

**Stage 1.** `fit_autoencoder` on 512 draws, 400 epochs: the autoencoder reproduces the input to **1.7 %** relative.

**Stage 2.** The trunk takes `(x, t, z)` and is trained on the residual at 256 collocation points per step, over 8
codes per step, with the anchor at `t = 0` (the decoded input) and the zero Dirichlet condition on the two walls. The
encoder is frozen: a residual loss lets an encoder trained jointly with the trunk collapse every instance onto the
loss's trivial minimiser.

**The comparison.** The baseline is the same model — same encoder, same trunk, same optimiser, same epochs, the same
collocation points and the same number of instances per step — trained on the closed-form solution sampled at exactly
those points instead of on the residual. That is the whole difference between the two runs, and it is the difference
that matters: the physics run never sees a solution of the PDE.

Error is the relative L2 of `LatentPINN.solve` (encode the input, predict) against the closed form, on instances that
were never trained on.

| run | budget | held-out relative L2 |
|---|---|---|
| physics-informed, weight 0.1 | 1500 epochs, 8 instances per step, 8 held out | `0.238` mean, `0.186` median, `0.497` worst |
| data-only baseline | identical in everything but the loss | `0.290` mean, `0.218` median, `0.541` worst |
| physics-informed, weight 0.1 / 0.3 | 6000 epochs, 3 seeds, 16 instances on a 41 × 41 grid | `0.152` / `0.137` (mean); per seed `0.245/0.094/0.115` and `0.111/0.172/0.127` |
| data-only baseline | 6000 epochs, 3 seeds, same evaluation | `0.148` (mean); per seed `0.138/0.157/0.148` |

**What it says.** At a budget where both have converged, the residual-trained model is level with the supervised one —
`0.137` to `0.152` against `0.148` over three seeds — while needing no solution data at all. At half that budget it is
ahead (`0.238` against `0.290`, and on the worst instance `0.497` against `0.541`), because the equation is the
stronger prior when there is less of everything. The honest summary: **this buys the absence of a solver in the loop,
not accuracy.**

**The inverse problem.** With the trunk and the decoder frozen, the only unknown in
`min_z ‖ model(coords, z) − observations ‖²` is a four-number code, whatever the size of the field.
`search_latent_code` fits it from 900 observations of one held-out instance (three random starts, 250 Adam steps) and
decodes it back to the input:

| quantity | measured |
|---|---|
| residual at the observations | `1.7e-3` |
| recovered initial condition, relative L2 against the true one | `0.33` |

The recovery is bounded by the forward model's own error (about 20 % on a held-out instance), not by the search: more
starts and more steps do not improve it.

## 2. Physics-informed MeshGraphNet — the residual on the decoded node field

**Case.** `∇²u = f` on the unit square with `u = a sin(πx) sin(πy)`, zero Dirichlet data and `f = -2π²u`: the source
scales with the instance, the shape does not. The mesh is a 9 × 9 grid as a graph (81 nodes, 49 interior), the node
feature is the amplitude `a`, and the network is `MeshGraphNet` with `hidden_dim=24`, three message-passing rounds and
a one-hidden-layer MLP decoder.

**The two runs.** `PhysicsInformedMeshGraphNet(weight=0)` is the data-only baseline, and it is the same class: same
parameters, same initialisation, same optimiser, same schedule, same batches. `weight=1e-2` adds the Poisson residual
of the decoded field, scored on the interior nodes and normalised by the mean square of the source
(`scale=127.2`), so the weight is dimensionless. Data: the full field on three amplitudes (0.5, 0.75, 1.0), 400 Adam
steps at `lr=1e-2` with exponential decay, plus the zero Dirichlet term the baseline also gets.

Held-out relative L2, mean over two seeds:

| amplitude | data-only | physics-informed, weight 1e-2 |
|---|---|---|
| 0.625 (inside the training box) | `0.249` | `0.208` |
| 1.0 (trained on) | `0.270` | `0.209` |
| 1.25 (outside the training box) | `0.297` | `0.252` |

**Where the gain comes from.** Per seed, the data-only run is `0.321 / 0.354 / 0.379` or
`0.176 / 0.185 / 0.215` — the same code and the same budget either train well or do not. The residual run is
`0.216 / 0.212 / 0.257` and `0.199 / 0.206 / 0.247`: it is worse than a lucky baseline seed and much better than an
unlucky one, which is what a physics prior is for. The mean improves on every amplitude, and the worst case shrinks
most.

**The weight matters, and the sweep is short.** At 600 steps and three seeds (same mesh, same data):

| weight on the normalised residual | 0.625 | 1.0 | 1.25 |
|---|---|---|---|
| 0 (data-only) | `0.224` | `0.237` | `0.257` |
| 1e-2 | `0.125` | `0.119` | `0.191` |
| 3e-2 | `0.180` | `0.154` | `0.249` |
| 1e-1 | `0.254` | `0.251` | `0.293` |

Small weights help, large ones hurt: the residual is a smoothness constraint at the scale of the mesh, and at high
weight it squeezes out exactly the node-to-node variation the data needs. Training this model on the residual *alone*
(a Dirichlet term plus the equation, no data) does not converge to the solution in any budget tried here — it plateaus
around 30 % error — which is the honest reason this is described as a regulariser and not as a solver.

## 3. The residual on latent ROM dynamics — and why it does not pay off here

**Case.** The same heat equation, one instance, 40 snapshots on 32 interior points with `dt = 0.05`. `POD(r=2,
center=False)` captures it exactly; the latent dynamics are fitted with `OperatorInference` in two kinds — `"pod"`, a
linear uncentred map, and `"opinf"`, the quadratic operator — and then refined by gradient descent on

```
mse(latent trajectory, data) + weight * mean square PDE residual of the decoded trajectory
```

with the residual from `GridResidual` and the same `SymbolicPDE` the field solvers use.

| kind | data-only | refined (weight 1e-2) | ratio |
|---|---|---|---|
| `pod` | `1.5e-6` | `3.5e-5` | `23.8×` worse |
| `opinf` | `7.8e-5` | `7.3e-5` | `0.93×`, i.e. 7 % better |

**The finding: on a case the data resolves, the residual does not improve the ROM.** The 7 % the quadratic operator
gained is not the term working as advertised, it is a data-only fit already at `1e-5` being nudged. Neither half is a
bug in the machinery — the refined operator *does* move towards the equation, and the decoded trajectory's residual
drops — but the trajectory error does not follow, for two reasons:

* the error is the **POD projection's**, and refining the operator cannot touch the basis. Truncating a three-mode
  solution to `r = 2` leaves a `3.6 %` projection error that no operator change can remove; refined and data-only
  trajectories then sit at the same floor (measured `0.99×` on that case).
* where the data *does* determine the operator, the data is the **more accurate constraint**: the least-squares fit to
  40 exact snapshots reaches `1e-6` relative, while the finite-difference residual carries its own time-stencil
  truncation of about `1e-3`. Adding a less accurate equation to a more accurate data fit can only pull it away, which
  is what the `24×` on the linear path is.

**The regime where it did earn its keep** is noisy snapshots and an operator the data leaves unstable, and it is
reported here rather than asserted in the test, because it is sensitive to both the weight and the optimiser budget.
Two modes, `dt = 0.05`, snapshots with 2 % noise of the field's standard deviation, 20 time levels, quadratic
`OpInf`, 200 Adam steps: the data-only operator diverges (relative L2 `1.40` — worse than predicting zero), extra
Adam steps on the data term alone already recover it to `0.60`, and the residual at weight `1e-2` takes it to
`0.085`. Neighbouring weights give `0.43` to `0.62`, and a different epoch count can move the answer by an order of
magnitude: `pinneapple_neural.architectures.rom.fit_physics_informed_rom` exposes the machinery, and a user with
noisy snapshots should sweep the weight and the budget on their own case rather than trust this number.

## What is not claimed

* None of this is a validated method in the sense `pinneapple_catalog` uses: these are closed-form comparisons at
  equal budget on small problems, not a validation case with a decision.
* The LatentPINN reproduction is the *architecture recipe* of arXiv:2305.07671, not its Eikonal results: different
  first stage (autoencoder, not a diffusion model), different PDE, different numbers.
* The physics-informed MeshGraphNet was checked on Poisson. Nothing here says how it behaves with a residual whose
  discretisation is less kind than the 5-point Laplacian on a uniform grid.
* The ROM finding is negative for the case most people would first try, and that is the finding, not a tolerance.

## Tests

```bash
pytest tests/pinneapple_neural/test_latent_physics.py -q     # about 100 s on one CPU
```

The file checks the residual against the closed form before training anything on it, then each of the three pieces
against its own baseline. Where the measured outcome is a failure to improve, the test asserts the recorded relation
with the number in the message, so a future change that does improve it fails loudly instead of silently.
