# JAX-Fluids bridge: the Sod shock tube and the gradient through it

Two measurements of `pinneapple_simulation.external_solvers.jaxfluids`, each with the command that regenerates it.
Both were run on 2026-12-11 on this machine, CPU only: `jaxfluids` **0.2.1** installed from
`git+https://github.com/tumaer/JAXFLUIDS.git` (master `b9774a1`), `jax` **0.10.2**, double precision, in the
interpreter `~/pp-jaxfluids/bin/python`.

Nothing here is a claim about JAX-Fluids' own published accuracy. What is measured is what **this bridge** gets out
of it: that the case it writes is a case the solver accepts, that the frame it reads back is the answer to the problem
that was written, and that the derivative it reports is the derivative of the run.

## 1. Sod against the exact solution, at four resolutions

The 1-D Riemann problem of Sod (1978), `(rho, u, p) = (1, 0, 1)` left of `x = 0.5` and `(0.125, 0, 0.1)` right of it,
ideal gas with `gamma = 1.4`, run to `t = 0.2` with RK3 in time and WENO5-Z + HLLC in space. The reference is this
repository's own exact Riemann solution,
`pinneapple_physics.pde_environment.presets.astrophysics.sod_exact_solution` (Toro 2009, ch. 4) — **not** JAX-Fluids'
and not a table copied from anywhere. The error is the integral `L1` norm `sum |q - q_exact| dx`, taken against the
exact solution **at the time the frame stands at** (`t` column), because the solver stops on a save interval and the
last frame of the 50-cell run is at `t = 0.20193`, not at `0.2`.

```bash
~/pp-jaxfluids/bin/python -m benchmarks.jaxfluids.sod_convergence
```

| cells | dx | frame t | L1(rho) | order | L1(u) | order | L1(p) | order | wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.0200 | 0.201929 | 7.192e-03 | -- | 1.398e-02 | -- | 5.831e-03 | -- | 4.0 |
| 100 | 0.0100 | 0.201197 | 3.972e-03 | 0.86 | 8.533e-03 | 0.71 | 2.937e-03 | 0.99 | 2.4 |
| 200 | 0.0050 | 0.200883 | 2.040e-03 | 0.96 | 4.685e-03 | 0.87 | 1.533e-03 | 0.94 | 2.9 |
| 400 | 0.0025 | 0.200169 | 1.038e-03 | 0.97 | 2.168e-03 | 1.11 | 7.295e-04 | 1.07 | 2.7 |

**The error falls monotonically at every refinement and the observed order is 1.0, between 0.71 and 1.11 from pair to
pair.** That is the right answer, and it is worth saying why it is not five. The scheme is fifth order in space on a
*sufficient solution*: the reconstruction stencil is WENO5-Z. Sod is not smooth — it carries a shock, a contact
discontinuity and a corner at each end of the rarefaction — and an `L1` norm over a domain that contains a jump
converges at first order however high the order of the scheme, because the error is dominated by the one or two cells
that straddle the jump and the jump itself does not get narrower than the scheme's own dissipation. A study that
reported fifth order here would be measuring something else (a smooth advection problem, most likely). The velocity
column is the noisiest of the three because the transverse velocity is zero to machine precision and the movement of
the contact is a small fraction of the total.

The wall-clock column is the whole `run_case` call, first one included: about 3 s per resolution on the CPU of this
machine, 5 s for the first because it pays for the import and the trace.

The frame times also show something a reader of the reader needs to know: `end_time = 0.2` is where the integration
stops, not where the last frame is. The reader returns the frame's own time and `compare_to_exact` judges at that
time; comparing a `0.20193` solution with the exact solution at `0.2` would charge the difference to the scheme.

## 2. The gradient of a scalar, against a finite difference

The functional is `mean(rho^2 + u^2 + p^2)` over the final frame — smooth on purpose, so a central difference is
checking the derivative and not the position of a captured shock. The six parameters are `(density, velocity,
pressure)` on each side of `x = 0.5`. 50 cells, `dt = 1e-3` fixed. The base point is Sod's data with the two
velocities moved off zero (`u_left = 0.05`, `u_right = -0.02`): at Sod's own states `u = 0` on both sides is the
symmetry point of the problem, where `|u|` and the maximum of the signal speeds have no derivative, and a derivative
taken there is one of two one-sided derivatives — that point is measured separately below.

```bash
~/pp-jaxfluids/bin/python -m benchmarks.jaxfluids.gradient_check
```

Gradient at `outer_steps = 200` (`dt = 0.001`, 50 cells):

| parameter | reverse mode `jax.grad` | central difference | difference |
|---|---:|---:|---:|
| `density_left` | +6.018298799e-01 | +6.019022279e-01 | 7.235e-05 |
| `density_right` | -1.679543884e+00 | -1.679511000e+00 | 3.288e-05 |
| `velocity_left` | +1.003696271e+00 | +1.006580561e+00 | 2.884e-03 |
| `velocity_right` | +3.244219170e-01 | +3.240108122e-01 | 4.111e-04 |
| `pressure_left` | +1.327528182e+00 | +1.327456075e+00 | 7.211e-05 |
| `pressure_right` | -5.981003628e-01 | -5.981414855e-01 | 4.112e-05 |

| steps | frame t | max abs(reverse - fd) | abs(tangent - fd) |
|---:|---:|---:|---:|
| 1 | 0.0010 | 1.851e-08 | 8.771e-10 |
| 5 | 0.0050 | 1.705e-10 | 2.241e-11 |
| 20 | 0.0200 | 1.665e-07 | 3.907e-10 |
| 100 | 0.1000 | 5.654e-04 | 9.595e-10 |
| 200 | 0.2000 | 2.884e-03 | 1.952e-08 |

| finite-difference step | sum of the finite differences |
|---:|---:|
| 1e-04 | 0.982221398677 |
| 1e-05 | 0.982292104068 |
| 1e-06 | 0.982297189700 |

**What the numbers say, without softening it.** The reverse-mode gradient and the finite difference agree to 2e-8
after one step and drift apart to 2.9e-3 (0.3 % on `velocity_left`) after 200 steps. The drift is **not** truncation
in the finite difference: shrinking its step from 1e-4 to 1e-6 moves the sum of the six derivatives by 7.6e-5 and then
by 4.9e-6, converging on the tangent's value, and it does not converge on the reverse-mode value at all. It is the
**adjoint** that drifts, not the run: `forward_and_tangent` (`jax.jvp`) through the same graph agrees with the finite
difference to 2e-8 at 200 steps, and forward and reverse mode agree exactly for an exactly differentiable map. A
finite-volume scheme with WENO weights, limiters, positivity guards and Riemann-solver switches is smooth only
piecewise, and the backward pass accumulates those kinks over the trajectory while the forward pass does not.

The same measurement at Sod's own states, where the symmetry point is in the answer itself:

```bash
~/pp-jaxfluids/bin/python -m benchmarks.jaxfluids.gradient_check --classic-sod
```

| steps | frame t | max abs(reverse - fd) | abs(tangent - fd) |
|---:|---:|---:|---:|
| 1 | 0.0010 | 3.038e-10 | 2.885e-10 |
| 5 | 0.0050 | 8.936e-09 | 1.205e-10 |
| 20 | 0.0200 | 1.066e-07 | 2.722e-11 |
| 100 | 0.1000 | 8.779e-04 | 4.698e-10 |
| 200 | 0.2000 | 9.624e-03 | 2.452e-08 |

and component by component at 200 steps, `velocity_left` is where the `|u|` kink lives: reverse `+9.703023574e-01`
against a finite difference of `+9.606782212e-01` (9.6e-3 apart, 1 %), while `pressure_left` agrees to 5.5e-11.

**What this means for a user of the bridge.** `forward_and_grad` is the API the issue asked for and it works: one
backward pass gives all six derivatives, in 3.7 s for the 200-step Sod case once the trace is warm (6.4 s for the
first call, which pays for tracing), against 12 forward runs for the finite difference. What it does not give is the
derivative to machine precision on a long horizon — 0.3 % after 200 steps of this case — and the docstring of
`forward_and_grad` and `docs/guides/jaxfluids.md` say so. `forward_and_tangent` is offered next to it: one direction,
exact to 2e-8, at the cost of one forward run per direction. A parameter-fitting loop that needs the gradient to
better than 1e-3 on a long trajectory should shorten the horizon, or use the tangent and a gradient-free step.

## What is not measured here

- **Two-phase flow.** JAX-Fluids' level-set and diffuse-interface models are not bridged. Nothing in this folder
  touches them.
- **Viscous flow, 3-D geometry, the machine-learning callbacks.** The bridge writes a 1-D, single-phase, inviscid
  case and reads it back; those are the limits of what it has been run on.
- **The solver's own validation.** The rows above say what this bridge gets out of JAX-Fluids on one case. They are
  not a statement that JAX-Fluids is validated for anything else, and `pinneapple_catalog` has no entry that would
  let this bridge be called validated.
