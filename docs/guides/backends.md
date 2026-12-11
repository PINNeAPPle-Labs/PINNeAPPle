# Backends: the same problem on PyTorch and on JAX

PINNeAPPle trains on more than one engine. This page says what a "backend" is here, what is *proved* to be the
same across engines and what is merely reported side by side, and what each engine costs on a machine like this one.
It exists because the tempting claim — "the same model trains on torch and on JAX" — is false in a way that matters:
the two training backends build different networks, so their losses were never comparable. The parity check below is
the part that is comparable, and it is exact.

## The three layers that carry the word "backend"

| Layer | Module | What it decides | What it does not decide |
|---|---|---|---|
| engine selection | `pinneapple_tools.compute_backends` | a global name (`"torch"`, `"jax"`) and two tensor converters | nothing about models or training |
| array/derivative API | `pinneapple_core.backend` (`PhysicsBackend`) | `asarray`, `solve`, `integrate`, `grad`, `jacobian`, `vmap`, `jit` — code written once, run on either engine | nothing about PINNs |
| training backends | `pinneapple_neural.problem_backends` | which engine fits a `PhysicalProblem`, and the artifact it writes (`.pt`, `.npz`, `.mdlus`) | nothing about the network's arithmetic |
| residual engines | `pinneapple_neural.residual_engines` | the network's forward pass (once) and its derivatives (per engine) | nothing about training or saving |

The fourth row is what makes the third one honest. The forward pass and the PDE residual are written **once**, against
a small engine interface (`xp.cos`, `xp.sin`, `xp.tanh`, `concatenate`, plus `jac_hess` and `value_and_grad`); each
engine supplies only what is genuinely engine-specific:

* `JaxMLEngine` — derivatives from `jax.vmap(jax.jacfwd(...))`, second derivatives from nesting `jacfwd`, gradients from
  `jax.value_and_grad`, and `jit` where the caller asks for it.
* `TorchMLEngine` — the same network through `torch.func.vmap(torch.func.jacfwd(...))` and `torch.autograd.grad`.

Nothing above that interface names an engine: the residual, the loss weights (`pde` 1, `bc` 10, `ic` 10, times each
condition's own weight) and the training loop are engine-free code. That is the multi-backend architecture: **the
engine is chosen at the leaves, not at the top**, so adding an engine cannot fork the physics.

## Training a problem on JAX

```python
import pinneapple as pp

problem = pp.PhysicalProblem.from_preset("burgers_1d")
train = problem.backend("jax", )                    # a ProblemBackend; nothing to install beyond `pip install jax`
report = train.fit(epochs=300, n_collocation=512, seed=0)     # a FitReport: history, seconds, parameters
y = train.predict(X)                                # a Prediction, (N, len(fields))
train.save("runs/burgers_jax.npz")                  # reloaded by pinneapple_neural.model_provider.load
```

`backends()` lists what `problem.backend()` accepts (`jax`, `physicsnemo`, `pytorch`); `available_backends()` says which
of them can run *here*, with the package that is missing when one cannot. A backend whose package is absent, a PDE
kind the shared residual does not build, and a condition that needs a boundary normal are all refused **by name,
before training starts** — never approximated silently.

`fit(..., jit=True)` (the default) compiles the whole step — residual, loss, gradient and the Adam update — and runs
the compiled program; `jit=False` runs it eagerly. The numbers are the same (a test holds them to 1e-6 relative); what
changes is the cost, measurably.

## Parity: what is exactly the same, and how to check it

```python
report = problem.parity()            # torch is the reference, jax is under test, float64
report.agrees                        # every number within report.tolerance (1e-8 by default)
print(report.table())                # per-term losses, per-parameter gradients, one relative difference each
```

One parameter tree (from a seed), one set of collocation and condition points, the same residual — evaluated by both
engines. What comes back is the total, its decomposition into the PDE term and each condition, **every parameter's
gradient** and the forward field, each with an absolute and a relative difference. The gradient block matters: two
engines can agree on a loss while stepping in different directions.

Measured on benchmark case 02 (heat equation, 3 coordinates, 5 conditions, 32 x 3 network, 64 collocation points,
float64): **worst relative difference 4.5e-16**; case 01 gives 6.1e-16 and case 03 7.6e-16. That is round-off, which
is the claim this check is allowed to make.

What parity does **not** say: that a JAX run reproduces a torch run's weights, loss curve or field. The PyTorch backend
trains the registry's gated highway MLP with Fourier features; the JAX backend trains a tanh stack with a fixed Fourier
embedding. They are different functions fitted to the same physics, and the report keeps their losses apart on purpose.
Fit quality per engine is measured against a closed form — `benchmarks/cases/results.json` for the published protocol
run, `benchmarks/backend_parity.py` for the per-engine comparison.

## What each engine costs

`python -m benchmarks.backend_parity` writes `benchmarks/_out/backend_parity.{json,md}`: parity, accuracy at the
protocol budget and steady-state seconds per epoch for `torch`, `jax_jit` and `jax_eager`, timed back to back and
alternating so a busy host does not hand one engine the quiet machine.

This machine (Apple arm64, CPU only, torch 2.15, jax/jaxlib 0.10.2), the three benchmark cases, 512 collocation points,
100 epochs per timed run, two interleaved repetitions:

| path | s/epoch (cases 01 / 02 / 03) | × the fastest | note |
|---|---|---|---|
| torch | 0.033 / 0.034 / 0.024 | 1.0 | reverse-mode autograd through the compiled residual |
| jax, jit | 0.136 / 0.113 / 0.105 | 3.4 - 4.3 | forward-mode `jacfwd` twice for the Laplacian, compiled step |
| jax, eager | 0.582 / 0.307 / 0.207 | 8.5 - 17.7 | the same program without `jit` |
| jax, first call | 2.3 / 2.3 / 3.2 s once | -- | tracing and XLA compilation of the step |

Read that table for what it is: **on this CPU, PyTorch is the faster engine, and `jit` is worth 4-9x over JAX's own
eager mode.** The reason is the derivative mode, not the compiler: the Laplacian via nested forward-mode costs `O(D^2)`
taps, while the torch path gets it from one reverse pass. Two alternatives were measured and are worse here — forward-
over-reverse (`jacrev(jacfwd)` at 232 ms against 19 ms for the forward pass alone, and a slower loss gradient) and a
trace-only Hessian built from `jvp` (588 ms against 363 ms for the gradient of the loss) — so the straightforward
`jacfwd` nesting is what ships. Accuracy at the same budget is close between the engines (in-domain relative L2 of
0.003 / 0.023 / 0.157 for torch against 0.012 / 0.074 / 0.200 for JAX), and both extrapolate poorly, which is the
benchmark cases' own known result. The published numbers, versions and flags are in
`benchmarks/_out/backend_parity.{json,md}`; no row claims anything for another machine.

Where JAX is expected to win is what this machine cannot show: accelerators (XLA fuses the whole step into one kernel,
which is where `jit` pays back the compilation), large batched collocation sets (the `vmap` costs nothing extra), and
`pmap`-style data-parallel training. Until there is a GPU run in the report, treat "JAX is faster" as unmeasured.

## Limits worth knowing

* **Kinds** — the shared residual is written for `heat_equation`, `poisson`, `laplace`, `burgers` and
  `inviscid_burgers`. Anything else is refused by name, and the refusal says so: the torch and physicsnemo backends go
  through the library's compiled residual, which covers every kind the compiler knows.
* **Conditions** — `dirichlet`, `initial` and `data` become loss terms. `neumann`, `robin` and `interface` need a
  boundary normal or a face pair and are refused rather than dropped.
* **Selectors** — a condition selected by a *tag* (rather than a face or a box predicate) does not resolve against a
  plain box, so such a preset trains on the torch backend and is refused on the JAX one. This is a gap, and it is
  reported as one instead of a silently missing term.
* **Dependencies** — the JAX path needs `jax` and `jaxlib` and nothing else; Adam is implemented in the module rather
  than pulled from `optax`, so there is no second dependency to pin. Float32 is the training dtype (it is ~2x faster
  here); parity runs in float64 because that is the only way a 1e-8 tolerance means anything.
* **Not a serialisation bridge** — a JAX artifact is an `.npz` of the parameter tree plus a `function` entry naming
  `jax_forward`; it reloads through `model_provider.load` like the others, but there is no export of a JAX pytree to
  TorchScript or ONNX, and `export(fmt=...)` says so rather than pretending.

## What to read next

* `examples/backends/01_one_problem_two_engines.py` — parity, two fits, two artifacts, about a minute.
* `benchmarks/backend_parity.py` — the measurement above, reproducible on your machine.
* `docs/core_concepts/backend.md` — the `PhysicsBackend` array API, one layer below this one.
* `docs/benchmark_cases.md` — the protocol and the published per-method numbers.
