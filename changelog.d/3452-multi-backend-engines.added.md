`pinneapple_neural.residual_engines` writes the training network and its derivatives once, over an engine interface
(`JaxMLEngine`, `TorchMLEngine`), and `pinneapple_neural.problem_backends` builds the PDE residual and the loss against
it: the engine is chosen at the leaves, so the physics cannot fork between backends. `problem.parity()`
(`pinneapple_neural/backend_parity.py`) evaluates both engines on one parameter tree, one set of points and one residual,
and reports the total, its decomposition per loss term, every parameter gradient and the forward field, each with an
absolute and a relative difference, in float64. Measured on the benchmark cases: 4.5e-16 worst relative difference.
`JaxProblemBackend.fit(..., jit=True|False)` now names the choice it was making silently; the compiled and eager runs
agree to 1e-6 relative, so the flag buys time and not numbers. `benchmarks/backend_parity.py` separates the three
questions a multi-backend claim mixes -- parity (arithmetic), accuracy (engines as they ship) and cost (steady state per
epoch, compilation timed separately) -- and writes them with the machine they were measured on. Guide:
`docs/guides/backends.md`; example: `examples/backends/01_one_problem_two_engines.py`.

Measured on an Apple arm64 CPU (torch 2.15, jax 0.10.2, three benchmark cases, 512 collocation points), PyTorch is the
faster engine at the protocol budget: 0.024-0.034 s per epoch against 0.105-0.136 for the compiled JAX step and
0.207-0.582 for the eager one, plus 2.3-3.2 s of XLA compilation once. The cause is the derivative mode (nested
forward-mode for the Laplacian is `O(D^2)` taps against one reverse pass), and the two alternatives measured here are
worse, so `jacfwd` nesting stays. `jit` is worth 4-9x over JAX's own eager mode; whether an accelerator reverses the
ranking is not measured yet and the guide says so.
