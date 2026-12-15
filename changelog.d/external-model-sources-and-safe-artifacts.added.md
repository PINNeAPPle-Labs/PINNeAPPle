A model does not have to be trained here to be verified here — but "bring your own model" was only true for a
callable, a `torch.nn.Module` and an ONNX graph. scikit-learn and XGBoost worked only if you passed their `predict`
as a plain function, which threw away the fact that you had a fitted estimator, and TensorFlow/Keras and JAX had no
constructor at all.

`from_sklearn`, `from_xgboost`, `from_keras` and `from_jax` complete the set, each producing the same
`PhysicsModel`/`ModelContract` as the existing three. The gradient claim stays honest per framework: torch, Keras
(`tf.GradientTape`) and JAX (`jax.jacfwd`) declare `analytic`, while scikit-learn, XGBoost, ONNX and a plain callable
declare `finite differences`. A tree ensemble has no useful tangent and the contract says so rather than handing back
a difference quotient under the word "analytic". The check then tests the claim: a torch model with a zeroed
jacobian fails.

`from_jax` takes a *point* function, `(d,) -> (m,)`, and vectorises it with `vmap` — `jacfwd` of a batched function
differentiates the batch as well, which is a different matrix and a silent one.

Two things measured rather than assumed, and written down instead of hidden. Keras and JAX run in float32, where a
1e-6 finite-difference probe is below what the format resolves near a value of order one; the check is meaningful
again at `step=1e-3`, and the adapters' docstrings say so. And XGBoost's native library segfaults inside this
pytest process, so its validation runs in a fresh interpreter and the test asserts on that run's output.

`require_safe_artifact()` opens a model file without running what it contains. An `.onnx` is parsed and run through
`onnx.checker` before any inference session exists, and `.pt`/`.pth`/`.ckpt` go through
`torch.load(..., weights_only=True)` with the refusal surfaced as `UnsafeArtifact` — the loader never falls back to
`weights_only=False`. An unknown suffix is refused, because an unknown artifact is not a safe one.
