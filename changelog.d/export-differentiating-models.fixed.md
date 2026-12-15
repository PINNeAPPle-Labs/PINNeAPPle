- **Behavior:** the four architectures whose `Surrogate.export` still failed now export, and the file each one writes
  answers the model it came from. `hamiltonian_nn` and `symplectic_ode_net` differentiated their own network with
  `torch.autograd.grad` inside `forward`, which the tracer cannot record (it refuses the constants the backward pass
  leaves behind); the derivative is now written out layer by layer in
  `pinneapple_neural.architectures.continuous.base.input_gradient`, which traces, keeps the file shape-flexible and,
  because every factor is a layer's own weights, still trains — `tests/test_export_of_differentiating_models.py` holds
  it against `torch.autograd.grad` and against the autograd formulation of the Stormer–Verlet step that replaced it.
  `pinnsformer_paper` and `transolver_lite` failed the trace's own check because `nn.MultiheadAttention` picks its
  fused kernel with a runtime test on the grad mode, and the check's second pass runs under `torch.no_grad()`: the two
  passes recorded two different graphs. `_deterministic_tracing` pins that choice off for the length of the trace and
  restores it afterwards. `export` also now compares every traced file against the eager model on the model's own
  canonical input and keeps the attempt only if they agree, which is what caught PINNsFormer being traced on its
  sequence shape and written as a file that could not answer the point shape the interface calls it with;
  `probe_verbs` reports `export: True` for all four, and a sweep over the 107 registered architectures exports the
  same 48 it did before plus these four, with no other outcome changed.
