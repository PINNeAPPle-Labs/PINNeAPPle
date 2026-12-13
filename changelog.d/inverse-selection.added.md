- **`pp.inverse.forward` / `build`: the inverse solver takes what a caller actually has.** `studio.InverseProblem`
  needs a `ForwardModel`, and a user has a solver result, a trained surrogate, a PINN, an ONNX file, or a plain
  function written in a notebook. The kind is detected by capability — something with `predict` is a model,
  something with `predict_fn` is a solver result, something callable is a function — and `build` fills the columns
  and observables from the observations, which is where they are actually known.

- **`pp.inverse.select`: the method chosen with a reason, and a refusal.** `available_methods` answers *which
  methods apply*, which is a capability question and the answer is usually "all of them". `select` answers *which
  one to run*, and it assesses identifiability **before** choosing: a problem whose parameters the data cannot
  determine is refused, because every estimator here will happily return a number for a parameter the data cannot
  see and that number gets quoted. More unknowns than measurements is refused by default — the answer would be
  the prior's rather than the measurement's — unless the caller passes `allow_regularised=True`, in which case the
  Bayesian method runs and the rationale says the prior decides.

- `pp.inverse.check` names which of the five inputs is missing. A fit without a measurement uncertainty has
  decided, silently, that every measurement is equally trustworthy.

- This module adapts into `studio.InverseProblem` rather than redefining it: an earlier draft added a second
  `InverseProblem` and `solve`, which is the duplication the program exists to remove, and it was deleted.
