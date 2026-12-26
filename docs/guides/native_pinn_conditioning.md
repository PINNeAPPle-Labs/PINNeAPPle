# Physical scaling and live PINN metrics

Opt-in native training support, independently implemented after reviewing
DimensionLab's Apache-2.0 Frontier scaling/solve design:
[scaling.py](https://github.com/DimensionLab/frontier-pinneapple/blob/8f41feb0c824b92f33e5b59e3350864586068269/src/frontier_pinneapple/scaling.py)
and [solve.py](https://github.com/DimensionLab/frontier-pinneapple/blob/8f41feb0c824b92f33e5b59e3350864586068269/src/frontier_pinneapple/solve.py).
No Frontier runtime, global hooks, patches, or checkpoint loader are required.

```python
import numpy as np
import pinneapple as pp
from pinneapple_physics.pde_environment.builder import ProblemBuilder
from pinneapple_physics.pinn_conditioning import PhysicalScaling, PlateauPolicy

spec = (ProblemBuilder("physical_poisson").domain(x=(2., 4.))
        .fields("u").pde("poisson")
        .bc(field="u", value=300., on="x_boundary", name="walls").build())
scaling = PhysicalScaling(fields={"u": (200., 400.)},
                          pde=(200.,), conditions={"walls": 100.})
solution = pp.solve(
    spec, method="pinn", scaling=scaling,
    ctx={"source_fn": lambda X, _: -200*np.ones(len(X))},
    epochs=500, n_collocation=64, hidden_dim=16, n_layers=2, lr=0.005,
    seed=123, callback=lambda event: print(event) if event["epoch"] % 50 == 0 else None,
    plateau=PlateauPolicy(patience=100),
)
physical_values = solution.predict([[2.5], [3.]])
```

Provide all field ranges and one characteristic magnitude per residual column
(in the compiler's order), plus one for each condition. These are physical units.
Do not use a single characteristic magnitude for condition components with
different units: define separate conditions. Coordinate bounds supply the
coordinate scales (validated), via `condition_report`. The network operates
on coordinates centered and scaled to [-1,1]; its outputs are mapped to
physical units through affine maps stored in the model state dict. The original
equations, units, coefficients and boundary targets are unchanged; automatic
differentiation through the wrapper accounts for all chain-rule factors.
The objective uses the *whole residual* divided by its characteristic magnitude;
the underlying PDE and BC residual measurements remain in physical units.
No automatic residual magnitude or symbolic dimensional inference is claimed.
The option is intended for pointwise tensor-output PINNs, not arbitrary
architectures with special non-pointwise forward signatures.

Each callback receives a JSON-native dictionary containing epoch (one-based),
learning rate used for the optimizer step (`lr`), the next step's rate
(`next_lr`), the actual optimized total objective (`loss`), and detached
`physical_mse` by compiler key. Metrics are evaluated before the optimizer step.
When scaling is enabled, each PDE column has its own raw squared-residual
metric (`pde_column_0`, etc.); the legacy aggregate `pde` is retained
but should not be interpreted as a dimensional scalar for heterogeneous PDEs.
History collects the same events if any scaling, callback or plateau option is
enabled. Callback errors propagate; they do not silently finish a run. The
optional plateau scheduler monitors the training objective, can reduce the
learning rate to `min_lr`, and never declares validation or ends training
before the epoch budget. `validation_status = "not_evaluated"` is explicit.
Report independent held-out residuals and boundary errors before making any
physical-accuracy claim.

## Reproducible comparison

Run `python examples/pinn_conditioning_poisson.py` with PINNeAPPle and Torch CPU.
The exact manufactured solution is `u=300+100*(1-(x-3)**2)`.
Three seeds (123, 124, 125), the same modified MLP, same 500 Adam epochs, 64
collocation samples per step, identical physical sampling and LR=0.005.
No scheduler, no reference values used for training outside physical conditions.
Independent 401-point evaluations:

| Seed | Raw value RMSE | Scaled value RMSE | Raw max BC error | Scaled max BC error | Raw PDE RMSE | Scaled PDE RMSE |
|---|---:|---:|---:|---:|---:|---:|
|123|292.021626|0.169080|220.739021|0.105743|235.283615|9.262924|
|124|259.769985|0.070141|190.427048|0.169952|200.462524|2.562541|
|125|258.578483|0.106625|189.620880|0.074219|200.191147|5.724341|

The comparison demonstrates conditioning in this deliberately badly scaled
manufactured problem, not universal superiority or validation. In particular
the scaled PDE RMSE remains nonzero, around 1.28–4.63% of the characteristic
source magnitude, so the results are not automatically accepted.

## Studio integration contract

Use the existing typed training journal, from inside the sandbox worker.
Publish `event["loss"]` as its training loss, and `event["lr"]` into the
`lr/value` channel. Keep raw per-equation/per-condition MSE in a separate
JSON artifact with units and scale metadata (do not sum mixed-unit losses
into a physical "boundary" metric). Do not expose fake validation or optimizer
convergence. Bind dashboard fields only to observed metrics, and check
`solution.history["validation_status"]` separately from evidence/VeriPhysics.
The Studio backend needs a PINNeAPPle revision containing this implementation;
an older image must not silently claim it supports the new options.
