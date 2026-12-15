# 20 — Uncertainty quantification engine

The package holds fifteen uncertainty estimators and they are not interchangeable: some measure the spread of the
data (aleatoric), some what the model does not know (epistemic), some a propagated quantity that is neither. A number
with no label is read as whichever of the three the reader expected, and the three answer different questions about
whether collecting more data would help. `pinneapple_analysis.uncertainty.inventory` — reachable as `pp.uq` — lists
every method with its label, its implementation and a *measured* availability, and `Estimate` is a number that carries
its label. Reach for it when you are about to report an uncertainty and have not decided which kind it is.

## The inventory and the labelled number

```python
from pinneapple_analysis.uncertainty.inventory import (
    KINDS, Estimate, available, by_kind, combine, inventory, unavailable,
)

listing = inventory()
print(len(listing), "methods,", len(available()), "available here:", unavailable() or "none missing")
for kind in KINDS:
    print(f"  {kind:<10} {by_kind(kind)}")

aleatoric = Estimate(value=12.4, std=0.3, kind="aleatoric", method="conformal", unit=" mm")
epistemic = Estimate(value=12.4, std=0.5, kind="epistemic", method="ensemble", unit=" mm")
print(aleatoric.label())
try:
    combine(aleatoric, epistemic)
except ValueError as refusal:
    print("refused:", str(refusal)[:70])
print("total:", combine(aleatoric, epistemic, assume_independent=True).label())
```

**What to expect.** `15 methods, 15 available here: none missing`, then the three labels with their methods —
`aleatoric` gets `aleatoric_head`, `conformal`, `quantile`; `epistemic` gets `ensemble`, `gp`, `mc_dropout`; `total`
takes the remaining nine. Availability is resolved with `importlib` at call time, so a method whose optional
dependency is absent is reported unavailable with the reason instead of being declared. Then
`12.4  mm ± 0.3  mm (aleatoric: the spread of the data itself; more data does not remove it)`, the refusal
`combining aleatoric, epistemic estimates in quadrature assumes they ar…`, and — with the assumption stated — a
`total` estimate of `12.4  mm ± 0.583…  mm` (the quadrature sum of 0.3 and 0.5).

## A propagated uncertainty, measured

```python
import numpy as np

from pinneapple_analysis.uncertainty.tolerance import propagate

# Hagen-Poiseuille: dp = 128 mu L Q / (pi D^4), mu = 0.9 Pa s, Q = 0.01 m3/s
model = lambda X: 128.0 * 0.9 * 0.01 * X[:, 1] / (np.pi * X[:, 0] ** 4)
result = propagate(model, nominal=[0.05, 2.0], tolerances=[0.001, 0.02], n=4000, seed=0)
print(f"dp {result.mean[0]:.0f} Pa +- {result.std[0]:.1f} Pa over {result.n} samples")
print({f"{level:.0f}%": round(float(value[0]), 1) for level, value in result.percentiles.items()})
```

**What to expect.** `dp 117973 Pa +- 9522.1 Pa over 4000 samples` and the output percentiles at 1, 5, 50, 95 and 99 %
— around `97504.5 / 103020.9 / 117676.6 / 134178.1 / 141063.4` Pa. The band is wide and skewed, which is the point
of propagating rather than linearising: a 2 % tolerance on the diameter is a 8 % effect on the pressure drop because
the sensitivity is four powers of `D`. `method="lhs"` or `"sobol"` through `propagate_space` is the same estimator
with a smaller variance of the mean; `n` is the only knob and the percentiles are what a tolerance stack is read from.

## Where it lives

- `pinneapple_analysis/uncertainty/inventory.py` — `KINDS`, `MEANING`, `Method`, `INVENTORY` (15 entries),
  `inventory`, `available`, `unavailable`, `by_kind`, `resolve`, `Estimate`, `combine`.
- `pinneapple_analysis/uncertainty/tolerance.py` — `propagate`, `propagate_space`, `src`; Monte Carlo, Latin
  hypercube and scrambled Sobol through the same `_evaluate`.
- The estimators themselves: `aleatoric.py`, `quantile.py`, `conformal.py`, `ensemble.py`, `mc_dropout.py`,
  `pce.py`, `resampling.py`, `decomposition.py`, `gum.py`; `pinneapple_analysis/bayesopt.py` for the GP posterior.
- Tests: `tests/test_uncertainty_inventory.py`.
