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

## A model PINNeAPPle did not train

A `torch.nn.Module` someone trained elsewhere goes behind the same framework: no library model, no wrapper, no
training record — nothing but the module and the data its owner is willing to hand over.

```python
import numpy as np
import torch
from torch import nn

from pinneapple_analysis.uncertainty.external import MissingIngredient, external_uq


class Net(nn.Module):                      # two hidden layers and dropout, no library base class
    def __init__(self) -> None:
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(3, 16), nn.Linear(16, 16), nn.Linear(16, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.drop(torch.tanh(self.fc2(torch.tanh(self.fc1(x))))))


def truth(X: np.ndarray) -> np.ndarray:
    return np.sin(X[:, :1]) + 0.5 * X[:, 1:2] ** 2


rng = np.random.default_rng(0)
X_train, X_cal = rng.uniform(-1.0, 1.0, (200, 3)), rng.uniform(-1.0, 1.0, (200, 3))
y_train, y_cal = (truth(X) + rng.normal(0.0, 0.15, (200, 1)) for X in (X_train, X_cal))

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=0.02)
Xt, yt = torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.float32)
for _ in range(300):                       # the training the package never sees -- only the weights arrive
    opt.zero_grad()
    torch.mean((net(Xt) - yt) ** 2).backward()
    opt.step()
net.eval()

uq = external_uq(net, method="conformal", X_cal=X_cal, y_cal=y_cal, level=0.9)
out = uq.predict(X_cal)
print(out.value.shape, out.std.shape, round(float(np.mean(out.std)), 4))
report = uq.assess(X_cal, y_cal)
print(report.coverage["nominal"], report.coverage["empirical"], round(report.coverage["lower_bound"], 3))
print(report.verdict["status"], "|", report.verdict["reasons"][0])

try:
    external_uq(net, method="conformal", level=0.9)
except MissingIngredient as refusal:
    print("refused:", str(refusal)[:88])
```

**What to expect.** `(200, 1) (200, 1) 0.1609`, then `0.9 0.905 0.864` and `reject | coverage lower confidence bound
below requirement`. Coverage is what the interval actually delivered; the verdict is not `approved` because the
*lower* bound of that coverage (0.864, the exact one-sided binomial) sits under the 0.9 that was asked for — a point
estimate that hits its target is not yet evidence that it does. The last line is the refusal when held-out residuals
are not offered: `method 'conformal' needs held-out residuals: pass X_cal= and y_cal= from data the model was not …`.

Every method names its missing ingredient the same way: an ensemble refuses fewer than two models, MC dropout refuses
a module with no dropout layer to sample, and the methods that need the model's own artefacts refuse with a pointer
to `UQFramework.fit`. Nothing is injected into the model — dropout left in `eval()` gives a width of exactly zero,
which `predict` states in `UQPrediction.note` instead of passing off as an estimate.

## Where it lives

- `pinneapple_analysis/uncertainty/inventory.py` — `KINDS`, `MEANING`, `Method`, `INVENTORY` (15 entries),
  `inventory`, `available`, `unavailable`, `by_kind`, `resolve`, `Estimate`, `combine`.
- `pinneapple_analysis/uncertainty/tolerance.py` — `propagate`, `propagate_space`, `src`; Monte Carlo, Latin
  hypercube and scrambled Sobol through the same `_evaluate`.
- The estimators themselves: `aleatoric.py`, `quantile.py`, `conformal.py`, `ensemble.py`, `mc_dropout.py`,
  `pce.py`, `resampling.py`, `decomposition.py`, `gum.py`; `pinneapple_analysis/bayesopt.py` for the GP posterior.
- Tests: `tests/test_uncertainty_inventory.py`.
