# 16 — Loss factory

A physics loss is several terms with weights, and the two halves of that sentence lived in different packages:
`pinneapple_core.loss` holds the terms (`pde`, `boundary`, `initial`, `interface`, `conservation`, `energy`,
`symmetry`, `supervised`, `inverse`, `combine`) with a `Balancer` protocol, and `pinneapple_neural.trainer` holds the
seven weighting schemes. `pp.losses` is the door onto both — it re-exports the same objects rather than reimplementing
them — and adds the piece neither had: `LossTracker`, which records per term and per step the value, the weight in
force and the *measured* norm of the gradient that term contributed. Reach for it when a run stalls and you need to
know which term stopped training, and when a combined loss of one number is not enough to answer that.

## The terms and the record

```python
import torch
import pinneapple as pp

print("balancers:", sorted(pp.losses.balancers()))

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
tracker = pp.losses.LossTracker(parameters=list(model.parameters()))

for _ in range(4):
    optimiser.zero_grad()
    x = torch.randn(64, 2, requires_grad=True)
    z = model(x)
    dz = torch.autograd.grad(z.sum(), x, create_graph=True)[0]
    terms = {"pde": pp.losses.pde(dz),                 # mean squared residual
             "bc": pp.losses.boundary(z[:8], 0.0),     # value on the boundary
             "ic": pp.losses.initial(z[8:16], 1.0)}    # initial condition, a term of its own
    weights = {"pde": 1.0, "bc": 10.0, "ic": 10.0}
    tracker.record(terms, weights=weights)             # before the step, while the graph still exists
    pp.losses.combine(terms, weights=weights).backward()
    optimiser.step()

summary = tracker.summary()
print(summary["steps"], "steps, dominant term:", tracker.dominant(), "total", round(summary["total"], 4))
for name, info in summary["terms"].items():
    print(f"  {name:<4} value {info['value']:.6f}  weight {info['weight']}  drift {info['weight_drift']:+.3f}  "
          f"gradient norm {info['gradient_norm']:.4f}  negligible {info['negligible']}")
```

**What to expect.** `balancers: ['automatic', 'gradnorm', 'loss_ratio', 'ntk', 'relobralo', 'self_adaptive',
'softadapt']`, then `4 steps, dominant term: ic total 12.5924`, then one line per term. The numbers move with the
seed; the shape does not: `ic` carries the loss at a gradient norm near 3.3, `bc` at 0.47, `pde` at 0.09, and every
`negligible` is `False`. `record` has to run **before** `backward()` — the gradient norm is read out of the autograd
graph, and after the step there is no graph left to read, so `gradient_norm` comes back `None` rather than `0.0`.

## Weighting one term apart from another

```python
import torch
import pinneapple as pp

pred = torch.tensor([1.0, 2.0])
terms = {"bc": pp.losses.boundary(pred, 0.0), "ic": pp.losses.initial(pred, 0.0)}
fixed = pp.losses.Balancer(strategy="fixed", names=["bc", "ic"], weights={"bc": 1.0, "ic": 10.0})
print(float(terms["bc"]), float(terms["ic"]), float(fixed(terms)), fixed.weights)

try:
    pp.losses.interface(torch.zeros(3), torch.ones(3), kind="flux")
except ValueError as refusal:
    print("refused:", str(refusal)[:90])

try:
    pp.losses.initial(pred, 0.0, order=1)
except ValueError as refusal:
    print("refused:", str(refusal)[:60])
```

**What to expect.** `2.5 2.5 27.5 {'bc': 1.0, 'ic': 10.0}` — the two terms are numerically identical and a balancer
can still weight them apart, which is the whole reason the initial condition is not folded into the boundary. Then two
refusals: a `flux` interface condition without both normal derivatives (`a flux interface condition is on the normal
derivatives; pass left_normal and right_normal …`), and a first-order initial condition without the rate (`a
first-order initial condition is on the rate, so it needs dt …`). Reducing either to a value condition would impose
continuity where the physics has a jump, or a value where the physics prescribes a rate.

## Where it lives

- `pinneapple/losses.py` — the namespace: the terms, `LossTracker`, `TermRecord`, `balancers()`, `balancer(name)`.
- `pinneapple_core/loss.py` — the terms themselves, `Balancer`, `list_strategies`; `initial` and `interface` are
  first-class terms, not boundary cases with a different name.
- `pinneapple_core/loss_tracking.py` — `LossTracker.record`/`summary`/`dominant`/`history`, `TermRecord`,
  `NEGLIGIBLE_FRACTION`.
- `pinneapple_neural/trainer/` — the seven weighting schemes; `Trainer(track_terms=True)` snapshots the same record
  once per epoch.
- Tests: `tests/test_losses.py`, `tests/test_loss_accounting.py`.
