# 13 — Architecture capability registry

The registry holds every architecture this library can build and records, per model, its family, its `input_kind`,
what it expects and what it predicts. It did not answer the question a user asks first — *can this model take my
problem?* — because that question decomposes into two the `input_kind` string only encodes. `pp.models` is the door
onto `pinneapple_neural.architectures.capabilities`, which derives the dimensionality and the geometry from an
explicit table, and onto `pinneapple_neural.architectures.costs`, which measures what each one costs. Reach for it
before building anything: a filtered search that never relaxes a constraint is cheaper than training the wrong family
and reading the loss.

## Choosing from what exists

```python
import pinneapple as pp
from pinneapple_neural.architectures.capabilities import unclassified

caps = pp.models.capabilities()
print(len(caps), "architectures,", len({c.family for c in caps.values()}), "families")
print("fno:", caps["fno"].dimensions, "|", caps["fno"].geometry, "|", caps["fno"].physics_loss)
print("unclassified input kinds:", unclassified())

print(pp.models.find(dimensions="3d", geometry="structured_grid"), "take a 3-D grid")
print(pp.models.explain(geometry="mesh_graph", physics_loss=True))
print(pp.models.explain(family="does_not_exist"))
```

**What to expect.** `108 architectures, 16 families`, then `fno: 1d | structured_grid | False` — the FNO is a
grid model and does not carry a physics loss — then `unclassified input kinds: []`, which is the ratchet: a new
`input_kind` that the table does not classify fails the suite instead of dropping out of every search. Then five
3-D grid models, then `1 architecture(s) satisfy geometry='mesh_graph', physics_loss=True: physics_mgn.`, then the
sentence naming the constraint that emptied the set: `No registered architecture has family='does_not_exist'; the
request cannot be met by relaxing the other constraints.` A constraint is never widened, and `explain` says which one
emptied the result instead of returning a shorter list.

## What it costs

```python
import pinneapple as pp

for name in ("vanilla_pinn", "fno2d", "equivariant_gnn"):
    cost = pp.models.cost(name)
    if cost["measured"]:
        print(f"{name:<15} {cost['parameters']:>8} parameters {cost['bytes_training'] / 1e6:>8.2f} MB training "
              f"build {cost['seconds_build'] * 1e3:>6.2f} ms forward {cost['seconds_forward'] * 1e6:>7.1f} us")
    else:
        print(f"{name:<15} not measured: {cost['reason']}")
```

**What to expect.** Three lines, two with numbers and one with a reason: `vanilla_pinn` at 105 parameters and a
forward pass of a few tens of microseconds, `fno2d` at 1 184 065 parameters, 18.95 MB for a training step (weights,
gradients and two Adam moments) and a forward pass a few hundred microseconds long, and `equivariant_gnn not measured:
TypeError: EquivariantGNN.__init__() missing 2 required positional arguments: 'node_dim' and 'pos_dim'` — a gap in the
cost table's generic build, reported as a gap instead of a number. The parameter counts and the footprint are exact; the two timings
move with the machine and are read as an order of magnitude. An architecture that cannot be built is reported with
the reason and **no numbers**, because a hole in the table is visible and a guessed parameter count is not.
`pp.models.costs()` is the same measurement over all 108, sorted with the measured rows first;
`pp.models.cost_summary()` gives the counts and the span.

## Where it lives

- `pinneapple_neural/architectures/capabilities.py` — `_INPUT_KINDS`, `Capability`, `capabilities()`, `find()`,
  `explain()`, `table()`, `unclassified()`.
- `pinneapple_neural/architectures/costs.py` — `measure()`, `table()`, `summary()`; the measurement reuses the same
  instance `pinneapple_neural.surrogate_interface.probe` builds, so the two tables cannot measure different models.
- `pinneapple_models/__init__.py` — the `pp.models` shim (`capabilities`, `find`, `explain`, `cost`, `costs`,
  `cost_summary`).
- Refusal at build time: `pinneapple_neural/surrogate_interface.py::Surrogate.build` raises
  `IncompatibleRepresentation` rather than reshaping the input.
- Tests: `tests/test_model_capabilities.py`, `tests/test_architecture_costs.py`.
