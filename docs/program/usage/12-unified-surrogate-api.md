# 12 — Unified Surrogate API

One door onto every registered architecture — 108 of them once `pinneapple` has been imported, 107 in the neural
registry alone, because `ts_fno` is registered by a module the facade pulls in: **build, train, predict, evaluate,
save, load, export**. Before any of them
comes the question that must be settled first — *can this model take my data?* — and the answer is a refusal with the
reason rather than a reshape that would answer a different question. Use this when you have data and want a surrogate,
and you do not want to learn each family's own convention to get one.

## Template

```python
import tempfile
from pathlib import Path

import torch

import pinneapple as pp

# what the data is, in the terms the capability table is written in
data = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
model = pp.surrogate.build("fno2d", representation=data, in_channels=2, out_channels=1, n_modes=(4, 4))

batch = {"x": torch.zeros(2, 2, 8, 8), "y": torch.zeros(2, 1, 8, 8)}
history = model.train([batch], epochs=2, lr=1e-2)   # one mean loss per epoch
prediction = model.predict(batch)                   # a batch dict, or positional tensors
metrics = model.evaluate([batch])                   # {"loss": 0.0123, "batches": 1.0}

folder = Path(tempfile.mkdtemp())
model.save(folder / "surrogate.pt")                 # the weights and the representation beside them
restored = pp.surrogate.load(folder / "surrogate.pt")   # a file: the interface's checkpoint
scripted = model.export(folder / "surrogate.ptc")   # TorchScript, servable without this package

print([round(value, 6) for value in history], tuple(prediction.shape), metrics["batches"], restored.name,
      scripted.stat().st_size > 0)
```

**What to expect.** The six verbs against one object. `train` returns one mean loss per epoch; `predict` accepts the
library's batch dict (or positional tensors for a family that declares them by name); `save`/`load` round-trip the
weights *and* the representation, so a model can be checked against the data it will be asked about; `export` writes a
TorchScript file — and refuses, with the contract that refuses it, when the representation is not a tensor (a sequence,
a graph, a function space).

A model that cannot take your data is refused before it is built, with the architectures that can:

```python
import pinneapple as pp

data = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
ok, reason = pp.surrogate.compatible("mesh_graph_net", data)
print(ok, reason)
print("alternatives:", pp.surrogate.alternatives(data)[:5])
```

**What to expect.** `False  mesh_graph_net takes mesh_graph, not structured_grid; the input would have to be
reshaped, and a reshaped input is a different problem.` and a list of the architectures that do take it.

## Measuring the claim instead of asserting it

```python
import pinneapple as pp

audit = pp.surrogate.audit()
print(audit["reachable"], "of", audit["registered"], "build and answer")
for category, names in audit["by_category"].items():
    print(category, len(names), "—", audit["categories"][category])

from pinneapple_neural.surrogate_interface import probe_verbs, verbs_audit

print(probe_verbs("dmd")["verbs"])     # a projection: fitted, not descended
print(verbs_audit()["reached"])        # every verb, counted over the whole registry
```

**What to expect.** `100 of 108 build and answer`, then `optional_dependency 8 — an optional package is not installed
here — BLOCKED, not a defect` and nothing else. The eight are the wrappers of the imported operator framework, whose
distribution is published for Python ≥ 3.12 while this interpreter is 3.11 — so on this interpreter they are blocked
on a version. Measured under CPython 3.12 with `emmiai-noether` 2026.4.0 installed, the block clears and a second
problem shows up: all eight build and save, but none of them trains, predicts, evaluates, loads or exports. The
wrapper forwards this library's generic keys (`node_in_dim`, `out_dim`, `edge_in_dim`, …) to the wheel's pydantic
config, which forbids extra fields and requires its own (`name`, `transformer_block_config`, `geometry_depth`,
`physics_blocks`, `num_domain_decoder_blocks`, `data_specs`), so `forward` never gets a model that can take a batch.
That is a gap to close in `noether_bridge.py`, not a version to wait for. `verbs_audit()["reached"]` on 3.11 reads
`{'build': 108, 'train': 96, 'predict': 100, 'evaluate': 100, 'save': 108, 'load': 100, 'export': 61}` — plus 4 refusals
of `train` (a filter has nothing to train) and 47 of `export` (a representation that is not a tensor cannot be traced).

## Where it lives

- `pinneapple_neural/surrogate_interface.py` — `Representation`, `compatible`/`alternatives`, `Surrogate`, `audit`,
  `probe`, `probe_verbs`, `verbs_audit`, `canonical`.
- `pinneapple/surrogate.py` — the namespace, plus `fit`, `screen`, `uncertainty`, `pipeline` for the longer workflows.
- `pinneapple_neural/architectures/base.py` — `as_tensor`, `restore_state`, `recover_fitted_state`: what a prediction
  is and what a checkpoint has to carry for a fitted estimator to be reloadable.
- Tests: `tests/test_surrogate_interface.py` (38), `tests/test_loss_accounting.py`.
