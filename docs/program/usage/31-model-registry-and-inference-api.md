# 31 — Model registry and inference API

A model that can say what it is before it is trusted with a number: `pp.zoo` holds published models whose weights
are digest-checked on load, and every stored artifact carries a seven-section card — architecture, weights,
preprocessing, schema, training, dataset, validation — filled from the file and from nothing else. Reach for this
when a model has to be served rather than re-trained, and when the question is "may I load this file" as much as
"what does it predict". The registry is `pp.zoo` (`pinneapple_hub.zoo`); the artifact and its card are
`pinneapple_core.model_card` and `pinneapple_core.artifact`.

## Template

```python
import numpy as np

import pinneapple as pp

print(len(pp.zoo.list()), "models in the registry")
model = pp.zoo.load("airfoil_cst_rans_mlp")             # unpacked and SHA-256 checked, not trusted
print(model.name, model.card.version, model.input_names, "->", model.output_names)

case = model.example()                                  # the first stored reference case
prediction = model.predict(case["inputs"])
print({name: round(float(np.ravel(prediction[name])[0]), 6) for name in model.output_names})
print({name: round(float(value), 6) for name, value in case["reference"].items()})
print(case["trust_decision"], case["query_verdict"])

report = pp.zoo.validate("airfoil_cst_rans_mlp", case["inputs"])
print(report.decisao, round(report.score, 3), len(report.checks), "checks")
```

**What to expect.** `14 models in the registry`, then `airfoil_cst_rans_mlp 1.0.0 ['T0', 'T1', 'T2', 'M0', 'M1',
'M2', 'alpha_deg'] -> ['Cl', 'Cd', 'Cm']`, the prediction beside the stored reference (`{'Cl': 0.316984, 'Cd':
0.010137, 'Cm': -0.042694}` against `{'Cl': 0.317408, 'Cd': 0.010119, 'Cm': -0.042684}`), `APPROVED pass`, and
`APPROVED 1.0 11 checks` — the trust report reproduces the card's metrics on the stored reference and adds the
physics checks, so the prediction is not the only evidence.

Loading a file is executing a recipe, so the card and the policy are the same subject:

```python
import tempfile
from pathlib import Path

import torch

from pinneapple_core.artifact import Artifact, load, save
from pinneapple_core.model_card import SECTIONS, UnsafeRebuild, check, missing, require_rebuildable

folder = Path(tempfile.mkdtemp())
model = torch.nn.Linear(2, 3)
path = save(Artifact.from_model(model, init_kwargs={"in_features": 2, "out_features": 3}), folder / "m.ppx")

artifact = load(path)
card = artifact.card()
print(card.verdict(), missing(card))
print(card.weights["tensors"], card.weights["parameters"])

verdict = check(card)
print(verdict["missing"])
print(verdict["why"]["validation"])

rebuilt = artifact.build_model()                        # rebuilt only from modules the policy allows
print(type(rebuilt).__name__, rebuilt.training)
try:
    require_rebuildable("os", "system")
except UnsafeRebuild as refused:
    print(type(refused).__name__, "-", "os:system" in str(refused))
print(len(SECTIONS))
```

**What to expect.** `incomplete ('preprocessing', 'schema', 'training', 'dataset', 'validation')` — the card states
the two sections the file supports and invents none of the five it does not — then `2 9` for the weight counts (two tensors, nine parameters),
the same missing list, and the reason a reader cares: `nothing here says how good it is, which means the caller is
trusting the architecture's reputation`. `build_model()` gives `Linear False` (rebuilt in `eval` mode, so dropout
is not live), and `require_rebuildable("os", "system")` refuses with `UnsafeRebuild - True`: the message names the
class and the packages that would have been allowed. The policy has
three layers behind it: the member digest refuses a file edited after it was written, `torch.load(weights_only=True)`
refuses a state dict that is not tensors, and the class-naming policy refuses anything outside this library's
modules and `torch.nn`.

## Where it lives

- `pinneapple_core/model_card.py` — `SECTIONS`, `ModelCard`, `card_from_artifact`, `missing`, `check` (with the
  reason each gap matters), `REBUILD_PACKAGES`, `rebuildable`, `require_rebuildable`, `UnsafeRebuild`.
- `pinneapple_core/artifact.py` — `Artifact` (`.card()`, `.build_model(allow=...)`), `save`, `load`,
  `IntegrityError`.
- `pinneapple_hub/zoo/` — `list`, `info`, `load`, `status`, `validate`; the weights and the card are bundled and
  verified against their recorded digests.
- `pinneapple_analysis/trust/` — `TrustReport`, the object `pp.zoo.validate` returns.
- Tests: `tests/test_model_card.py` (the seven sections, the three refusal layers).
