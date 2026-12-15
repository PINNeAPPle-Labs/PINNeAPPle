# 19 — Universal external model adapter

A model does not have to be trained with PINNeAPPle to be verified with it. `pinneapple_veriphysics.model_adapter`
defines one `PhysicsModel` contract — `predict`, an optional `jacobian`, an optional `step`, and declared units — and
seven constructors that fill it: `from_callable`, `from_torch`, `from_sklearn`, `from_xgboost`, `from_keras`,
`from_jax`, `from_onnx` (plus `from_onnx_file` for the safe path). `check_model` then tests the claims the adapter
makes and records `NOT RUN` for the ones the model cannot honestly answer — an unsupported check is never a `PASS`.
Reach for it when the model came from somewhere else and you still need to say what it does and does not do.

## A model you did not train

```python
import numpy as np
import torch

from pinneapple_veriphysics.model_adapter import check_model, from_callable, from_torch

probes = np.array([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])

def linear(x):
    return np.column_stack([x[:, 0] + 2.0 * x[:, 1]])

black_box = from_callable(linear, input_names=["u", "v"], output_names=["q"],
                          units={"u": "m/s", "v": "m/s", "q": "m^2/s"})
report = check_model(black_box, probes)
print(black_box.contract.framework, "|", black_box.contract.gradient_source, "|", report.status)
for check in report.results:
    print(f"  {check.status:<8} {check.name} — {check.message}")

module = torch.nn.Linear(2, 1, bias=False)
with torch.no_grad():
    module.weight.copy_(torch.tensor([[1.0, 2.0]]))
analytic = from_torch(module, input_names=["u", "v"], output_names=["q"])
print(analytic.contract.gradient_source, "|", check_model(analytic, probes).status)
print(black_box.jacobian(probes).reshape(3, 1, 2)[:, :, :].tolist())
```

**What to expect.** `callable | finite differences | pass`, then four `pass` rows (output shape, finite outputs,
determinism, units) and two `not run` ones that are the honest answer rather than a defect: the gradient check has no
second derivative source to compare against when the adapter declares finite differences, and the stateful protocol
check has no state to follow. Then `analytic | pass` for the torch adapter, whose Jacobian came from autograd and was
compared with central differences — and `[[[1.0, 2.0]], [[1.0, 2.0]], [[1.0, 2.0]]]` for the black-box Jacobian,
which is the correct gradient of `u + 2v` obtained by differencing. A torch model whose analytic Jacobian is replaced
by zeros fails that check; the claim is tested, not trusted. Frameworks that run in float32 (keras, jax) are probed at
step `1e-3`, because the default `1e-6` is below float32 resolution and fails spuriously.

## An artifact opened without running its author's code

```python
import pickle
import tempfile
from pathlib import Path

import torch

from pinneapple_veriphysics.model_adapter import UnsafeArtifact, require_safe_artifact

folder = Path(tempfile.mkdtemp())

torch.save(torch.nn.Linear(2, 1).state_dict(), folder / "weights.pt")
print(require_safe_artifact(folder / "weights.pt"))

class Payload:
    def __reduce__(self):
        return (print, ("code ran on load",))

(folder / "hostile.pt").write_bytes(pickle.dumps(Payload()))
try:
    require_safe_artifact(folder / "hostile.pt")
except UnsafeArtifact as refusal:
    print("refused:", str(refusal)[:75])

(folder / "model.pkl").write_bytes(b"x")
try:
    require_safe_artifact(folder / "model.pkl")
except UnsafeArtifact as refusal:
    print("refused:", str(refusal)[:75])
```

**What to expect.** `{'format': 'torch', 'size_mb': 0.0018…, 'tensors': 2, 'parameters': 3}` for the plain state
dict, and nothing on stdout that says `code ran on load` — the hostile payload is refused before it is unpickled, as
`torch refused hostile.pt as an unweighted pickle (UnpicklingError); this loader never falls back to
weights_only=False`. The unknown suffix is refused too: `.pkl is not a model format this loader opens (.onnx, .pt,
.pth, .ckpt): an unknown artifact is not a safe one`. A file over the size cap is refused before it is opened, and
`from_onnx_file` runs `onnx.checker` on the graph before any inference session exists.

## A model with no dataset and no record behind it

The adapter above still assumes someone can describe the model's *files*. The common case is harder: a
`torch.nn.Module` trained elsewhere, no dataset, no case, no record — only a forward pass. That is enough.

```python
import torch

from pinneapple_veriphysics.external_model import Field, ModelSchema, verify_external_model

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
schema = ModelSchema(
    inputs=(Field("u", bounds=(-1.0, 1.0)), Field("v", bounds=(-1.0, 1.0))),
    outputs=(Field("q", unit="Pa", bounds=(-10.0, 10.0)),),
)
report = verify_external_model(model, schema)
print(report.status, f"coverage {report.coverage:.0%} ({len(report.ran)} of {len(report.results)} checks ran)")
for row in report.results:
    print(f"  {row.status:<7} {row.name:<22} {row.message[:70]}")
```

**What to expect.** `pass coverage 60% (6 of 10 checks produced a verdict)`, then one row per check: shape, dtype
and device, finiteness, the output bounds the caller declared, sensitivity to each declared input. The four rows that
do not run say what would produce them — a physical residuum needs the caller to supply the equation and its
criterion, and an undeclared unit makes the dimensional checks `NOT RUN` rather than assumed.

`NOT RUN` lowers the coverage and never raises the status: a check that did not run is missing evidence, not a pass.
The sensitivity row is the one that catches a wiring bug rather than an accuracy problem — put `v` on a zero weight
and the row reads `[FAIL] sensitivity to every declared input: 0 — a dead input is a wiring bug`.

## Where it lives

- `pinneapple_veriphysics/model_adapter.py` — `ModelContract`, `PhysicsModel`, the seven `from_*` constructors,
  `require_safe_artifact`, `SAFE_ARTIFACTS`, `UnsafeArtifact`, `from_onnx_file`, `check_model`, `DEFAULT_STEP`.
- `pinneapple_veriphysics/access.py` — `ModelAccess`, `access`, `enabled`, `describe`: the capability descriptor that
  decides which checks run.
- `pinneapple_veriphysics/check_record.py` — `CheckReport`, `CheckResult`; `pinneapple_veriphysics/findings.py` —
  `PASS`, `FAIL`, `WARNING`, `NOT_RUN`.
- Tests: `tests/test_external_model_adapters.py` (one per framework, the honest-gradient test, and the artifact
  refusals), `tests/test_model_access.py`.
