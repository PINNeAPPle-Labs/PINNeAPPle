# FormaMech adapter (experimental)

This optional bridge connects [FormaMech](https://github.com/BBahtiri/formamech)
mechanical surrogate bundle inference with PINNeAPPle's external solver ecosystem.

FormaMech is authored by Betim Bahtiri and contributors and is licensed under
MIT; the connector is original PINNeAPPle code and does not bundle upstream source.
The repository's original license remains applicable to FormaMech itself.

## Supported integration

- Load a FormaMech model bundle and request using the upstream Python runtime.
- Return the original prediction payload (including any displacement/stress fields)
  and retain the upstream `verdict` and `claim_level` as separate metadata.
- Refuse unknown, missing, rejected, or outside-envelope upstream claims.
- Report PINNeAPPle VeriPhysics as **NOT_RUN**. Upstream qualification is not
  independent validation and must never be presented as VeriPhysics approval.
- Keep base PINNeAPPle imports usable without FormaMech installed.

## Setup

FormaMech currently requires Python >=3.11,<3.14. Install it separately from
the source repository in a compatible environment, with its `runtime` extra;
see the upstream installation documentation. It is **not** a PINNeAPPle
mandatory dependency.

```python
from pinneapple_simulation.external_solvers.formamech_bridge import predict_formamech

# Non-strict mode returns evidence for review; not an approved prediction.
assessment = predict_formamech(
    "path/to/formamech/bundle",
    "path/to/request.json",
    strict=False,
)
print(assessment.upstream_verdict)
print(assessment.veriphysics_status)  # NOT_RUN
print(assessment.reasons)
```

`strict=True` (the default) fails closed until a separate independent
verification procedure is implemented. This is deliberate.

## Next phase

Implement a real FEM-vs-surrogate validation for matching load cases and meshes,
including field mappings, absolute/relative norms, stress quantities, boundary
checks and separate numerical-solver evidence; then issue a VeriPhysics decision
record. Only after those checks may an approval state be emitted. Add a
backend implementation of the external solver contract when run/stage/cancel
semantics are justified. Advanced FormaMech capabilities (CAD ingestion, training,
optimization, robotics) are **not** integrated by this initial adapter.
