# Guarantees and limits

[API stability](../../api_stability.md) covers compatibility, not physical accuracy. The evidence
below is deliberately case-specific. Numeric thresholds are the pass criteria asserted by the linked smoke
or regression test; they are not a warranty or measurements for another workload.

| Core area | Checked against | What the check does not cover |
|---|---|---|
| Facade and problem definitions | Burgers evaluation returns finite predictions at the same points as an analytic reference; [PINN task](pinn.md). | An accurate fit, unseen parameters, non-smooth or turbulent flows. |
| Data and CAE contracts | Tests require the same coordinates, connectivity and field values after a mesh round trip; [geometry I/O tests](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/tests/test_core_contracts_geometry_io.py). | Proprietary formats, file variants or units not exercised by those tests. |
| PINN compiler and operators | Polynomial divergence, time and normal derivatives match their exact expressions; [operator tests](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/tests/test_core_contracts_operators_audit_capabilities.py). | Accuracy for arbitrary equations, data or collocation schemes. |
| Architectures, ROMs and training | Finite field training and shape/loss checks on the toy periodic operator in the [operator task](operator.md); numerical comparisons are catalogued in [validation status](../../validation_status.md). | Generalisation across grids, data domains or hardware. |
| Geometry and mesh | Imported unit-cube surface agrees with exact area to relative tolerance 1e-6 in the [STEP task](step.md). | Arbitrary CAD, mesh quality for a solver, or convergence on your geometry. |
| Validation and views | The analytic Laplace field is accepted and a scaled boundary fails the [validation task](validate.md). The separate [visualisation recipe](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/examples/quickstart/11_visualisation.py) exercises rendering; rendering is not a numerical check. | Other physics, unseen regimes, or errors that the selected checks do not exercise. |
| Presets, inverse, uncertainty | The packaged water-main reference passes the [industrial task](industrial.md); the synthetic fin estimate is within 0.5 W/m²K of its known value in the [inverse task](inverse.md). The [uncertainty task](uncertainty.md) checks interval shape and spread, not calibration coverage. | Plant or deployment certification, identifiable parameters in a new experiment, or coverage under distribution shift. |
| FEM/CFD | Manufactured Poisson field checked to maximum absolute error below 0.02 in the [FEM task](fem.md). Separately consult individual solver cases for reference evidence. | A CFD claim inferred from a scalar FEM test, or approval of any external solver/configuration. |

For the executed task blocks, see [the documentation test](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/tests/test_release_task_docs.py).
For interpreter, platform and dependency scope, see [the measured matrix](../../support_matrix.md).
