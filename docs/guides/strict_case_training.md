# Qualify scientific simulation datasets before surrogate training

Existing `pp.data.load`/preprocess behavior is unchanged when no qualification
profile is provided. Its ingestion audit checks readability and optionally
hashes; it does not assess numerical or physical credibility.

Opt in using `Qualification` from `pinneapple.case_qualification`:

```python
import pinneapple as pp
from pinneapple.case_qualification import Qualification
from pinneapple.case_workflow import CaseWorkflow

profile = Qualification(
    records=reviewed_case_records,
    qoi_limits={"mean_temperature": 0.25},
    conservation_limits={"energy_imbalance": 0.1},
    residual_limit=1e-6,
    projection_limit=0.01,
    qoi_units={"mean_temperature": "K"},
    conservation_units={"energy_imbalance": "W"},
)
data = pp.data.load("manifest.csv", fields={"T": "temperature"},
                    qualification=profile)
decisions = profile.evaluate(data, targets=("T",))
workflow = CaseWorkflow(targets=("T",))
model = pp.surrogate.fit(data, architecture="fno", workflow=workflow)
```

Limits shown are illustrative for a civil heat-transfer problem, not general
engineering recommendations. Each record must be prepared by the case
verifier, using project-specific units, quantities of interest, boundary
conditions and material definitions. See the test fixture for the exact
record layout. For each case:

- `artifacts` maps geometry, result, mesh, solver_log, independent reference,
  convergence, conservation and projection to local paths and SHA-256 hashes.
  Geometry and result must be the actual manifest files.
- The convergence, conservation and projection sidecars are JSON verifier
  exports containing `result_sha256` and the matching measured records.
- `problem` includes equations, steady/transient analysis, inputs, boundary
  conditions and materials with explicit units/value or condition type.
- `solver` includes name/version, outcome and measured residual.
- Mesh and transient time resolution are descending positive sequences of
  three or more actual levels; each QoI provides the measured values and unit
  at each level. The final difference must shrink or remain equal, and be
  below the absolute limit. This screening is not proof of asymptotic order.
- Reference comparisons must identify the independent source and its kind
  (experiment, independent solver, analytic); the reference cannot be the
  same bytes as the simulated field.
- Conservation and projection carry measured errors, and field units are
  explicit. All named numeric fields must be finite and aligned.
- Provenance identifies each run, verifier and configuration. Distinct
  geometry groups cannot alias identical geometry bytes; duplicate run IDs
  or identical result files are rejected.

Missing/ambiguous evidence produces REVIEW; failed measured or observed
checks produce REJECT. Either blocks the entire strict dataset **before
normalization**. The prepared arrays, split metadata and normalizer are
fingerprinted; raw/evidence bytes and decisions are checked again before
training. The case workflow also checks admission before its benchmark
and each adapter factory. The low-level benchmark API does not independently
enforce admission in this change; use CaseWorkflow for strict benchmarks.

This reuses VeriPhysics TrustPolicy for admission. Passing means the
specified evidence contract was supplied and passed the numerical checks
defined above; it is not a model-approval, independent verification of the
solver, authentication of the verifier, ASME qualification, or a substitute
for a simulation engineer. An engineer must independently obtain the
reference data, compute/verify the evidence, set appropriate tolerances,
judge convergence and uncertainty, and establish intended use. Arbitrary
files and self-reported checks do not become trustworthy because they are
hashed. Analytical fixtures in tests demonstrate the contract only.
