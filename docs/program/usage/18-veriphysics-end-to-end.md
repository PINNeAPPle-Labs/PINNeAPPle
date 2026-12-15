# 18 — VeriPhysics end to end

VeriPhysics answers one question — may this result be used? — and phase 18 made the answer reachable per pipeline
stage and separable into its three arguments. `pinneapple_veriphysics.stage_gates` is the inventory: eleven stages,
each naming the callable that gates it, resolved by a test so the table cannot drift, plus the mapping from the
program's five words onto the four verdicts the library actually uses. `pinneapple_veriphysics.stages` splits the
verdict into *is the numerics right*, *does it match reality* and *may it be used for this*, as three entry points
whose evidence cannot be substituted one for another. Reach for it before a result leaves your machine.

## Which stage has a gate, and what the words mean

```python
from pinneapple_veriphysics.stage_gates import PROGRAM_VOCABULARY, coverage, ungated

print(len(coverage()), "stages, ungated:", ungated())
for row in coverage():
    print(f"  {row['stage']:<13} {row['gate']}")
print("ERROR ->", PROGRAM_VOCABULARY["ERROR"])
print("NOT RUN ->", PROGRAM_VOCABULARY["NOT RUN"])
```

**What to expect.** `11 stages, ungated: []` — geometry, mesh, problem, solver, dataset, surrogate, inverse,
uncertainty, multiphysics, twin and deployment each resolve to a real callable, e.g. `dataset
pinneapple_data.schema:run_gates`. `ERROR -> None` is deliberate: a check that raised is recorded as `passed=None`
too, so the word has no state of its own — giving it one would let a caller treat a crash as a fourth kind of
evidence. `NOT RUN -> unvalidated (a critical check has passed=None)` says where the word lands and why: a mandatory
check that did not run keeps the case unvalidated and the reason names the check.

## Three answers, not one

```python
from pinneapple_veriphysics.metrology import Calibration, Instrument, Measurement, Repeatability
from pinneapple_veriphysics.stages import (
    application_acceptance, model_validation, numerical_verification,
)

calibration = Calibration(points=[(0.0, 0.0), (100.0, 100.0)], t=0.0, reference="dead weight", certificate="C-1")
gauge = Instrument(name="gauge", model="G", serial="SN-001", range=(0.0, 100.0), unit="kPa",
                   resolution=0.01, calibration=calibration)
measured = [Measurement(value=v, instrument=gauge, repeatability=Repeatability(n=10, std=0.05), t=0.0)
            for v in (10.0, 20.0, 30.0)]

verification = numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4.1e-3, 1.02e-3, 2.6e-4], expected_order=2)
validation = model_validation(predicted=[10.02, 19.98, 30.01], measurements=measured, acceptance=2.0)
acceptance = application_acceptance(verification=verification, validation=validation, use="pressure-drop sizing")
for verdict in (verification, validation, acceptance):
    print(verdict.describe())

try:
    application_acceptance(verification=0.01, validation=validation, use="sizing")
except TypeError as refusal:
    print("refused:", str(refusal)[:80])
```

**What to expect.** Three lines in the library's vocabulary:
`numerical verification: validated -- measured order 1.990 against the 2 the scheme claims (within 10%)`,
`model validation: validated -- the mean normalised residual is 0.21 sigma against an acceptance of 2 sigma, on 3
measurement(s)`, `application acceptance: validated -- accepted for 'pressure-drop sizing'`. Then
`refused: application acceptance takes the verification StageVerdict, not float …`: acceptance takes the two earlier
verdicts, not numbers, so no stage can borrow another's evidence or answer its own question with it. A model
validation given a closed-form reference comes back `unvalidated` and points at `numerical_verification` instead;
two refinements are `unvalidated` rather than a pass or a failure, because an order that was never fitted is not a
claim that was refuted.

## Where it lives

- `pinneapple_veriphysics/stage_gates.py` — `STAGES`, `StageGate`, `resolve`, `coverage`, `ungated`, `VERDICTS`,
  `PROGRAM_VOCABULARY`.
- `pinneapple_veriphysics/stages.py` — `StageVerdict`, `STAGE_NAMES`, `numerical_verification`,
  `model_validation`, `application_acceptance`, `chain`.
- `pinneapple_veriphysics/validation_case.py` — `decide`, the four verdicts with their precedence.
- The gates the table resolves come from `pinneapple_data/schema.py`, `pinneapple_veriphysics/surrogate_gates.py`,
  `uncertainty_gate.py`, `mesh_views.py`, `pinneapple_analysis/inverse_problems/contracts.py`,
  `pinneapple_simulation/multiphysics/components.py`, `pinneapple_systems/digital_twin/api.py`.
- Tests: `tests/test_stage_gates.py`, `tests/test_veriphysics_stages.py`,
  `tests/test_stage_gates_end_to_end.py` (one real case per stage, and a test that fails when a stage has none).
