# 43 — Experimental validation and metrology

`pinneapple_veriphysics.metrology` makes an experiment an object rather than a column of numbers: an instrument with a
range, a resolution and a calibration certificate, a repeatability, and a measurement that carries both. On top of it
sits one rule — the *source* of an agreement is decided by the evidence and not by the label — so that a numerical
agreement is never reported as experimental validation.

## Template

```python
from pinneapple_veriphysics.metrology import (
    Calibration, Evidence, Instrument, Measurement, MislabeledEvidence, Repeatability, classify, compare, record,
    require_experimental,
)

calibration = Calibration(points=[(0.0, 0.2), (50.0, 50.1), (100.0, 100.4)], t=1.0, reference="ITS-90",
                          certificate="CERT-1")
thermocouple = Instrument(name="TC-1", model="K-type", serial="SN1234", range=(0.0, 400.0), unit="degC",
                          resolution=0.1, calibration=calibration)
measured = [Measurement(value, thermocouple, Repeatability(n=5, std=0.08)) for value in (10.0, 20.0, 30.0, 40.0)]

stored = record(measured[0])
print(stored["instrument"]["serial"], stored["instrument"]["calibration"]["certificate"],
      round(stored["corrected"], 4), round(stored["standard_uncertainty"], 5))

evidence = compare([m.corrected + 0.02 for m in measured], measured)   # predictions vs the bench
print(evidence.source, evidence.detail["n"], evidence.detail["within_one_sigma"], evidence.detail["unit"])

print(classify(closed_form=True), classify(other_discretisation=True), classify(measurements=measured))

try:
    require_experimental(Evidence(source="experimental", reference="FEA vs the bench", residual=0.01))
except MislabeledEvidence as exc:
    print("refused:", exc)
try:
    record(99.9)
except TypeError as exc:
    print("refused:", exc)
```

**What to expect.** `SN1234 CERT-1 9.7804 0.03578` — the serial, the certificate, the value corrected by its own
calibration, and the standard uncertainty of the mean (s/√n = 0.08/√5 = 0.0358; with no repeatability it is the
rectangular half-width of the resolution, 0.1/√12). The comparison against the bench reads
`experimental 4 4 degC`: it is experimental *because it carries the instruments*, and all four predictions are inside
one sigma. Then the three sources decided from the evidence: `analytical numerical_reference experimental`.

The two refusals are the point of the module. A numerical agreement relabelled as an experiment is stopped:
`refused: 'FEA vs the bench' is labelled experimental but carries no measurements: agreement with another
discretisation or a closed-form solution is numerical or analytical validation, not experimental`. And a bare number
has no instrument to repeat: `refused: record() takes a Measurement: a bare number has no instrument behind it`.
An instrument with no serial or no calibration points cannot be experimental either — the case that happens when a
report is assembled from a directory of plots.

The three uncertainty contributions (resolution, calibration scatter, repeatability) are carried separately: an
uncertainty budget combining them is not assembled here, and no instrument registry persists a fleet across sessions —
each measurement carries its own copy of its instrument.

## Where it lives

- `pinneapple_veriphysics/metrology.py` — `Calibration` (slope, offset, residual scatter, `corrected`),
  `Repeatability`, `Instrument`, `Measurement`, `record`, `Evidence`, `classify`, `require_experimental`, `compare`,
  `MislabeledEvidence`, `EXPERIMENTAL`/`NUMERICAL`/`ANALYTICAL`.
- `pinneapple_veriphysics/validation_case.py` — `MeasurementEvidence`, `ReferenceComparison`, where a claim reaches a
  report; `airfrans` published-value comparison, TEAM problem 7.
- `pinneapple_systems/process_components/experimental_validation.py` — `compare_measurements`, the residual test with
  no instrument.
- Tests: `tests/test_metrology.py` (11), `tests/test_veriphysics_model_grade.py`.
