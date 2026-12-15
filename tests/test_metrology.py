"""A measurement carries its instrument, and a numerical agreement is never called an experiment."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_veriphysics.metrology import (
    ANALYTICAL,
    EXPERIMENTAL,
    NUMERICAL,
    Calibration,
    Evidence,
    Instrument,
    Measurement,
    MislabeledEvidence,
    Repeatability,
    classify,
    compare,
    record,
    require_experimental,
)

CAL = Calibration(points=[(0.0, 0.2), (50.0, 50.1), (100.0, 100.4)], t=1.0, reference="ITS-90",
                  certificate="CERT-1")


def _instrument(**kwargs) -> Instrument:
    base = {"name": "TC-1", "model": "K-type", "serial": "SN1234", "range": (0.0, 400.0), "unit": "degC",
            "resolution": 0.1, "calibration": CAL}
    return Instrument(**{**base, **kwargs})


# ---------------------------------------------------------------------------
# the measurement carries everything
# ---------------------------------------------------------------------------

def test_a_stored_measurement_keeps_its_instrument_calibration_and_repeatability():
    m = Measurement(value=99.9, instrument=_instrument(), repeatability=Repeatability(n=5, std=0.08), t=12.5)
    stored = record(m)
    assert stored["instrument"]["serial"] == "SN1234"
    assert stored["instrument"]["calibration"]["certificate"] == "CERT-1"
    assert stored["repeatability"] == {"n": 5, "std": 0.08, "standard_uncertainty": pytest.approx(0.08 / np.sqrt(5))}
    assert stored["corrected"] == pytest.approx((99.9 - 0.2) / CAL.slope)
    assert stored["t"] == 12.5 and stored["unit"] == "degC"


def test_a_number_without_an_instrument_is_not_stored():
    with pytest.raises(TypeError, match="bare number has no instrument"):
        record(99.9)


def test_a_reading_outside_the_instruments_range_is_refused():
    with pytest.raises(ValueError, match="outside TC-1's range"):
        Measurement(value=500.0, instrument=_instrument())


def test_the_uncertainty_is_the_repeatability_or_the_resolution():
    repeat = Measurement(50.0, _instrument(), Repeatability(n=9, std=0.3))
    assert repeat.standard_uncertainty == pytest.approx(0.1)          # s / sqrt(n)
    ronly = Measurement(50.0, _instrument(resolution=0.5))
    assert ronly.standard_uncertainty == pytest.approx(0.5 / np.sqrt(12.0))   # rectangular half-width
    with pytest.raises(ValueError, match="at least two repeats"):
        Repeatability(n=1, std=0.1)


def test_the_calibration_says_what_it_corrects_and_how_well_it_fits():
    assert CAL.slope == pytest.approx(1.002, abs=1e-3)
    assert CAL.offset == pytest.approx(0.2)
    assert CAL.residual_std > 0.0
    assert CAL.corrected(100.4) == pytest.approx((100.4 - 0.2) / CAL.slope)
    with pytest.raises(ValueError, match="increasing reference values"):
        Calibration(points=[(10.0, 1.0), (5.0, 2.0)])


def test_an_instrument_without_a_unit_or_a_range_is_refused():
    with pytest.raises(ValueError, match="not a range"):
        _instrument(range=(1.0, 1.0))
    with pytest.raises(ValueError, match="declares no unit"):
        _instrument(unit="")
    with pytest.raises(ValueError, match="resolution must be positive"):
        _instrument(resolution=0.0)


# ---------------------------------------------------------------------------
# the separation rule
# ---------------------------------------------------------------------------

def test_the_source_is_decided_by_the_evidence_not_by_the_label():
    m = Measurement(50.0, _instrument(), Repeatability(n=4, std=0.1))
    assert classify(measurements=[m]) == EXPERIMENTAL
    assert classify(closed_form=True) == ANALYTICAL
    assert classify(other_discretisation=True) == NUMERICAL
    assert classify(residual=1e-6) == NUMERICAL      # a residual with no reference behind it is the weakest claim
    with pytest.raises(ValueError, match="needs something to classify"):
        classify()


def test_a_numerical_agreement_passes_through_and_an_experiment_without_measurements_does_not():
    numerical = Evidence(source=NUMERICAL, reference="two meshes", residual=1e-3)
    assert require_experimental([numerical]) == [numerical]

    fake = Evidence(source=EXPERIMENTAL, reference="FEA vs the bench", residual=0.01)
    with pytest.raises(MislabeledEvidence, match="labelled experimental but carries no measurements"):
        require_experimental(fake)


def test_a_measurement_without_a_serial_or_a_calibration_cannot_be_experimental():
    uncalibrated = _instrument(calibration=Calibration())
    m = Measurement(50.0, uncalibrated, Repeatability(n=3, std=0.1))
    claim = Evidence(source=EXPERIMENTAL, reference="bench", residual=0.0, measurements=[m])
    with pytest.raises(MislabeledEvidence, match="no serial or no calibration points"):
        require_experimental(claim)

    anonymous = _instrument(serial="")
    with pytest.raises(MislabeledEvidence, match="cannot be called experimental"):
        classify(measurements=[Measurement(50.0, anonymous, Repeatability(n=3, std=0.1))])


def test_a_comparison_against_measurements_is_experimental_and_carries_its_instruments():
    instruments = [_instrument() for _ in range(4)]
    measured = [Measurement(v, instruments[i], Repeatability(n=5, std=0.1)) for i, v in enumerate([10.0, 20.0,
                                                                                                   30.0, 40.0])]
    # s/sqrt(5) = 0.045 is the uncertainty of the mean, so 0.02 is inside one sigma on every point
    predicted = [m.corrected + 0.02 for m in measured]
    evidence = compare(predicted, measured)
    assert evidence.source == EXPERIMENTAL
    assert evidence.within_uncertainty is not None
    assert evidence.detail["n"] == 4 and evidence.detail["within_one_sigma"] == 4
    assert evidence.detail["unit"] == "degC"
    require_experimental([evidence])                            # it passes because it is one
    with pytest.raises(ValueError, match="predictions for"):
        compare([1.0, 2.0], measured)


def test_the_evidence_says_whether_the_residual_is_inside_the_uncertainty():
    inside = Evidence(source=NUMERICAL, reference="r", residual=0.01, uncertainty=0.05)
    outside = Evidence(source=NUMERICAL, reference="r", residual=0.2, uncertainty=0.05)
    silent = Evidence(source=NUMERICAL, reference="r", residual=0.2)
    assert inside.within_uncertainty is True
    assert outside.within_uncertainty is False
    assert silent.within_uncertainty is None
    with pytest.raises(ValueError, match="source must be one of"):
        Evidence(source="trust me", reference="r", residual=0.0)
