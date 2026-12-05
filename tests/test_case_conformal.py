import numpy as np
import pytest
from pinneapple.case_conformal import calibrate


def test_group_quantile():
    rows = [{"geometry_id": str(i), "prediction": [0.,0.],
             "reference": [0.,float(i)]} for i in range(1,10)]
    c = calibrate(rows, training_geometry_ids=["train"], alpha=.1)
    assert c.radius == 9
    np.testing.assert_allclose(c.interval([10.])["lower"], [1.])


def test_leakage():
    with pytest.raises(ValueError, match="overlaps"):
        calibrate([{"geometry_id":"train"}], training_geometry_ids=["train"])


def test_insufficient_groups():
    with pytest.raises(ValueError, match="Insufficient"):
        calibrate([{"geometry_id":"a","prediction":[0.],"reference":[1.]}],
                  training_geometry_ids=["train"], alpha=.1)
