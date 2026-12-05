from types import SimpleNamespace
import numpy as np
import pytest
from pinneapple.case_conformal import FieldCalibration
from pinneapple.calibration_artifact import save_calibration, load_calibration


def test_calibration_roundtrip(tmp_path):
    model = SimpleNamespace(metadata={"weights_sha256":"a"},
                            normalizer=SimpleNamespace(mean=np.zeros(2)))
    path = tmp_path / "calibration.json"
    c = FieldCalibration(.1, 2., 20)
    save_calibration(c, model, path, channel=1, unit="Pa")
    assert load_calibration(model,path) == (c,1,"Pa")
    model.metadata["weights_sha256"] = "b"
    with pytest.raises(ValueError, match="does not match"):
        load_calibration(model,path)
