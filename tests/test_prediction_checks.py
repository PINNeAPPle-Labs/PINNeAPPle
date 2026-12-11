import numpy as np
from pinneapple.prediction_checks import verify_prediction


def test_prediction_checks():
    p = {"fields": [[1.],[2.]], "coordinates": [[0.,0.],[1.,0.]]}
    good = verify_prediction(p, checks={"residual": (lambda p: [0.01], .1)})
    assert good["status"] == "CHECKS_PASSED"
    assert not good["approved_for_prediction"]
    bad = verify_prediction(p, checks={"residual": (lambda p: [1.], .1)})
    assert bad["status"] == "REJECTED"
    missing = verify_prediction(p, checks={"residual": (lambda p: [np.nan], .1)})
    assert missing["status"] == "NOT_EVALUATED"
