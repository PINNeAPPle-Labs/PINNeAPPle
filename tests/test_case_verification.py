from types import SimpleNamespace
import numpy as np
from pinneapple.case_verification import verify_cases


class Bundle:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.manifest = SimpleNamespace(id="case", physics=SimpleNamespace(boundary_conditions=[]))
        self.axes = ("x",)

    def field_array(self, field):
        return self.values


def case(prediction):
    return {"case_id": "held-out", "field": "pressure",
            "predicted": Bundle(prediction), "reference": Bundle([1., 2., 3.])}


def test_accuracy_pass():
    result = verify_cases([case([1., 2., 3.])], required=("accuracy",))
    assert result.status == "APPROVED"


def test_missing_boundary_not_approved():
    result = verify_cases([case([1., 2., 3.])], required=("accuracy", "boundary"))
    assert result.status == "NOT_EVALUATED"


def test_accuracy_failure():
    result = verify_cases([case([4., 5., 6.])], required=("accuracy", "boundary"))
    assert result.status == "REJECTED"
