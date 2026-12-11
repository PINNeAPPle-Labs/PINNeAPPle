import pytest
from pinneapple.case_benchmark import BenchmarkResult


def trial(name, score, verification, status="ok"):
    return dict(architecture=name, validation_rmse=score,
                verification_status=verification, status=status)


def test_verified_selection():
    result = BenchmarkResult((trial("gnn", .1, "REJECTED"),
                              trial("unet", .2, "APPROVED"),
                              trial("fno", .01, "APPROVED"),
                              trial("fno", .01, "NOT_EVALUATED", "failed")))
    assert result.best()["architecture"] == "unet"
    assert result.best(verified_only=False)["architecture"] == "gnn"


def test_no_approved_candidate():
    with pytest.raises(ValueError, match="No eligible"):
        BenchmarkResult((trial("gnn", .1, "NOT_EVALUATED"),)).best()
