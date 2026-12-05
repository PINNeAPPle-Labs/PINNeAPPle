from pinneapple.surrogate_artifacts import LoadedSpatialModel


def test_historical_approval_not_transferred():
    model = LoadedSpatialModel(None, None, {"architecture": "gnn",
        "historical_verification": {"status": "APPROVED"}}, "cpu")
    report = model.trust_report({"applicability": {"status": "INSIDE_ENVELOPE"}})
    assert report["historical_verification"]["status"] == "APPROVED"
    assert report["prediction_verification_status"] == "NOT_EVALUATED"
    assert report["approved_for_prediction"] is False
