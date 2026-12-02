"""Contract tests for the optional FormaMech bridge (no FormaMech installation required)."""
import pytest

from pinneapple_simulation.external_solvers.formamech_bridge import (
    FormaMechPredictionRejected,
    assess_formamech_prediction,
    predict_formamech,
)


def test_rejects_unknown_or_missing_claims():
    assessment = assess_formamech_prediction({"displacement": [0.1]})
    assert not assessment.accepted
    assert assessment.veriphysics_status == "NOT_RUN"
    assert len(assessment.reasons) >= 2


def test_upstream_verified_does_not_count_as_veriphysics():
    assessment = assess_formamech_prediction(
        {"verdict": "IN_DOMAIN", "claim_level": "VERIFIED"}
    )
    assert not assessment.accepted
    assert "VeriPhysics" in " ".join(assessment.reasons)
    assert assessment.veriphysics_status == "NOT_RUN"


def test_upstream_rejection_is_not_overridden_by_external_indicator():
    assessment = assess_formamech_prediction(
        {"verdict": "OUT_OF_DOMAIN", "claim_level": "VERIFIED"},
        independent_verification=True,
    )
    assert not assessment.accepted


def test_request_requires_mapping(tmp_path):
    from pinneapple_simulation.external_solvers.formamech_bridge import _read_request
    path = tmp_path / "request.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        _read_request(path)


def test_bridge_mocked_runtime(monkeypatch):
    from pinneapple_simulation.external_solvers import formamech_bridge as bridge

    class FakePrediction:
        def document(self):
            return {"verdict": "IN_DOMAIN", "claim_level": "VERIFIED", "stress": [10]}

    monkeypatch.setattr(
        bridge,
        "_api",
        lambda: (
            lambda path: "bundle",
            lambda bundle, inputs, queries, confidence: FakePrediction(),
            lambda request: ({"force": 5}, ["stress"]),
        ),
    )
    assessment = predict_formamech("unused", {"inputs": {}}, strict=False)
    assert assessment.prediction["stress"] == [10]
    assert not assessment.accepted
    with pytest.raises(FormaMechPredictionRejected):
        predict_formamech("unused", {"inputs": {}}, strict=True)
