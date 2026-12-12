import json
import numpy as np
import pytest

def test_demo_mlp(tmp_path):
    pytest.importorskip("meshio")
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from pinneapple.surrogate import demo
    result = demo(models=["mlp"], budget=1, resolution=8, count=10, destination=tmp_path)
    assert result.records[0]["status"] == "COMPLETED", result.records
    assert np.isfinite(result.records[0]["rmse"])
    assert result.records[0]["physical_checks"]
    assert result.records[0]["verification"] == "NOT_EVALUATED"
    assert result.fields["mlp"][0].shape == (8,8)
    result.save(tmp_path / "evidence")
    assert json.loads((tmp_path / "evidence/report.json").read_text())
    assert (tmp_path / "evidence/mlp_fields.png").is_file()

def test_empty_video_rejected(tmp_path):
    from pinneapple.surrogate_experiment import ExperimentResult
    with pytest.raises(ValueError, match="No actual"):
        ExperimentResult().export_video(tmp_path / "demo.mp4")
