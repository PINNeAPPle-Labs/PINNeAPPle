import numpy as np
import pytest
from pinneapple.case_dataset import load


def test_discovery_and_audit(tmp_path):
    (tmp_path/"a.step").write_text("fixture")
    np.save(tmp_path/"a.npy", np.arange(3.))
    data = load(geometry=tmp_path/"*.step", simulations=tmp_path/"*.npy",
                fields={"pressure":"@array"})
    assert len(data) == 1
    np.testing.assert_array_equal(next(iter(data))["fields"]["pressure"], np.arange(3.))
    report = data.audit(hashes=True)
    assert report["ok"]
    assert len(report["cases"][0]["simulation_sha256"]) == 64


def test_unmatched(tmp_path):
    (tmp_path/"a.step").touch()
    np.save(tmp_path/"b.npy", np.arange(3.))
    with pytest.raises(ValueError, match="Unmatched"):
        load(geometry=tmp_path/"*.step", simulations=tmp_path/"*.npy",
             fields={"pressure":"@array"})
