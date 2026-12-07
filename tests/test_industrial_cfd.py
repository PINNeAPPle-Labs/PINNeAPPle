import pytest
from pinneapple_simulation.external_solvers.openfoam import industrial as cfd

def test_missing_solver(tmp_path,monkeypatch):
    (tmp_path/"system").mkdir()
    for name in ("controlDict","fvSchemes","fvSolution","blockMeshDict"):
        (tmp_path/"system"/name).touch()
    monkeypatch.setattr(cfd.shutil,"which",lambda name: None)
    assert cfd.run_case(tmp_path)["status"]=="not_run"

def test_evidence():
    assert cfd.evidence()["mass"]=="NOT_RUN"
    assert cfd.evidence(mass_imbalance=.1)["mass"]=="FAIL"
    assert cfd.gci_three([1.01,1.04,1.16],[1,2,4])["order"]==pytest.approx(2)
    with pytest.raises(ValueError):
        cfd.gci_three([1,2,1],[1,2,4])

def test_regime():
    with pytest.raises(ValueError):
        cfd.CFDConfig(turbulence="LES").solver()
