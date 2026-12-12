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


def test_postprocessing(tmp_path):
    p=tmp_path/"forces.dat"
    p.write_text("# Time force\n0 (1 2 3)\n1 (4 5 6)\n")
    assert cfd.postprocessing_metric(p,2)==5
    assert "kOmegaSST" in cfd.write_turbulence(tmp_path,cfd.CFDConfig(turbulence="SST")).read_text()


def test_veriphysics_gate():
    from pinneapple_simulation.external_solvers.openfoam.industrial import grade_evidence
    required=["residual","mass","drag"]
    assert grade_evidence({},policy="pinneapple-default")["decision"]=="REVIEW"
    checks=dict.fromkeys(required,"PASS")
    assert grade_evidence(checks,policy="pinneapple-default")["decision"]=="APPROVED"
    checks[required[0]]="FAIL"
    assert grade_evidence(checks,policy="pinneapple-default")["decision"]=="REJECT"


def test_collect_metrics(tmp_path):
    for name,value in (("in", -2),("out",2),("drag",1.5)):
        (tmp_path/name).write_text(f"1 {value}\n")
    metrics=cfd.collect_metrics(tmp_path,solver="simpleFoam",drag_table="drag",drag_column=1,
        inlet_table="in",outlet_table="out",flux_column=1)
    assert metrics["mass_imbalance"]==0
    assert metrics["cd"]==1.5
    assert metrics["residual"] is None

def test_run_and_grade_missing(tmp_path,monkeypatch):
    monkeypatch.setattr(cfd,"run_case",lambda *a,**k:{"status":"not_run"})
    result=cfd.run_and_grade(tmp_path,cfd.CFDConfig(),metric_paths={},policy="pinneapple-default")
    assert result["grade"]["decision"]=="REVIEW"
