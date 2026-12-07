import pytest
from pinneapple_simulation.external_solvers.calculix.industrial import equilibrium,cantilever_tip,euler_buckling,goodman_utilization,sn_life

def test_analytical_evidence():
    assert equilibrium([[-10,0,0]],[10,0,0])==0
    assert cantilever_tip(3,1,1,1)==1
    assert euler_buckling(2,1,1)==pytest.approx(3.141592653589793**2/16)
    assert goodman_utilization(50,100,100,200)==1
    assert sn_life(100,[(100,1e6),(200,1e4)])==pytest.approx(1e6)
    with pytest.raises(ValueError):
        sn_life(300,[(100,1e6),(200,1e4)])


def test_convergence():
    from pinneapple_simulation.external_solvers.calculix.industrial import convergence_study, structural_evidence
    assert convergence_study([.4,.2,.1],lambda h:1+h*h)["status"]=="FAIL"
    assert convergence_study([.2,.1,.05],lambda h:1+h*h)["status"]=="PASS"
    assert structural_evidence()["reference"]=="NOT_RUN"


def test_veriphysics_gate():
    from pinneapple_simulation.external_solvers.calculix.industrial import grade_evidence
    required=["equilibrium","reference","convergence"]
    assert grade_evidence({},policy="pinneapple-default")["decision"]=="REVIEW"
    checks=dict.fromkeys(required,"PASS")
    assert grade_evidence(checks,policy="pinneapple-default")["decision"]=="APPROVED"
    checks[required[0]]="FAIL"
    assert grade_evidence(checks,policy="pinneapple-default")["decision"]=="REJECT"
