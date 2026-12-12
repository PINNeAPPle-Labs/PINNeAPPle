import pytest
from pinneapple_simulation.electromagnetics.industrial import EMProblem, reference, compare, solve, mesh_convergence

def test_formulations():
    assert EMProblem("electrostatic","datasheet").formulation()[0]=="potential"
    assert EMProblem("eddy","datasheet",50).formulation()[0]=="A-phi"
    assert solve(EMProblem("full_wave","datasheet",1e9),inputs={})["status"]=="not_run"
    with pytest.raises(ValueError):
        EMProblem("magnetostatic","datasheet",50).formulation()

def test_references():
    assert reference("coax",a=.01,b=.02)>0
    assert compare(None,1)["status"]=="NOT_RUN"
    assert compare(2,1)["status"]=="FAIL"
    assert mesh_convergence([.2,.1,.05],lambda h:1+h*h)["status"]=="PASS"
