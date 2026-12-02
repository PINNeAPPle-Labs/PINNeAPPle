import pytest

from pinneapple_veriphysics.exchanger import verify_exchanger


@pytest.mark.parametrize("fidelity,extra",[
    ("F0",{}),("F1",{"f0_f1_agreement":True}),
])
def test_reference_required(fidelity,extra):
    result={"energy_relative_error":0.0,"checks":extra}
    assert verify_exchanger(result,fidelity)["numerical_decision"]=="INSUFFICIENT_EVIDENCE"
    result["checks"].update(fv_agreement=True,fv_energy_balance=True)
    report=verify_exchanger(result,fidelity)
    assert report["numerical_decision"]=="NUMERICALLY_VERIFIED"
    assert report["deployment_authorized"] is False
    result["checks"]["fv_agreement"]=False
    assert verify_exchanger(result,fidelity)["numerical_decision"]=="REJECTED"

def test_fine_grid_energy_required():
    result={"energy_relative_error":0.0,"residual_relative":0.0,"checks":{"mesh_sensitivity":True}}
    assert not verify_exchanger(result,"F2")["ok"]
    result["mesh_comparison"]={"fine_energy_relative_error":0.0}
    assert verify_exchanger(result,"F2")["ok"]
    result["mesh_comparison"]["fine_energy_relative_error"]=float("nan")
    assert verify_exchanger(result,"F2")["numerical_decision"]=="REJECTED"
