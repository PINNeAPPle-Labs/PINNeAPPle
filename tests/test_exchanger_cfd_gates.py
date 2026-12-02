import pytest

from pinneapple_veriphysics.exchanger_cfd import compare_heat_duty, verify_cfd


def test_f3_policy():
    r=dict(hot_mass_relative_error=0.,cold_mass_relative_error=0.,energy_relative_error=0.,
           patches={n:{"reverse_flow_fraction":0.} for n in ("hotInlet","hotOutlet","coldInlet","coldOutlet")})
    assert verify_cfd(r,{})["numerical_decision"]=="INSUFFICIENT_EVIDENCE"
    e=dict(mesh_verified=True,interfaces_verified=True,solver_completed=True,steady_state_verified=True,
           mesh_duty_relative_change=.01,time_step_duty_relative_change=.01,interface_flux_relative_error=.005)
    out=verify_cfd(r,e)
    assert out["ok"] and not out["deployment_authorized"] and not out["evidence_authenticated"]
    e["interface_flux_relative_error"]=.1
    assert verify_cfd(r,e)["numerical_decision"]=="REJECTED"
    e["interface_flux_relative_error"]=float("nan")
    assert verify_cfd(r,e)["numerical_decision"]=="REJECTED"

def test_comparison():
    out=compare_heat_duty({"F0":{"heat_duty_w":90},"F3":{"heat_duty_w":100}})
    assert out["relative_difference"]["F0"]==pytest.approx(.1)
    with pytest.raises(ValueError):
        compare_heat_duty({"F0":{"heat_duty_w":90}})
