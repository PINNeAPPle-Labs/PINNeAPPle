import pytest

from pinneapple_systems.process_components.distributed_exchanger import counterflow_profile
from pinneapple_systems.process_components.exchanger_reference import (
    annular_laminar_pressure_drop,
    counterflow_fv,
)


@pytest.mark.parametrize("ch,cc",[(1000,1000),(1000,2000),(2000,1000)])
def test_grid_convergence(ch,cc):
    exact=counterflow_profile(80,20,ch,cc,1200,5)["heat_duty_w"]
    errors=[]
    for n in (20,80,320):
        r=counterflow_fv(80,20,ch,cc,1200,5,n)
        errors.append(abs(r["heat_duty_w"]-exact))
        assert r["energy_relative_error"]<1e-9
    assert errors[2]<errors[1]<errors[0]
    assert errors[2]/exact<.005


def test_annulus():
    a=annular_laminar_pressure_drop(.001,1000,.001,.01,.02,1)
    assert a>0
    assert annular_laminar_pressure_drop(.002,1000,.001,.01,.02,1)==pytest.approx(2*a)
    with pytest.raises(ValueError):
        annular_laminar_pressure_drop(100,1000,.001,.01,.02,1)
