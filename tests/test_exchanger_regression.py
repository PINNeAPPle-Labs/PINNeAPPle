import numpy as np
import pytest

from pinneapple_systems.process_components.axisymmetric_cht import solve_cht
from pinneapple_systems.process_components.design_search import pareto_front
from pinneapple_systems.process_components.exchanger_surrogate import fit_surrogate, predict
from pinneapple_systems.process_components.thermal_expansion import axial_thermal_screen


@pytest.mark.parametrize("profile",["plug","poiseuille"])
def test_cht_flux_and_temperature(profile):
    r=solve_cht((.01,.012,.025),1,(.6,16,.6),(100,150),(80,20),(6,4,6),30,profile)
    a=np.array(r["signed_capacity_rate_w_k"])
    assert a[a>0].sum()==pytest.approx(100)
    assert a[a<0].sum()==pytest.approx(-150)
    assert r["energy_relative_error"]<1e-8
    assert r["residual_relative"]<1e-9
    assert 20<=r["cold_out"]<=80
    assert 20<=r["hot_out"]<=80


def test_surrogate_quadratic_and_guard():
    x=np.linspace(-1,1,100)[:,None]
    y=2+x+3*x*x
    m=fit_surrogate(x,y)
    assert m["heldout_rmse"][0]<1e-4
    assert predict(m,[[0]])[0][0]==pytest.approx(2,abs=1e-4)
    with pytest.raises(ValueError):
        predict(m,[[2]])


def test_surrogate_declared_domain():
    # The campaign declares the box it sampled; the fit answers inside it and refuses
    # outside even when the random training split covered a narrower extent.
    x=np.linspace(.2,.8,100)[:,None]
    y=2+x
    asserted=fit_surrogate(x,y,bounds=([0.],[1.]))
    assert asserted["domain"]=="declared"
    assert predict(asserted,[[.1]])[0][0]==pytest.approx(2.1,abs=1e-6)
    with pytest.raises(ValueError):
        predict(asserted,[[1.1]])
    with pytest.raises(ValueError):
        fit_surrogate(x,y,bounds=([1.],[0.]))


def test_pareto_and_expansion():
    assert pareto_front([[1,3],[2,2],[3,3],[0,0]],[True,True,True,False])==[0,1]
    r=axial_thermal_screen([[100,100],[100,100]],[.01,.015,.02],5,20,1e-5,2e11)
    assert r["free_axial_expansion_m"]==pytest.approx(.004)
    assert r["fully_end_restrained_axial_stress_pa"]==pytest.approx(-160e6)
