import pytest

from pinneapple_systems.process_components.cht_postprocess import exchanger_indicators, reduce_patch


def patch(sign,t,p):
    return dict(mass_flux=[sign*.25,sign*.75],temperature=[t,t],pressure=[p,p],area=[1,2])

def test_balanced_exchanger():
    patches={"hotInlet":patch(-1,350,120000),"hotOutlet":patch(1,330,110000),
             "coldInlet":patch(-1,290,115000),"coldOutlet":patch(1,310,110000)}
    result=exchanger_indicators(patches,4200,4200,steady_state_confirmed=True)
    assert result["heat_duty_w"]==pytest.approx(84000)
    assert result["energy_relative_error"]==pytest.approx(0)
    assert result["hot_pressure_drop_pa"]==pytest.approx(10000)
    assert result["qualification"]=="not_qualified"
    assert exchanger_indicators(patches,4200,4200)["heat_duty_w"] is None

def test_weighting_and_reverse_flow():
    r=reduce_patch([-.25,-.75],[300,340],[100,200],[1,3],-1)
    assert r["temperature_k"]==pytest.approx(330)
    assert r["pressure_pa"]==pytest.approx(175)
    assert reduce_patch([-.1,1],[300,310],[100,100],[1,1],1)["reverse_flow_fraction"]==pytest.approx(.1/1.1)
    with pytest.raises(ValueError):
        reduce_patch([-1],[300],[100],[1],1)
