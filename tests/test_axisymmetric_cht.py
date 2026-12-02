import numpy as np
import pytest

from pinneapple_systems.process_components.axisymmetric_cht import solve_cht


@pytest.mark.parametrize("tin",[(80,20),(40,40)])
def test_conservation(tin):
    r=solve_cht((.01,.012,.025),1,(.6,16,.6),(100,150),tin,(4,2,4),20)
    t=np.asarray(r["temperature"])
    assert t.shape==(10,20)
    assert t.min()>=min(tin)-1e-8
    assert t.max()<=max(tin)+1e-8
    assert r["energy_relative_error"]<1e-8
    assert r["residual_relative"]<1e-9
    if tin[0]==tin[1]:
        assert np.allclose(t,tin[0])
    else:
        assert r["heat_duty_w"]>0


def test_invalid_geometry():
    with pytest.raises(ValueError):
        solve_cht((.02,.01,.03),1,(.6,16,.6),(100,150),(80,20))
