import numpy as np
import pytest
from pinneapple_simulation.oilfield.reservoir import ReservoirConfig, simulate_reservoir
from pinneapple_simulation.oilfield.verification import reservoir_case

def test_conservation_and_bounds():
    r=simulate_reservoir(ReservoirConfig(cells=20),days=10,frames=5)
    assert r.saturation.shape==(6,20)
    assert np.max(np.abs(r.balance_errors()))<1e-8
    assert r.saturation.min()>=0 and r.saturation.max()<=1
    assert np.all(np.diff(r.pressure_pa,axis=1)<=0)
    assert r.saturation[-1,0]>r.saturation[0,0]
    assert reservoir_case(r).assess().status != "validated"

def test_invalid_inputs():
    with pytest.raises(ValueError):
        ReservoirConfig(porosity=0)
    with pytest.raises(ValueError):
        simulate_reservoir(days=-1)
