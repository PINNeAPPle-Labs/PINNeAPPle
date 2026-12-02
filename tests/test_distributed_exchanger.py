import numpy as np
import pytest

from pinneapple_systems.process_components.distributed_exchanger import (
    circular_tube_nusselt,
    counterflow_profile,
)


@pytest.mark.parametrize("ch,cc", [(1000,1000),(1000,2000),(2000,1000)])
def test_profile(ch,cc):
    p = counterflow_profile(80,20,ch,cc,1200,5)
    h,c = np.array(p["hot_temperature"]),np.array(p["cold_temperature"])
    assert h[0] == pytest.approx(80)
    assert c[-1] == pytest.approx(20)
    assert np.all(np.diff(h)<=0)
    assert np.all(np.diff(c)<=0)
    assert ch*(h[0]-h[-1]) == pytest.approx(cc*(c[0]-c[-1]))
    assert np.all(h>=c)
    assert np.allclose(ch*np.diff(h),cc*np.diff(c))


def test_correlations():
    assert circular_tube_nusselt(1000,7,.064) == 3.66
    assert circular_tube_nusselt(10000,7,.03)>3.66
    with pytest.raises(ValueError):
        circular_tube_nusselt(3000,7,.04)
