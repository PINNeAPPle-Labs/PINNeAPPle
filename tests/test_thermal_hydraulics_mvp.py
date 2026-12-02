import math

import pytest

from pinneapple_systems.process_components.thermal_hydraulics import cylindrical_ua, duct_hydraulics


def test_laminar_pipe():
    d = 0.01
    area = math.pi*d*d/4
    result = duct_hydraulics(0.001, 1000, 0.001, area, d, 2)
    assert result["pressure_drop_pa"] == pytest.approx(128*0.001*2*0.001/1000/(math.pi*d**4))


def test_fouling_reduces_ua():
    clean = cylindrical_ua(.01,.012,2,15,100,200)
    assert cylindrical_ua(.01,.012,2,15,100,200,.001) < clean


def test_invalid_geometry():
    with pytest.raises(ValueError):
        cylindrical_ua(.02,.01,2,15,100,200)
