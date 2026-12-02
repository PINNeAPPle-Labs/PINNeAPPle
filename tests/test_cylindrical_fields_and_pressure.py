import numpy as np
import pytest

from pinneapple_systems.process_components.cylindrical_fields import legacy_vtk, revolve_field
from pinneapple_systems.process_components.thick_wall import pressure_stress


def test_mesh():
    m=revolve_field([0,1,2],[0,1,2],[[20,30],[40,50]],[0,1],8)
    assert len(m["cells"])==32
    assert len(m["points"])==51
    assert m["types"].count(13)==16
    assert m["types"].count(12)==16
    assert all(len(set(c))==len(c) for c in m["cells"])
    assert "CELL_DATA 32" in legacy_vtk(m)


def test_pressure():
    p=pressure_stress(.01,.02,1e6,2e5)
    assert p["radial_pa"][0]==pytest.approx(-1e6)
    assert p["radial_pa"][-1]==pytest.approx(-2e5)
    assert p["peak_von_mises_pa"]>0
    p=pressure_stress(.01,.02,1e6,1e6)
    assert np.allclose(p["von_mises_pa"],0)
