import numpy as np

from pinneapple_systems.process_components.axisymmetric_thermoelastic import (
    solve_radial_thermoelastic,
)


def test_free_uniform_expansion():
    r=np.linspace(.01,.02,101)
    a=1.2e-5
    out=solve_radial_thermoelastic(r,np.full(100,100.),200e9,.3,a,0.,axial_strain=a*100)
    np.testing.assert_allclose(out["radial_displacement_m"],a*100*r,rtol=1e-8,atol=1e-12)
    assert out["peak_von_mises_pa"]<1.

def test_lame_plane_strain():
    r=np.linspace(.01,.02,201)
    p=1e6
    out=solve_radial_thermoelastic(r,np.zeros(200),200e9,.3,0.,0.,inner_pressure=p)
    x=np.asarray(out["r_elements_m"])
    A=p*r[0]**2/(r[-1]**2-r[0]**2)
    B=A*r[-1]**2
    np.testing.assert_allclose(out["hoop_stress_pa"],A+B/x**2,rtol=.002)
    np.testing.assert_allclose(out["radial_stress_pa"],A-B/x**2,rtol=.02,atol=1000)
    assert out["residual_relative"]<1e-7
