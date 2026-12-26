"""Independent academic Lorentz trajectory and energy tests."""
import numpy as np
from pinneapple_simulation.electromagnetics import particles as P
from run import simulate


def test_uniform_fields_and_convergence():
    errors=[]
    for n in (100,200,400,800):
        out,x,v,k,exact_k,work=simulate(n)
        assert np.linalg.norm(out["v"],axis=-1).max()/P.C0 < .005
        assert k.max() < 5
        assert np.max(np.abs(k-exact_k)) < 1e-10
        errors.append((np.max(np.linalg.norm(out["x"]-x,axis=-1)),
                       np.max(np.linalg.norm(out["v"]-v,axis=-1)),
                       np.max(np.abs(k-k[0]-work))))
    np.testing.assert_allclose(np.log2(np.asarray(errors[-2])/errors[-1]),(1,2,1),atol=.01)
    out,x,v,k,_,work=simulate()
    assert np.max(np.linalg.norm(out["x"]-x,axis=-1)) < .0005
    assert np.max(np.abs(k-k[0]-work)) < .002


def test_pure_electric_constant_acceleration():
    q,m=-P.Q_E,P.M_E
    E=-1.
    out=P.push([[0,0,0]],[[0,0,1e5]],q,m,E=P.uniform((0,0,E)),
               dt=1e-9,n_steps=100,relativistic=False)
    expected = 1e5 + q*E/m*out["t"]
    np.testing.assert_allclose(out["v"][:,0,2], expected, rtol=1e-12)
    np.testing.assert_allclose(out["kinetic_energy"][:,0],.5*m*expected**2,rtol=1e-12)


def test_pure_magnetic_kinetic_energy_invariant():
    out=P.push([[0,0,0]],[[2e5,1e5,1e5]],-P.Q_E,P.M_E,B=P.uniform((0,0,2e-5)),
               dt=1e-9,n_steps=1000,relativistic=False)
    assert np.max(np.abs(out["kinetic_energy"]-out["kinetic_energy"][0]))/out["kinetic_energy"][0,0] < 1e-12
