import numpy as np
from evaluate_common_probes import evaluate

def test_affine_stress_and_void():
    # ordering follows native tetrahedron edge definitions
    from pinneapple_simulation.numerical_solvers.tet_fem import _EDGES
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    nodes=np.vstack([vertices,[(vertices[i]+vertices[j])/2 for i,j in _EDGES]])
    E=70000.;nu=.33;stress=15.;U=nodes*np.array([stress/E,-nu*stress/E,-nu*stress/E]);q=np.array([[.15,.15,.15],[.25,.1,.2],[2,2,2]])
    y=evaluate(nodes,np.arange(10)[None],U,q,E,nu)
    np.testing.assert_allclose(y[:2],[stress,stress],rtol=1e-10);assert y[2] is None
