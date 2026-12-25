"""Pure vector-calculus classroom checks."""
import numpy as np

from pinneapple_science.abstract_divergence_reference import exact, generate, surface, volume


def test_independent_unit_cube():
    b=np.array([[0,0,0],[1,1,1]])
    c=np.array([1,0,0,0,0,0])
    np.testing.assert_allclose(exact(b,c),1)
    np.testing.assert_allclose(surface(b,c,4),1)
    np.testing.assert_allclose(volume(b,c,4),1-1/64)


def test_cross_term_surface_and_volume():
    b=np.array([[0,0,0],[1,1,1]])
    c=np.array([0,1,0,0,0,0])
    np.testing.assert_allclose(exact(b,c),1/3)
    np.testing.assert_allclose(surface(b,c,4),volume(b,c,4),atol=1e-13)


def test_grouped_geometry_quadrature_convergence():
    d=generate()
    assert d["bounds"].shape==(20,2,3)
    for key in ("volume_relative_error","surface_relative_error","theorem_residual"):
        e=d[key]
        np.testing.assert_allclose(e[:,:-1]/e[:,1:],4,atol=1e-9)
