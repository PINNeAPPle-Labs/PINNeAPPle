"""Independent vector-calculus controls: no physical device or field model."""
import numpy as np

from pinneapple_science.abstract_circulation_reference import (
    ellipse_exact,
    generate,
    line_integral,
    polygon_green,
    vertices,
)


def test_circle_and_square_exact():
    # For (-y,x) on a closed unit circle, integral is 2*pi.
    np.testing.assert_allclose(ellipse_exact([0,0],[1,1],1,0),2*np.pi)
    square=np.array([[0,0],[1,0],[1,1],[0,1]])
    np.testing.assert_allclose(line_integral(square,1,0),2)
    np.testing.assert_allclose(line_integral(square,0,1),8/3)
    np.testing.assert_allclose(polygon_green(square,0,1),8/3)


def test_orientation_and_green():
    p=vertices([.2,-.1],[1.2,.8],.7,24)
    q=line_integral(p,.8,.4)
    np.testing.assert_allclose(q,polygon_green(p,.8,.4),atol=1e-13)
    np.testing.assert_allclose(q,-line_integral(p[::-1],.8,.4),atol=1e-13)


def test_geometry_convergence():
    d=generate()
    assert d["params"].shape==(20,7)
    e=d["relative_error"]
    assert np.all(np.log2(e[:,:-1]/e[:,1:])>1.9)
    assert d["green_error"].max()<1e-11
