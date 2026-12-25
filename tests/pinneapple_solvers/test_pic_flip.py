"""Experimental PIC/FLIP MAC projection and transport verification."""
import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.pic_flip import (
    PICFLIP2D,
    PICFLIPConfig,
    divergence,
    project_mac,
)


def test_random_velocity_projection():
    rng = np.random.default_rng(2026)
    liquid = np.zeros((16, 12), bool)
    liquid[:9, :7] = True
    u, v = rng.normal(size=(17, 12)), rng.normal(size=(16, 13))
    U, V, P = project_mac(u, v, liquid, .05, 1000, .01)
    assert np.max(np.abs(divergence(U, V, .05)[liquid])) < 1e-10
    assert np.all(U[[0, -1]] == 0)
    assert np.all(V[:, [0, -1]] == 0)
    assert np.all(P[~liquid] == 0)


def test_hydrostatic_pressure_refines():
    errors = []
    for n in (8, 16, 32):
        h = 1/n
        c = PICFLIPConfig(nx=n, ny=n, dx=h)
        sim = PICFLIP2D.rectangle(c, n, n//2)
        sim.advance(.01)
        p_exact = c.density*9.81*(.5-(np.arange(n//2)+.5)*h)
        p = sim.pressure[:, :n//2]
        errors.append(np.max(np.abs(p-p_exact)))
        assert np.max(np.abs(sim.velocities)) < 1e-12
        assert sim.history[-1]["divergence_after_1_s"] < 1e-10
    np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], 2., rtol=1e-10)


def test_p2g_partition_and_blending():
    c = PICFLIPConfig(nx=12, ny=12, dx=.1, gravity=(0., 0.), flip_ratio=1)
    x = np.array([[.41, .41], [.415, .41], [.42, .41], [.425, .41]])
    v = np.array([[.8, 0], [-.8, 0], [.8, 0], [-.8, 0]])
    sim = PICFLIP2D(c, x, v, particle_mass=.5)
    _, _, mass, momentum = sim._grid()
    np.testing.assert_allclose(mass, [2, 2])
    np.testing.assert_allclose(momentum, (.5*v).sum(axis=0), atol=1e-14)
    pic = PICFLIP2D(PICFLIPConfig(nx=12, ny=12, dx=.1, gravity=(0., 0.), flip_ratio=0),
                   x, v, particle_mass=.5)
    sim.advance(.002)
    pic.advance(.002)
    assert np.linalg.norm(sim.velocities) > 5*np.linalg.norm(pic.velocities)


@pytest.mark.parametrize("ratio", [0., .5, 1.])
def test_tank_release_mass_cfl_projection(ratio):
    sim = PICFLIP2D.rectangle(PICFLIPConfig(nx=18, ny=12, dx=.05, flip_ratio=ratio), 6, 8)
    start = sim.positions.copy()
    sim.advance(.12)
    assert np.max(np.linalg.norm(sim.positions-start, axis=1)) > .005
    assert sim.time == pytest.approx(.12)
    assert np.isfinite(sim.positions).all()
    assert (sim.positions >= 0).all() and (sim.positions < [.9, .6]).all()
    for s in sim.history:
        assert s["p2g_mass_error_kg"] < 1e-10
        assert s["mass_kg"] == pytest.approx(sim.mass*len(start))
        assert s["projected_cfl"] <= .4*(1+1e-12)
        assert s["divergence_after_1_s"] < 1e-10


def test_unsupported_full_tank_and_bad_inputs():
    with pytest.raises(ValueError, match="fully filled"):
        PICFLIP2D.rectangle(PICFLIPConfig(nx=4, ny=4), 4, 4)
    with pytest.raises(ValueError):
        PICFLIPConfig(flip_ratio=1.2)
    with pytest.raises(ValueError):
        PICFLIP2D(PICFLIPConfig(), [[-1, 1]], particle_mass=1)
