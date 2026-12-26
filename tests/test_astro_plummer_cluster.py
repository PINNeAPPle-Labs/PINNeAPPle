import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.stats import kstest

from pinneapple_physics.astro import plummer_cluster as cluster


def test_mass_and_projection_integrals():
    for r in (0.5, 1.0, 3.0):
        assert quad(lambda x: 4*np.pi*x*x*cluster.density(x), 0, r)[0] == pytest.approx(cluster.enclosed_mass(r))
        assert 2*quad(lambda z: cluster.density(np.hypot(r, z)), 0, np.inf)[0] == pytest.approx(cluster.projected_density(r))
        assert quad(lambda x: 2*np.pi*x*cluster.projected_density(x), 0, r)[0] == pytest.approx(cluster.projected_mass(r))
        # Jeans equation integral for isotropic spherical distribution.
        integrand = lambda x: cluster.density(x)*x/(1+x*x)**1.5
        sr2 = lambda x: quad(integrand, x, np.inf)[0]/cluster.density(x)
        p = 2*quad(lambda z: cluster.density(np.hypot(r,z))*sr2(np.hypot(r,z)), 0, np.inf)[0]
        assert p/cluster.projected_density(r) == pytest.approx(cluster.projected_dispersion(r)**2, rel=2e-4)


def test_phase_space_sampling():
    x, v = cluster.sample_equilibrium(20000, seed=9)
    assert np.all(cluster.specific_energy(x, v) < 0)
    assert kstest(np.linalg.norm(x, axis=1), cluster.enclosed_mass).statistic < 0.015
    assert kstest(np.linalg.norm(x[:, :2], axis=1), cluster.projected_mass).statistic < 0.015
    assert cluster.virial_ratio(x, v) == pytest.approx(1, abs=0.03)


def test_refinement_and_independent_dop853():
    x, v = cluster.sample_equilibrium(24, seed=3)
    def rhs(t, s):
        a, b = s.reshape(2, -1, 3)
        return np.r_[b.ravel(), cluster.acceleration(a).ravel()]
    ref = solve_ivp(rhs, (0,4), np.r_[x.ravel(),v.ravel()], method="DOP853", rtol=1e-11, atol=1e-13).y[:, -1]
    errs = []
    for steps in (80, 160, 320):
        res = cluster.evolve(x, v, 4, steps)
        results = np.r_[res.position[-1].ravel(), res.velocity[-1].ravel()]
        errs.append(np.linalg.norm(results-ref))
        assert res.max_absolute_angular_momentum_error < 1e-10
        assert res.max_relative_energy_error < 0.01
    assert errs[0]/errs[1] > 3.8
    assert errs[1]/errs[2] > 3.8


def test_bad_inputs():
    with pytest.raises(ValueError):
        cluster.enclosed_mass(-1)
    with pytest.raises(ValueError):
        cluster.sample_equilibrium(0)
    x, v = cluster.sample_equilibrium(2)
    with pytest.raises(ValueError):
        cluster.evolve(x, v, 4, 8, 5)
    with pytest.raises(ValueError):
        cluster.evolve(x, v, np.nan, 8)
