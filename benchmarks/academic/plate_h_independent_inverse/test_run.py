import numpy as np

from run import (
    GROUPS,
    H_GRID,
    REFERENCE,
    SENSOR_FRACTIONS,
    fv,
    posterior,
    sensor_fv,
    spectral,
    spectrum_at,
    study,
)


def test_uniform_heat_analytic_and_energy():
    r = study()
    assert r["uniform_heat_analytic_max_error_C"] < 1e-8
    assert all(
        g["energy_relative"] < 1e-9 and g["local_relative_l2"] < 1e-7
        for g in r["ledgers"]
    )
    assert r["sensor_rmse_C"][-1] < r["sensor_rmse_C"][0]
    assert r["sensor_rmse_C"][-1] < 0.05


def test_independent_spectral_mean_and_fv_source():
    g = REFERENCE.copy()
    h = 15.0
    c = spectral(g, h)
    np.testing.assert_allclose(c[0, 0], g[-2] / (2 * h * g[0] * g[1]))
    _, _, _, ledger = fv(g, h, 48, 30)
    np.testing.assert_allclose(ledger["input_W"], g[-2])
    np.testing.assert_allclose(ledger["face_loss_W"], g[-2])


def test_posterior_sensor_isolation_and_grid_normalization():
    g = REFERENCE
    xy = SENSOR_FRACTIONS * g[:2]
    observations = spectrum_at(g, spectral(g, 15.0), xy[:, 0], xy[:, 1])
    gp = np.stack([sensor_fv(g, h)[0] for h in H_GRID])
    w, d, _n, mu = posterior(gp, observations[:8], np.log(15.0), 0.3, 7)
    gp[:, 8:] += 500.0
    w2, d2, _n2, mu2 = posterior(gp, observations[:8], np.log(15.0), 0.3, 7)
    np.testing.assert_array_equal(w, w2)
    np.testing.assert_array_equal(d, d2)
    np.testing.assert_allclose(mu2[8:] - mu[8:], 500.0)
    assert abs(np.median(d) - 15.0) < 1.0
    assert len(set().union(*map(set, GROUPS.values()))) == 20
    assert sum(map(len, GROUPS.values())) == 20
