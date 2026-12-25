import numpy as np

from run import DT, GROUPS, HORIZONS, LAGS, NOISE, TAU, N, integrate, study, windows


def test_method_of_steps_analytic_and_refinement():
    s = study()
    assert s["equilibrium_rhs_l2"] == 0.0
    assert s["equilibrium_error"] < 1e-10
    assert s["first_interval_analytic_l2"] < 1e-8
    assert np.all(np.diff(s["relative_l2"]) < 0.0)
    assert s["observed_order"][-1] > 1.8
    assert np.array_equal(
        integrate([0.0, 0.0, 0.0], np.arange(40.0)), np.zeros((40, 1))
    )


def test_group_causal_windows_include_delay():
    assert (LAGS - 1) * DT >= TAU
    assert set(GROUPS["train"]).isdisjoint(GROUPS["dev"])
    assert set(GROUPS["train"]).isdisjoint(GROUPS["locked"])
    assert set(GROUPS["dev"]).isdisjoint(GROUPS["locked"])
    clean = np.arange(20 * N, dtype=float).reshape(20, N, 1)
    observed = np.stack([clean + j * 1e5 for j in range(len(NOISE))])
    x, y, g, noise, t = windows(clean, observed, GROUPS["locked"])
    assert set(g) == set(GROUPS["locked"])
    for i in (0, len(x) // 2, len(x) - 1):
        np.testing.assert_array_equal(
            x[i, :-1], observed[noise[i], g[i], t[i] - LAGS + 1 : t[i] + 1].ravel()
        )
        np.testing.assert_array_equal(
            y[i], clean[g[i], t[i] + np.asarray(HORIZONS)].ravel()
        )
        assert min(HORIZONS) > 0
        assert x[i, -1] == NOISE[noise[i]]
