import numpy as np

from run import GROUPS, HORIZONS, LAGS, NOISE, N, DT, integrate, rhs, study, windows


def test_independent_short_time_convergence_and_equilibria():
    info = study()
    assert info["equilibrium_rhs_l2"] < 1e-12
    assert info["equilibrium_error"] < 1e-10
    assert all(a > b for a, b in zip(info["relative_l2"], info["relative_l2"][1:]))
    assert info["observed_order"][-1] > 3.8
    assert np.array_equal(integrate(np.zeros(3), np.arange(4)*DT), np.zeros((4,3)))
    assert np.array_equal(rhs(0, np.zeros(3)), np.zeros(3))


def test_group_disjoint_and_window_causal():
    assert set(GROUPS["train"]).isdisjoint(GROUPS["dev"])
    assert set(GROUPS["train"]).isdisjoint(GROUPS["locked"])
    assert set(GROUPS["dev"]).isdisjoint(GROUPS["locked"])
    clean = np.arange(20*N*3, dtype=float).reshape(20,N,3)
    observed = np.stack([clean + j*1e5 for j in range(len(NOISE))])
    x,y,group,noise,t = windows(clean, observed, GROUPS["locked"])
    for i in (0, len(x)//2, len(x)-1):
        np.testing.assert_array_equal(x[i,:-1], observed[noise[i],group[i],t[i]-LAGS+1:t[i]+1].ravel())
        np.testing.assert_array_equal(y[i], clean[group[i],t[i]+np.asarray(HORIZONS)].ravel())
        assert x[i,-1] == NOISE[noise[i]]
        assert min(HORIZONS)>0
    assert set(group)==set(GROUPS["locked"])
