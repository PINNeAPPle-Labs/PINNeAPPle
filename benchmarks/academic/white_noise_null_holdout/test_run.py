import numpy as np
import pytest

from run import GROUPS, HORIZONS, LAGS, SEED, N, audit_native, verify_raw, windows


def test_exact_seeded_white_noise_and_tamper():
    state = np.random.default_rng(SEED).standard_normal((20, N))
    r = audit_native(state)
    assert all(np.isfinite(v["correlation_z"]) for v in r.values())
    assert all(v["pair_count"] * 2 == v["n"] for v in r.values())
    state[0, 10] += 1
    with pytest.raises(ValueError, match="path mismatch"):
        verify_raw(state)


def test_causal_windows_and_disjoint_groups():
    assert len(set().union(*map(set, GROUPS.values()))) == 20
    assert sum(map(len, GROUPS.values())) == 20
    state = np.arange(20 * N, dtype=float).reshape(20, N)
    x, y, g, t, current = windows(state, GROUPS["locked"])
    assert set(g) == set(GROUPS["locked"])
    for i in (0, len(x) // 2, len(x) - 1):
        np.testing.assert_array_equal(x[i], state[g[i], t[i] - LAGS + 1 : t[i] + 1])
        np.testing.assert_array_equal(y[i], state[g[i], t[i] + np.asarray(HORIZONS)])
        assert current[i] == state[g[i], t[i]]
