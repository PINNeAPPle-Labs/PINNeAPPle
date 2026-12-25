import numpy as np
import pytest

from run import GROUPS, HORIZONS, LAGS, N, audit_native, verify_raw, windows


def test_exact_transitions_and_tamper():
    rng = np.random.default_rng(42)
    inc = rng.standard_normal((20, N))
    state = np.cumsum(inc, axis=1)
    report = audit_native(inc, state)
    assert all(v["mean_z"] < 4 and v["variance_z"] < 4 for v in report.values())
    state[0, 10] += 1
    with pytest.raises(ValueError, match="path/increment mismatch"):
        verify_raw(inc, state)


def test_group_causal_features_and_target():
    assert len(set().union(*map(set, GROUPS.values()))) == 20
    assert sum(map(len, GROUPS.values())) == 20
    state = np.arange(20 * N, dtype=float).reshape(20, N) ** 2
    x, y, g, t, current = windows(state, GROUPS["locked"])
    assert set(g) == set(GROUPS["locked"])
    for i in (0, len(x) // 2, len(x) - 1):
        np.testing.assert_array_equal(
            x[i], np.diff(state[g[i], t[i] - LAGS : t[i] + 1])
        )
        np.testing.assert_array_equal(
            y[i], state[g[i], t[i] + np.asarray(HORIZONS)] - current[i]
        )
        assert current[i] == state[g[i], t[i]]
