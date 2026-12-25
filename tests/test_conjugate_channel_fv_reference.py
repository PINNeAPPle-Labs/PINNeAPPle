"""Independent uniform and variable-heating conservation and refinement."""

import numpy as np
import pytest

from benchmarks.industrial.conjugate_channel_fv.run import independent, native


def test_conservation_and_exact_outlet():
    p = [1, 41.8, 50, 2, 500, 0.3]
    r = native(p)
    assert r["wall_residual"] < 1e-10
    assert r["fluid_residual"] < 1e-10
    assert r["global_residual"] < 1e-10
    assert r["fluid"][-1] == pytest.approx(p[0] * p[4] / p[1])


def test_independent_grid():
    p = [1, 41.8, 50, 2, 500, 0.3]
    errors = []
    for n in (16, 32, 64, 128):
        r = native(p, n)
        w, f = independent(p, r["centers"], r["faces"])
        errors.append(
            np.sqrt(np.mean((r["wall"] - w) ** 2))
            + np.sqrt(np.mean((r["fluid"] - f) ** 2))
        )
    assert np.all(np.diff(errors) < 0)


def test_invalid():
    with pytest.raises(ValueError):
        native([1, 0, 50, 2, 500, 0.3])
