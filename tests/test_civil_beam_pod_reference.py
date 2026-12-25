"""Genuine full FEA and exact one-snapshot Galerkin projection."""

import numpy as np
import pytest

from benchmarks.industrial.civil_beam_pod.run import full, galerkin, rel


def test_actual_projection():
    r = full([0.2, 0.1, 35.0], mesh=(12, 2, 4))
    y = r["u"].ravel()
    u, checks = galerkin((y / np.linalg.norm(y))[:, None], r)
    assert rel(u, y) < 1e-8
    assert checks["fixed_error"] == 0
    assert checks["energy_relative_error"] < 1e-8
    assert r["force"] < 1e-8


def test_scope():
    with pytest.raises(ValueError):
        full([0.1, 0.1, 35.0])
