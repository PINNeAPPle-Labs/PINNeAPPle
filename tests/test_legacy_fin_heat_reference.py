"""Independent analytical and actual native steady fin smoke."""

import os
import shutil

import numpy as np
import pytest

from benchmarks.industrial.legacy_fin_heat.run import TB, TI, TIERS, L, analytic, native


def test_analytic_and_original_grid():
    x = np.linspace(0, L, 100)
    a = analytic(x)
    assert a[0] == pytest.approx(TB)
    assert np.all(np.diff(a) < 0)
    assert a[-1] > TI
    assert TIERS[1] == (50, 4, 2)


@pytest.mark.skipif(
    not (os.getenv("PINNEAPPLE_CCX") or shutil.which("ccx")),
    reason="actual CCX required",
)
def test_native_original_fin(tmp_path):
    r = native(tmp_path / "native", 1)
    assert r["original"] and r["native_flux_available"]
    assert r["base_error_C"] == 0
    assert r["analytic_relative_l2"] < 0.01
    assert r["energy_relative_error"] < 1e-4
    assert r["free_residual_excess_over_rounding_bound_W"] < 1e-10
