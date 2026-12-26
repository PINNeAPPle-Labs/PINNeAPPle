import os

import numpy as np
import pytest
from pinneapple_simulation.julia.lux_linear import fit_lux_affine
from pinneapple_simulation.julia.runtime import JuliaNotAvailable


def test_missing_julia(tmp_path):
    with pytest.raises(JuliaNotAvailable):
        fit_lux_affine(
            tmp_path,
            [[0], [1]],
            [[0], [2]],
            [[2]],
            [[4]],
            train_ids=["a", "b"],
            holdout_ids=["c"],
            executable="missing-julia-runtime",
        )


def test_native_lux_elastic_baseline():
    project = os.environ.get("PINNEAPPLE_TEST_LUX_PROJECT")
    if not project:
        pytest.skip("explicit native Julia Lux project not provided")
    # Independent strain conditions for a dimensionless uniaxial Hooke law.
    x = np.array([[0.01], [0.02], [0.03], [0.04]])
    h = np.array([[0.015], [0.025], [0.035]])
    result = fit_lux_affine(
        project,
        x,
        200 * x,
        h,
        200 * h,
        train_ids=list("abcd"),
        holdout_ids=list("efg"),
        executable=os.environ.get("PINNEAPPLE_TEST_JULIA_EXE", "julia"),
    )
    print(result["diagnostics"])
    assert result["diagnostics"]["holdout_rmse"] < 1e-12
    assert np.allclose(result["weights"], [[200]], rtol=1e-12)
    assert abs(result["bias"][0]) < 1e-12
