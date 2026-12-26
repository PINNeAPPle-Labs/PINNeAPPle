import os

import numpy as np
import pytest
from pinneapple_simulation.julia.lux_nonlinear import fit_lux_mlp


def test_lux_mlp_rejects_group_overlap():
    with pytest.raises(ValueError, match="leakage"):
        fit_lux_mlp(
            ".",
            [[0], [1]],
            [[0], [1]],
            [[2]],
            [[4]],
            train_ids=["g", "h"],
            holdout_ids=["h"],
        )


def test_native_lux_nonlinear_temperature_surrogate():
    project = os.environ.get("PINNEAPPLE_TEST_LUX_PROJECT")
    if not project:
        pytest.skip("explicit native Julia project absent")
    # Dimensionless conductive/radiative response; manufactured data only.
    x = np.linspace(0.5, 1.5, 30)[:, None]
    h = (x[:-1] + x[1:]) / 2
    y = x**4
    result = fit_lux_mlp(
        project,
        x,
        y,
        h,
        h**4,
        train_ids=["train" + str(i) for i in range(len(x))],
        holdout_ids=["held" + str(i) for i in range(len(h))],
        executable=os.environ.get("PINNEAPPLE_TEST_JULIA_EXE", "julia"),
        steps=1500,
    )
    d = result["diagnostics"]
    print(d)
    assert d["holdout_rmse"] < 0.10
    assert d["holdout_rmse"] < 0.20 * d["affine_baseline_rmse"]
    assert d["final_scaled_loss"] < 0.02 * d["initial_scaled_loss"]
