import os

import pytest
from pinneapple_simulation.julia.neuraloperators_darcy import (
    fit_periodic_darcy_operator,
    manufactured_periodic_darcy,
)


def test_invalid_darcy_labels_rejected():
    x, y = manufactured_periodic_darcy(cases=4)
    h, z = manufactured_periodic_darcy(cases=2, seed=234)
    with pytest.raises(ValueError, match="spectral balance"):
        fit_periodic_darcy_operator(
            ".", x, y * 2, h, z, train_ids=list("abcd"), holdout_ids=list("ef")
        )


def test_native_neuraloperators_homogeneous_darcy():
    project = os.environ.get("PINNEAPPLE_TEST_NEURALOPERATORS_PROJECT")
    if not project:
        pytest.skip("explicit native Julia NeuralOperators project not provided")
    x, y = manufactured_periodic_darcy(cases=32, seed=123)
    h, z = manufactured_periodic_darcy(cases=16, seed=234)
    r = fit_periodic_darcy_operator(
        project,
        x,
        y,
        h,
        z,
        train_ids=["train" + str(i) for i in range(len(x))],
        holdout_ids=["held" + str(i) for i in range(len(h))],
        executable=os.environ.get("PINNEAPPLE_TEST_JULIA_EXE", "julia"),
    )
    print(r["diagnostics"])
    assert r["diagnostics"]["holdout_relative_l2"] < 0.03
    assert r["diagnostics"]["holdout_darcy_balance_relative_l2"] < 0.03
    assert (
        r["diagnostics"]["holdout_relative_l2"]
        < 0.20 * r["diagnostics"]["pointwise_linear_baseline_relative_l2"]
    )
    assert r["diagnostics"]["pressure_gauge_max_abs"] < 1e-5
