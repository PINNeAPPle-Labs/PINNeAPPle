import numpy as np
import pytest
from pinneapple_simulation.external_solvers.jax_sciml import (
    fit_jinns_poisson,
    fit_pdequinox_fno,
)


def test_reject_group_leakage_without_native_runtime():
    x = np.ones((2, 1, 8))
    with pytest.raises(ValueError, match="group leakage"):
        fit_pdequinox_fno(x, x, x[:1], x[:1], train_ids=["a", "b"], holdout_ids=["b"])


def test_native_pdequinox_diffusion():
    pytest.importorskip("pdequinox")
    s = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    a = np.linspace(-1, 1, 16)
    x = a[:, None, None] * np.sin(s)[None, None, :]
    y = np.exp(-0.1) * x
    train = np.arange(0, 16, 2)
    held = np.arange(1, 16, 2)
    m = fit_pdequinox_fno(
        x[train],
        y[train],
        x[held],
        y[held],
        train_ids=[str(i) for i in train],
        holdout_ids=[str(i) for i in held],
        steps=200,
    )
    pred = m.predict(x[held])
    assert np.linalg.norm(pred - y[held]) / np.linalg.norm(y[held]) < 0.10
    assert m.diagnostics["holdout_rmse"] < m.diagnostics["mean_baseline_rmse"]
    print(m.diagnostics)


def test_native_jinns_poisson():
    pytest.importorskip("jinns")
    report = fit_jinns_poisson(lambda x: 2.0, steps=1000)
    assert np.max(np.abs(report["u"] - report["x"] * (1 - report["x"]))) < 0.01
    assert report["diagnostics"]["boundary_error"] < 1e-7
    assert report["diagnostics"]["probe_residual_max"] < 0.15
    print(report["diagnostics"])
