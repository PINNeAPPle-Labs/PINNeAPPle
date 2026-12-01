import numpy as np
import pytest
from pinneapple_veriphysics.regime_monitor import BayesianRegimeMonitor


def test_shift():
    monitor = BayesianRegimeMonitor(hazard=.02, beta=.5, max_run=128)
    rng = np.random.default_rng(42)
    stable = [monitor.update(x) for x in rng.normal(0, .1, 60)]
    shifted = [monitor.update(x) for x in rng.normal(4, .1, 30)]
    assert max(e.change_probability for e in shifted[:5]) > .5
    assert max(e.change_probability for e in stable[10:]) < .5
    assert shifted[-1].predictive_mean > 3


def test_bounded_posterior():
    monitor = BayesianRegimeMonitor(max_run=16)
    for _ in range(100):
        evidence = monitor.update_residual(1., 1.)
    assert len(monitor.states) <= 16
    assert np.exp(monitor.log_weights).sum() == pytest.approx(1.)
    assert evidence.predictive_std > 0
    monitor.reset()
    assert monitor.count == 0


def test_invalid():
    monitor = BayesianRegimeMonitor()
    with pytest.raises(ValueError):
        monitor.update(float("nan"))
    with pytest.raises(ValueError):
        monitor.update_residual(1, 0, scale=0)
