import numpy as np
import pytest
from pinneapple_veriphysics.multivariate_regime import MultivariateRegimeMonitor
from pinneapple_veriphysics.adaptive_regime import AdaptiveRegimeGate, RegimeBlocked
from pinneapple_veriphysics.surrogate_gates import SurrogateGateReport, SurrogateGateResult


def test_multivariate_shift_and_gate():
    monitor = MultivariateRegimeMonitor(2)
    gate = AdaptiveRegimeGate(lambda x:x, monitor)
    rng = np.random.default_rng(42)
    for x in rng.normal(0,.1,(60,2)):
        gate.observe(x,np.zeros(2))
    gate.observe([5,5],[0,0])
    assert gate.blocked
    with pytest.raises(RegimeBlocked):
        gate.predict(1)
    train = lambda data: lambda x: x+1
    fail = lambda model,data: SurrogateGateReport(results=[SurrogateGateResult("accuracy",True)])
    gate.retrain(train,fail,[1],[2])
    assert gate.blocked
    succeed = lambda model,data: SurrogateGateReport(results=[SurrogateGateResult("accuracy",True),SurrogateGateResult("residual",True)])
    gate.retrain(train,succeed,[1],[2])
    assert gate.predict(1)==2
    mean,cov = monitor.forecast()
    assert mean.shape==(2,)
    assert np.linalg.eigvalsh(cov).min()>0
