"""Seeded analytic physics regime benchmarks; prints measured metrics."""
import json
import numpy as np
from pinneapple_veriphysics.regime_monitor import BayesianRegimeMonitor
from pinneapple_veriphysics.multivariate_regime import MultivariateRegimeMonitor


def run(seed=42):
    rng=np.random.default_rng(seed)
    n, change=160,80
    results={}
    # Heat mode: u_t + alpha*pi^2*u = 0.
    # Oscillator: acceleration + damping*v + stiffness*x = 0.
    # Advection: u_t + c*u_x = 0.
    for name in ("heat","oscillator","advection"):
        monitor=BayesianRegimeMonitor(hazard=.02)
        alerts=[]
        for i in range(n):
            t=i*.01
            p=1. if i<change else 2.
            if name=="heat":
                u=np.exp(-t)
                residual=(1-p)*u
            elif name=="oscillator":
                v=np.cos(t)
                residual=(1-p)*v
            else:
                ux=np.cos(t)
                residual=(1-p)*ux
            e=monitor.update(residual/.03+rng.normal(0,.1))
            if e.requires_revalidation:
                alerts.append(i)
        detected=next((i for i in alerts if i>=change),None)
        results[name]={"false_alarms":sum(i<change for i in alerts),"delay":None if detected is None else detected-change}
    monitor=MultivariateRegimeMonitor(2)
    alerts=[]
    for i in range(n):
        residual=rng.normal(0,.1,2)+(np.array([5.,-5.]) if i>=change else 0)
        if monitor.update(residual).requires_revalidation:
            alerts.append(i)
    detected=next((i for i in alerts if i>=change),None)
    results["coupled_residual_channels"]={"false_alarms":sum(i<change for i in alerts),"delay":None if detected is None else detected-change}
    return results


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
