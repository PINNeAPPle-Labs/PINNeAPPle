"""Constant-property counterflow profiles; no axial wall conduction."""
from math import isfinite

import numpy as np


def counterflow_profile(hot_in, cold_in, hot_capacity, cold_capacity, ua, length, nodes=101):
    vals = (hot_in, cold_in, hot_capacity, cold_capacity, ua, length)
    if not all(map(isfinite, vals)) or min(vals[2:]) <= 0 or hot_in < cold_in:
        raise ValueError("Invalid exchanger inputs")
    if not isinstance(nodes, int) or not 2 <= nodes <= 2001:
        raise ValueError("Invalid node count")
    ch, cc = hot_capacity, cold_capacity
    x = np.linspace(0., length, nodes)
    # Solve the two-point boundary problem analytically, avoiding growing exponentials.
    cm = min(ch, cc)
    cr = cm/max(ch, cc)
    ntu = ua/cm
    a = -np.expm1(-ntu*(1-cr))
    eps = ntu/(1+ntu) if cr == 1 else a/(1-cr+cr*a)
    q = eps*cm*(hot_in-cold_in)
    delta = ua*(1/cc-1/ch)
    t = x/length
    if abs(delta) < 1e-8:
        fraction = t
    elif delta > 0:
        fraction = np.exp(delta*(t-1))*(-np.expm1(-delta*t))/(-np.expm1(-delta))
    else:
        fraction = np.expm1(delta*t)/np.expm1(delta)
    hot = hot_in-q*fraction/ch
    cold = cold_in+q*(1-fraction)/cc
    return dict(x_m=x.tolist(), hot_temperature=hot.tolist(), cold_temperature=cold.tolist(),
                cumulative_heat_w=(q*fraction).tolist(), heat_duty_w=float(q))


def circular_tube_nusselt(reynolds, prandtl, darcy_factor):
    """Fully developed circular tube, constant wall temperature in laminar flow.
    Gnielinski for turbulent flow; transition deliberately refused."""
    if not all(map(isfinite, (reynolds, prandtl, darcy_factor))) or min(reynolds, prandtl, darcy_factor) <= 0:
        raise ValueError("Invalid dimensionless inputs")
    if reynolds < 2300:
        return 3.66
    if not 4000 <= reynolds <= 5e6 or not .5 <= prandtl <= 2000:
        raise ValueError("Outside supported turbulent correlation range")
    f = darcy_factor/8
    return f*(reynolds-1000)*prandtl/(1+12.7*np.sqrt(f)*(prandtl**(2/3)-1))
