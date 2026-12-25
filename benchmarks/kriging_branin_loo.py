"""Kriging LOO on Branin (SFU definition): PINNeAPPle against SMT KRG with matched hyperparameters."""
import json
from pathlib import Path

import numpy as np
import smt
from scipy.stats import qmc
from smt.surrogate_models import KRG

from pinneapple_data.approximation import OrdinaryKriging


def branin(x):
    a, b = x[:, 0], x[:, 1]
    return ((b - 5.1 * a**2 / (4 * np.pi**2) + 5 * a / np.pi - 6)**2
            + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a) + 10)


rows = []
for n in (20, 40):
    for seed in (0, 1, 2):
        x = qmc.scale(qmc.LatinHypercube(d=2, seed=seed).random(n), [-5, 0], [10, 15])
        y = branin(x)
        model = OrdinaryKriging(x, y)
        gp = model.gp
        nugget = float((gp.noise / gp.signal)**2 + 1e-10)
        ours = model.loo_errors()[0]
        ref = np.empty(n)
        for i in range(n):
            m = np.arange(n) != i
            # SMT standardises x per fit, so convert the length scale for each fold
            theta = x[m].std(axis=0, ddof=1)**2 / (2 * (gp.length_scale * gp.scale)**2)
            krg = KRG(theta0=theta.tolist(), theta_bounds=[1e-12, 1e12], corr="squar_exp",
                      poly="constant", nugget=nugget, hyper_opt="NoOp", print_global=False)
            krg.set_training_values(x[m], y[m])
            krg.train()
            ref[i] = y[i] - krg.predict_values(x[i:i + 1]).item()
        def rmse(e):
            return float(np.sqrt(np.mean(e**2)))
        rows.append(dict(n=n, seed=seed, rmse=rmse(ours), nrmse=rmse(ours) / float(y.std()),
                         smt_rmse=rmse(ref), smt_nrmse=rmse(ref) / float(y.std()),
                         max_abs_diff=float(np.abs(ours - ref).max()),
                         length_scale=gp.length_scale, scale=gp.scale.tolist(),
                         nugget_ratio=nugget, x=x.tolist()))
        print({k: v for k, v in rows[-1].items() if k not in ("x", "scale")})

out = Path("benchmarks/_out/kriging_branin_loo.json")
out.write_text(json.dumps(dict(smt_version=smt.__version__, results=rows), indent=2))
