"""Small CPU learning experiments for Ask."""
import json
import re

import numpy as np

from .ask_dynamics import _NUM, _answer, _heat


def _train(alpha, end):
    if not (1e-8 <= alpha <= 1 and 1e-6 <= end <= 1e6 and 1e-5 <= alpha*end <= .1):
        raise ValueError("expected 1e-5 <= alpha*t <= 0.1")
    # Sine modes enforce both endpoints. s=t/T enforces initial values at s=0.
    w, bias = np.random.default_rng(42).uniform(-4, 4, (2, 48))
    modes = np.array([1, 3])*np.pi
    rate = modes**2*alpha*end
    initial = np.array([1., .25])

    def features(s):
        z = np.tanh(s[:, None]*w + bias)
        return s[:, None]*z, z+s[:, None]*w*(1-z*z)

    phi, deriv = features((np.arange(96)+.5)/96)
    weights = np.column_stack([
        np.linalg.lstsq(deriv+k*phi, np.full(96, -k*a), rcond=1e-11)[0]
        for k, a in zip(rate, initial)
    ])
    # Independent time samples, including both endpoints.
    s = np.linspace(0, 1, 65)
    phi, deriv = features(s)
    amp = initial + phi @ weights
    residual = deriv @ weights + rate*amp
    fd = _heat(alpha, end)["plot"]
    space = np.sin(np.outer(modes, fd["x"]))
    predicted = amp @ space
    exact = (initial*np.exp(-np.outer(s, rate))) @ space
    error = np.max(abs(predicted[-1]-exact[-1]))
    baseline = np.max(abs(fd["y"]-exact[-1]))
    result = _answer("Modal PINN · tanh", dict(alpha=alpha, end=end, seed=42),
                     "0 ≤ x ≤ 1 m · s = t/T", float(predicted[-1, 64]),
                     ["uₜ = α uₓₓ", "a(s) = a₀ + s tanh(ws+b) W",
                      f"max |δT| (K) · PINN @ T = {error:.4g}", f"FD @ T = {baseline:.4g}"],
                     dict(x=fd["x"], y=predicted[-1].tolist(), second=fd["y"], label="ΔT (K) · PINN / FD"),
                     {"max |δT| (K) · 65 × 129": (np.max(abs(predicted-exact)), 1e-5),
                      "max |da/ds + λa|": (np.max(abs(residual)), 1e-4)})
    result.update(units="K", final_errors=dict(pinn=float(error), fd=float(baseline)),
                  model=dict(w=w.tolist(), bias=bias.tolist(), output=weights.tolist(),
                             initial=initial.tolist(), modes=[1, 3]))
    return result


def _inverse(dt, source):
    values = json.loads(source)
    if (not isinstance(values, list) or not 4 <= len(values) <= 24 or not 1e-6 <= dt <= 1e6
            or any(type(v) not in (float, int) or not 1e-12 <= v <= 1e12 for v in values)):
        raise ValueError("expected 4–24 positive midpoint readings and a positive time step")
    t = dt*np.arange(len(values))
    slope, intercept = np.polyfit(t[:-1], np.log(values[:-1]), 1)
    if slope*dt >= -1e-8:
        raise ValueError("no resolvable decay")
    fit = np.exp(intercept+slope*t)
    alpha = float(-slope/np.pi**2)
    result = _answer("Heat · log-linear fit", dict(dt=dt, readings=values),
                     "L = 1 m · x = 0.5 m · mode 1", alpha,
                     ["ΔT = A sin(πx) exp(−απ²t)", "α = −slope / π²", "last sample held out"],
                     dict(x=t.tolist(), y=values, second=fit.tolist(), label="ΔT (K) · data / fit"),
                     {"max relative fit error": (max(abs(fit[:-1]/values[:-1]-1)), .05),
                      "relative holdout error": (abs(fit[-1]/values[-1]-1), .05)})
    result.update(units="m²/s", amplitude=float(np.exp(intercept)))
    return result


def _discover():
    from scipy.integrate import solve_ivp
    from .inverse_problems.discovery import discover_ode

    t = np.linspace(0, 6, 301)
    discovery = discover_ode(t, 1/(1+9*np.exp(-t)), ["x"], window=7, n_bootstrap=24, seed=42)
    terms = discovery["per_state"]["x"]["terms"]
    if not set(terms).issubset({"1", "x", "x*x"}):
        raise ValueError("unexpected polynomial terms")
    coeff = [terms.get(key, {}).get("coefficient", 0.) for key in ("1", "x", "x*x")]
    # Independent trajectory, different initial state from all fitting runs.
    ref = 1/(1+3*np.exp(-t))
    sol = solve_ivp(lambda _, x: coeff[0]+coeff[1]*x+coeff[2]*x*x, (0, 6), [.25],
                    t_eval=t, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise ValueError("discovered model failed on independent trajectory")
    result = _answer("SINDy · synthetic", dict(seed=42, samples=301, bootstrap=24),
                     "x(0) = 0.1 → 0.25", discovery["equations"][0],
                     ["Θ = [1, x, x²]", "Savitzky–Golay · 7", "STLSQ"],
                     dict(x=t.tolist(), y=sol.y[0].tolist(), second=ref.tolist(), label="x(t) · SINDy / exact"),
                     {"max |δx|": (max(abs(sol.y[0]-ref)), 1e-5),
                      "coefficient error": (max(abs(np.array(coeff)-[0, 1, -1])), 1e-5)})
    result["terms"] = terms
    return result


def learning_query(q):
    match = re.fullmatch(r"pinn (?:calor|heat) alpha="+_NUM+" t="+_NUM, q)
    if match:
        return _train(*map(float, match.groups()))
    match = re.fullmatch(r"(?:difusividade|diffusivity) dt="+_NUM+r" (\[.+\])", q)
    if match:
        return _inverse(float(match[1]), match[2])
    if q in ("sindy logistica", "sindy logistic"):
        return _discover()
    raise ValueError("invalid learning query")
