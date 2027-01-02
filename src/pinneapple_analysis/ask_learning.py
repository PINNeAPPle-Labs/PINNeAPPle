"""Small CPU learning experiments for Ask."""
import json
import re

import numpy as np

from .ask_dynamics import _NUM, _answer, _heat


def _fit_all(rate, initial):
    """Train both layers of s*tanh(s*w+b)@W by nonlinear least squares."""
    from scipy.optimize import least_squares

    s = (np.arange(96)[:, None]+.5)/96
    rng = np.random.default_rng(42)
    start = rng.normal(size=(4, 10))
    start[0] *= 3
    start[0, 0] = -max(rate)/2
    start[2:] *= .1

    def evaluate(params, jac=False):
        w, b, *rows = params.reshape(4, -1)
        z = np.tanh(s*w+b)
        dz = 1-z*z
        blocks = []
        for j, (k, weight) in enumerate(zip(rate, rows)):
            basis = (1+k*s)*z+s*w*dz
            if not jac:
                blocks.append(basis @ weight+k*initial[j])
                continue
            db = ((1+k*s)-2*s*w*z)*dz
            dw = s*(db+dz)
            out = [np.zeros_like(z), np.zeros_like(z)]
            out[j] = basis
            blocks.append(np.hstack([dw*weight, db*weight, *out]))
        return np.concatenate(blocks)

    fit = least_squares(evaluate, start.ravel(), jac=lambda p: evaluate(p, True),
                        method="lm", max_nfev=1500, gtol=1e-12, ftol=1e-12, xtol=1e-12)
    params = fit.x.reshape(start.shape)
    info = dict(evaluations=fit.nfev, optimizer_status=int(fit.status),
                initial_rms=float(np.sqrt(np.mean(evaluate(start)**2))),
                final_rms=float(np.sqrt(np.mean(fit.fun**2))),
                changes=np.linalg.norm(params-start, axis=1).tolist())
    return params[0], params[1], params[2:].T, info


def _train(alpha, end, full=False):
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

    if full:
        w, bias, weights, info = _fit_all(rate, initial)
    else:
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
    if full:
        result["method"] = "Modal PINN · all layers · LM"
        result["training"] = info
        result["steps"].append(f"RMS: {info['initial_rms']:.3g} → {info['final_rms']:.3g}")
        if info["optimizer_status"] == 0:
            result["steps"].append("LM · 1500 evaluations · budget exhausted")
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
    match = re.fullmatch(r"pinn (?:full|completa) (?:calor|heat) alpha="+_NUM+" t="+_NUM, q)
    if match:
        return _train(*map(float, match.groups()), full=True)
    match = re.fullmatch(r"pinn (?:calor|heat) alpha="+_NUM+" t="+_NUM, q)
    if match:
        return _train(*map(float, match.groups()))
    match = re.fullmatch(r"(?:difusividade|diffusivity) dt="+_NUM+r" (\[.+\])", q)
    if match:
        return _inverse(float(match[1]), match[2])
    if q in ("sindy logistica", "sindy logistic"):
        return _discover()
    raise ValueError("invalid learning query")


def discover_csv(text):
    """Infer a scalar/coupled quadratic ODE or a restricted linear 1D PDE."""
    import csv
    import hashlib
    import io

    if not isinstance(text, str) or len(text.encode("utf-8")) > 65536:
        raise ValueError("CSV: máximo de 64 KiB")
    try:
        rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff")), strict=True))
    except csv.Error:
        raise ValueError("CSV: formato inválido") from None
    if not rows or not rows[0] or rows[0][0] != "t":
        raise ValueError("CSV: primeira coluna deve ser t")
    names = rows[0][1:]
    field = len(names) >= 33
    if field:
        if not 33 <= len(names) <= 81 or not 50 <= len(rows)-1 <= 160:
            raise ValueError("CSV: use 33–81 posições e 50–160 tempos")
    elif names not in (["x"], ["x", "y"], ["x", "y", "z"]) or not 101 <= len(rows) <= 1001:
        raise ValueError("CSV: use t,x ou t,x,y ou t,x,y,z e 100–1000 amostras")
    if any(len(row) != len(names)+1 for row in rows[1:]):
        raise ValueError("CSV: número de colunas inconsistente")
    try:
        data = np.asarray(rows[1:], dtype=float)
        space = np.asarray(names, float) if field else None
    except ValueError:
        raise ValueError("CSV: use números com ponto decimal") from None
    if not np.isfinite(data).all() or np.max(abs(data[:, 1:])) > 1e6:
        raise ValueError("CSV: valores inválidos")
    t, values = data[:, 0], data[:, 1:]
    for axis in ([t, space] if field else [t]):
        delta = np.diff(axis)
        if not 1e-8 <= delta[0] <= 1e4 or not np.allclose(delta, delta[0], rtol=1e-7, atol=0):
            raise ValueError("CSV: coordenadas devem ser crescentes e uniformes")
    cut = 4*len(t)//5
    inputs = dict(samples=len(t), train=cut, holdout=len(t)-cut,
                  sha256=hashlib.sha256(text.encode()).hexdigest())
    if field:
        return _field_csv(t, space, values, cut, inputs)
    return _states_csv(t, names, values, cut, inputs)


def _states_csv(t, names, values, cut, inputs):
    from scipy.integrate import solve_ivp
    from .inverse_problems.discovery import discover_ode

    scale = np.ptp(values[:cut], axis=0)
    if np.any(scale <= 1e-10):
        raise ValueError("CSV: sinal constante")
    times = np.arange(cut)*(t[cut-1]-t[0])/(cut-1)
    fit = discover_ode(times, values[:cut], names, window=7, n_bootstrap=24, seed=42)
    terms = {name: fit["per_state"][name]["terms"] for name in names}
    active = []
    for j, state in enumerate(names):
        if not terms[state]:
            raise ValueError("CSV: modelo não identificado")
        for label, term in terms[state].items():
            indices = [] if label == "1" else [names.index(z) for z in label.split("*")]
            active.append((j, indices, term["coefficient"], term["inclusion"]))
    calls = 0

    def rhs(_, y):
        nonlocal calls
        calls += 1
        if calls > 10000 or np.max(abs(y)) > 1e9:
            raise ValueError("CSV: previsão instável")
        result = np.zeros_like(y)
        for j, indices, coefficient, _ in active:
            value = coefficient
            for i in indices:
                value *= y[i]
            result[j] += value
        return result

    grid = t[cut-1:]-t[cut-1]
    sol = solve_ivp(rhs, (0, grid[-1]), values[cut-1], t_eval=grid, rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise ValueError("CSV: previsão instável")
    predicted = sol.y[:, 1:].T
    errors = np.sqrt(np.mean((predicted-values[cut:])**2, axis=0))/scale
    checks = {f"RMSE / amplitude de treino · {n}": (errors[j], .05) for j, n in enumerate(names)}
    checks["1 − min bootstrap inclusion"] = (1-min(z[-1] for z in active), .2)
    plots = {n: dict(x=t[cut:].tolist(), y=values[cut:, j].tolist(), second=predicted[:, j].tolist(),
                     label=f"{n}(t) · observado / previsto") for j, n in enumerate(names)}
    answer = _answer("SINDy · CSV", inputs, "ODE · degree ≤ 2", " · ".join(fit["equations"]),
                     [f"Ajuste: {cut} pontos", f"Teste temporal: {len(predicted)} pontos"], plots["x"], checks)
    answer.update(terms=terms["x"] if len(names) == 1 else terms, equations=fit["equations"])
    if len(names) > 1:
        answer["series"] = plots
    return answer


def _field_csv(t, x, values, cut, inputs):
    """Fixed endpoints, centered spatial differences and independent time rollout."""
    from scipy.linalg import expm
    from .inverse_problems.discovery import discover_pde

    training = values[:cut]
    scale = float(np.ptp(training))
    if scale <= 1e-10 or np.max(np.ptp(training, axis=0)) < scale*1e-6:
        raise ValueError("CSV: campo sem evolução temporal suficiente")
    if np.max(np.ptp(training[:, [0, -1]], axis=0)) > 1e-6*scale:
        raise ValueError("CSV: o modelo requer extremos fixos")
    fit = discover_pde(training.T, x, t[:cut], max_power=0, max_deriv=2,
                       smooth=0, n_bootstrap=24, seed=42)
    terms = fit["terms"]
    if not terms or not set(terms) <= {"1", "u_x", "u_xx"}:
        raise ValueError("CSV: EDP não identificada")
    source, drift, diffusion = [terms.get(k, {}).get("coefficient", 0.) for k in ("1", "u_x", "u_xx")]
    if diffusion < 0:
        raise ValueError("CSV: difusão negativa, previsão recusada")
    dx = x[1]-x[0]
    n = len(x)
    op = np.zeros((n+1, n+1))
    i = np.arange(1, n-1)
    op[i, i-1] = diffusion/dx**2-drift/(2*dx)
    op[i, i] = -2*diffusion/dx**2
    op[i, i+1] = diffusion/dx**2+drift/(2*dx)
    op[i, -1] = source
    step = expm(op*(t[1]-t[0]))
    state = np.r_[training[-1], 1.]
    rollout = []
    for _ in t[cut:]:
        state = step @ state
        rollout.append(state[:-1])
    rollout = np.array(rollout)
    rmse = float(np.sqrt(np.mean((rollout-values[cut:])**2)))
    persistence = float(np.sqrt(np.mean((training[-1]-values[cut:])**2)))
    failed = [item["code"] for item in fit["checks"] if item["status"] != "pass"]
    answer = _answer("PDE-FIND · CSV", inputs, "uₜ = a + b uₓ + c uₓₓ", fit["equation"],
                     ["Forma fraca: "+fit["weak_form"]["equation"], f"Teste: {len(rollout)} tempos",
                      *failed], dict(x=x.tolist(), y=values[-1].tolist(), second=rollout[-1].tolist(),
                                     label="u(x,T) · observado / previsto"),
                     {"RMSE / amplitude": (rmse/scale, .05),
                      "RMSE / persistência": (rmse/max(persistence, 1e-15), .5),
                      "Verificações internas pendentes": (len(failed), 0)})
    answer.update(terms=terms, weak_equation=fit["weak_form"]["equation"], failed_checks=failed,
                  test_times=t[cut:].tolist(), forecast=rollout.tolist())
    return answer
