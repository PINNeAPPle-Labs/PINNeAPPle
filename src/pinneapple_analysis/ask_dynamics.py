"""Small deterministic initial value experiments with independent references."""
import json
import re

import numpy as np

_NUM = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d{1,3})?)"


def _array(source, shape):
    raw = json.loads(source)
    if not isinstance(raw, list) or any(type(x) not in (float, int) for x in np.asarray(raw, dtype=object).flat):
        raise ValueError("expected JSON numbers")
    a = np.asarray(raw)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected finite real array")
    return a.astype(float)


def _integrate(matrix, initial, end):
    from scipy.integrate import solve_ivp

    grid = np.linspace(0, end, 101)
    sol = solve_ivp(lambda t, y: matrix @ y, (0, end), initial, t_eval=grid,
                    method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success or not np.isfinite(sol.y).all():
        raise ValueError("trajectory integration failed")
    return grid, sol.y


def _answer(method, inputs, domain, result, steps, plot, checks):
    metrics = {name: {"value": float(value), "limit": limit} for name, (value, limit) in checks.items()}
    if not all(np.isfinite(m["value"]) for m in metrics.values()):
        raise ValueError("nonfinite diagnostic")
    passed = all(m["value"] <= m["limit"] for m in metrics.values())
    steps.extend(f"{name} = {m['value']:.4g} (≤ {m['limit']:.2g})" for name, m in metrics.items())
    return dict(method=method, inputs=inputs, domain=domain, result=result, steps=steps,
                plot=plot, checks=metrics, numerical_status="PASS" if passed else "REVIEW")


def _system(a, initial, end):
    from scipy.linalg import expm

    if not (1e-6 <= end <= 100 and np.max(abs(initial)) <= 1e4
            and np.max(abs(a)) <= 1e3 and np.linalg.norm(a, np.inf)*end <= 40):
        raise ValueError("outside linear system limits")
    t, y = _integrate(a, initial, end)
    exact = np.array([expm(a*s) @ initial for s in t]).T
    error = np.max(abs(y-exact) / (1+abs(exact)))
    return _answer("DOP853 · expm", dict(A=a.tolist(), x0=initial.tolist(), end=end),
                   f"0 ≤ t ≤ {end:g}", str(y[:, -1].round(10).tolist()),
                   ["x′ = A x", "x(t) = exp(t A) x(0)"],
                   dict(x=t.tolist(), y=y[0].tolist(), second=y[1].tolist(), label="x₁(t) / x₂(t)"),
                   {"max |δx|/(1+|x_ref|)": (error, 1e-7)})


def _heat(alpha, end):
    from scipy.fft import dst, idst

    if not (1e-10 <= alpha <= 1 and 1e-6 <= end <= 1e8 and 1e-8 <= alpha*end <= 2):
        raise ValueError("outside heat benchmark limits")
    errors = []
    for n in (32, 64, 128):
        x = np.arange(1, n)/n
        initial = np.sin(np.pi*x) + 0.25*np.sin(3*np.pi*x)
        # Exact evolution of the centered finite-difference Laplacian in its sine basis.
        rates = -4*alpha*n*n*np.sin(np.pi*x/2)**2
        field = idst(dst(initial, type=1)*np.exp(rates*end), type=1)
        tau = np.pi**2*alpha*end
        exact = np.exp(-tau)*np.sin(np.pi*x) + 0.25*np.exp(-9*tau)*np.sin(3*np.pi*x)
        errors.append(float(np.max(abs(field-exact))))
    answer = _answer("Heat 1D · FD + DST", dict(alpha=alpha, end=end, cells=[32, 64, 128]),
                     "0 ≤ x ≤ 1 m · ΔT(0,t) = ΔT(1,t) = 0 K", float(field[n//2-1]),
                     ["ΔTₜ = α ΔTₓₓ", "ΔT(x,0) = sin(πx) + 0.25 sin(3πx)",
                      "ΔT(0.5 m, t) · K"],
                     dict(x=np.linspace(0, 1, n+1).tolist(), y=np.pad(field, 1).tolist(),
                          second=np.pad(exact, 1).tolist(), label="ΔT (K) × x (m) · FD / exact"),
                     {"max |δT| (K)": (errors[-1], 1e-4)})
    answer.update(units="K", refinement_errors=errors)
    return answer


def _rabi(omega, delta, end):
    rate = np.hypot(omega, delta)
    if not (0 <= omega <= 1e6 and abs(delta) <= 1e6 and rate > 0 and
            1e-9 <= end <= 1e4 and rate*end <= 40):
        raise ValueError("outside Rabi benchmark limits")
    h = np.array([[-delta, omega], [omega, delta]]) / 2
    t, psi = _integrate(-1j*h, np.array([1+0j, 0j]), end)
    p = abs(psi)**2
    exact = (omega/rate*np.sin(rate*t/2))**2
    return _answer("Rabi · DOP853", dict(omega=omega, delta=delta, end=end),
                   "ℏ = 1 · Ω, Δ (rad/s) · t (s)", float(p[1, -1]),
                   ["ψ(0) = (1,0)", "iψ′ = ½ [[−Δ,Ω],[Ω,Δ]] ψ", "P₁(t) = |ψ₁(t)|²"],
                   dict(x=t.tolist(), y=p[1].tolist(), second=p[0].tolist(), label="P₁(t) / P₀(t)"),
                   {"max |ΣP−1|": (np.max(abs(p.sum(axis=0)-1)), 1e-8),
                    "max |δP₁|": (np.max(abs(p[1]-exact)), 1e-8)})


def dynamics_query(q):
    match = re.fullmatch(r"(?:sistema|system) ([^;]+); *x0=([^;]+); *t="+_NUM, q)
    if match:
        return _system(_array(match[1], (2, 2)), _array(match[2], (2,)), float(match[3]))
    match = re.fullmatch(r"(?:calor|heat) alpha="+_NUM+r" t="+_NUM, q)
    if match:
        return _heat(*map(float, match.groups()))
    match = re.fullmatch(r"rabi omega="+_NUM+r" delta="+_NUM+r" t="+_NUM, q)
    if match:
        return _rabi(*map(float, match.groups()))
    return None
