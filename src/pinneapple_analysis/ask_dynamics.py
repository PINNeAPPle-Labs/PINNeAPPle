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
    match = re.fullmatch(r"(?:onda|wave) ([12])d c="+_NUM+r" t="+_NUM, q)
    if match:
        return _wave(int(match[1]), float(match[2]), float(match[3]))
    match = re.fullmatch(r"schrodinger t="+_NUM, q)
    if match:
        return _box(float(match[1]))
    match = re.fullmatch(r"burgers nu="+_NUM+r" t="+_NUM, q)
    if match:
        return _burgers(*map(float, match.groups()))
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


def _wave(dim, speed, end):
    """Unit string or square membrane, zero initial velocity and fixed edges."""
    from scipy.fft import dstn, idstn

    if not (1e-4 <= speed <= 1e4 and 0 < end <= 1e4 and 1e-6 <= speed*end <= 4):
        raise ValueError("outside wave limits")
    n = 128
    x = np.arange(1, n)/n
    mode = np.sin(np.pi*x)
    eigen = (2*n*np.sin(np.pi*x/2))**2
    if dim == 2:
        mode = np.outer(mode, mode)
        eigen = eigen[:, None] + eigen[None, :]
    phase = speed*end
    coeff = dstn(mode, type=1, norm="ortho")
    field = idstn(coeff*np.cos(np.sqrt(eigen)*phase), type=1, norm="ortho")
    exact = mode*np.cos(np.pi*np.sqrt(dim)*phase)
    section = field if dim == 1 else field[n//2-1, :]
    ref = exact if dim == 1 else exact[n//2-1, :]
    answer = _answer(f"Wave {dim}D · FD + DST", dict(c=speed, end=end, cells=n),
                     "0 ≤ x ≤ 1 m" if dim == 1 else "0 ≤ x,y ≤ 1 m · y = 0.5 m",
                     float(section[n//2-1]), ["uₜₜ = c² ∇²u", "uₜ(0) = 0",
                     "u(x,0) = sin(πx)" if dim == 1 else "u(x,y,0) = sin(πx) sin(πy)"],
                     dict(x=np.linspace(0, 1, n+1).tolist(), y=np.pad(section, 1).tolist(),
                          second=np.pad(ref, 1).tolist(), label="u × x (m) · FD / exact"),
                     {"max |δu|": (np.max(abs(field-exact)), 5e-4)})
    if dim == 2:
        answer["field"] = np.pad(field, 1).tolist()
    return answer


def _box(end):
    """Unit infinite square well. Equal superposition of modes one and two."""
    from scipy.fft import dst, idst

    if not 0 < end <= 2:
        raise ValueError("expected 0 < t ≤ 2")
    n = 256
    x = np.arange(1, n)/n
    energy = 2*n*n*np.sin(np.pi*x/2)**2
    modes = np.sin(np.pi*x), np.sin(2*np.pi*x)
    coeff = dst(sum(modes), type=1, norm="ortho")
    psi = idst(coeff*np.exp(-1j*energy*end), type=1, norm="ortho")
    ref = sum(m*np.exp(-0.5j*(k*np.pi)**2*end) for k, m in enumerate(modes, 1))
    density = abs(psi)**2
    return _answer("Schrödinger 1D · FD + DST", dict(end=end, cells=n),
                   "ℏ = m = L = 1 · 0 ≤ x ≤ 1", float(x @ density/n),
                   ["iψₜ = −ψₓₓ/2", "ψ(x,0) = sin(πx) + sin(2πx)", "⟨x⟩ = ∫ x |ψ|² dx"],
                   dict(x=np.linspace(0, 1, n+1).tolist(), y=np.pad(density, 1).tolist(),
                        second=np.pad(abs(ref)**2, 1).tolist(), label="|ψ|² × x · FD / exact"),
                   {"|∫|ψ|²−1|": (abs(density.sum()/n-1), 1e-10),
                    "max |δψ|": (np.max(abs(psi-ref)), 2.2e-3)})


def _burgers(nu, end):
    """Periodic viscous Burgers with a positive Cole-Hopf potential."""
    if not (0.01 <= nu <= 0.5 and 0 < end <= 2):
        raise ValueError("outside Burgers limits")
    n = 128
    h = 2*np.pi/n
    x = h*np.arange(n)

    def reference(t):
        a = 0.5*np.exp(-nu*t)
        return 2*nu*a*np.sin(x)/(1+a*np.cos(x))

    def rhs(u):
        left, right = np.roll(u, 1), np.roll(u, -1)
        return (left**2-right**2)/(4*h) + nu*(left-2*u+right)/h**2

    u = reference(0)
    mass = u.mean()
    steps = max(1, int(np.ceil(end*nu/(0.4*h*h))))
    dt = end/steps
    for _ in range(steps):
        first = u + dt*rhs(u)
        u += dt/2*(rhs(u)+rhs(first))
    exact = reference(end)
    return _answer("Burgers · RK2", dict(nu=nu, end=end, cells=n, steps=steps),
                   "0 ≤ x < 2π · periodic", float(max(abs(u))),
                   ["uₜ + (u²/2)ₓ = ν uₓₓ", "φ = 1 + 0.5 exp(−νt) cos(x)",
                    "u = −2ν ∂ₓ log φ", "max |u|"],
                   dict(x=x.tolist(), y=u.tolist(), second=exact.tolist(), label="u × x · RK2 / Cole–Hopf"),
                   {"max |δu|": (np.max(abs(u-exact)), 5e-4),
                    "|δmean|": (abs(u.mean()-mass), 1e-12)})
