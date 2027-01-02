"""Finite-window tangent dynamics and a logistic-map bifurcation scan."""
import re

import numpy as np

from .ask_dynamics import _answer


def _flow(name, p, state):
    x, y, z = state
    if name == "lorenz":
        return (np.array([10*(y-x), x*(p-z)-y, x*y-8*z/3]),
                np.array([[-10, 10, 0], [p-z, -1, -x], [y, x, -8/3]]))
    return (np.array([-y-z, x+0.2*y, 0.2+z*(x-p)]),
            np.array([[0, -1, -1], [1, 0.2, 0], [z, 0, x-p]]))


def _orbit(name, p, duration):
    from scipy.integrate import solve_ivp

    lorenz = name == "lorenz"
    if not (10 <= duration <= 120 and (0 <= p <= 40 if lorenz else 4 <= p <= 8)):
        raise ValueError("outside trajectory limits")

    def rhs(_, state):
        f, jac = _flow(name, p, state[:3])
        tangent = jac @ state[3:12].reshape(3, 3)
        divergence = -41/3 if lorenz else state[0] + 0.2 - p
        return np.concatenate((f, tangent.ravel(), [divergence]))

    # Orient the tangent frame during the transient, then reset accumulators.
    state = np.concatenate(([1., 1., 1.], np.eye(3).ravel(), [0.]))
    sums = np.zeros(3)
    times, points, history = [], [], []
    for warm, length in ((True, 30), (False, duration)):
        blocks = int(np.ceil(4*length))
        dt = length/blocks
        state[-1] = 0
        for i in range(blocks):
            samples = np.linspace(0, dt, 11)
            sol = solve_ivp(rhs, (0, dt), state, method="DOP853", t_eval=samples,
                            rtol=1e-10, atol=1e-12)
            if not sol.success or not np.isfinite(sol.y).all():
                raise ValueError("tangent integration failed")
            state = sol.y[:, -1].copy()
            q, r = np.linalg.qr(state[3:12].reshape(3, 3))
            state[3:12] = q.ravel()
            if warm:
                continue
            start = int(i > 0)
            points.extend(sol.y[:3, start:].T.tolist())
            times.extend((dt*i+samples[start:]).tolist())
            sums += np.log(abs(r.diagonal()))
            history.append((sums/((i+1)*dt)).tolist())

    spectrum = sums/duration
    mean_div = float(state[-1]/duration)
    parameters = {"sigma": 10, "beta": 8/3, "rho": p} if lorenz else {"a": 0.2, "b": 0.2, "c": p}
    answer = _answer("Lorenz" if lorenz else "Rössler",
                     dict(**parameters, duration=duration, transient=30, initial=[1, 1, 1]),
                     "QR · Δt ≤ 0.25 · finite window", float(max(spectrum)),
                     ["δX′ = J(X) δX", "λᵢ = Σ log |Rᵢᵢ| / T",
                      "λ(T) = " + str(spectrum.round(6).tolist()), "max λᵢ(T)"],
                     dict(x=times, y=[v[0] for v in points], label="x(t)"),
                     {"|Σλ − ⟨div f⟩|": (abs(spectrum.sum()-mean_div), 1e-6)})
    answer.update(trajectory=points, spectrum=spectrum.tolist(), mean_divergence=mean_div,
                  qr_history=history, qr_step=dt)
    return answer


def _logistic():
    rates = np.linspace(2.5, 4, 601)
    x = np.full_like(rates, 0.123456789)
    for _ in range(1000):
        x = rates*x*(1-x)
    rows = []
    for _ in range(64):
        x = rates*x*(1-x)
        rows.append(x.copy())
    samples = np.array(rows)
    fixed = rates <= 2.9
    err = np.max(abs(samples[:, fixed]-(1-1/rates[fixed])))
    answer = _answer("Logistic map", dict(seed=0.123456789, transient=1000, retained=64),
                     "2.5 ≤ r ≤ 4", "601 × 64", ["xₙ₊₁ = r xₙ (1−xₙ)", "x* = 1 − 1/r"],
                     dict(x=rates.tolist(), y=samples.min(axis=0).tolist(),
                          second=samples.max(axis=0).tolist(), label="min / max xₙ × r"),
                     {"max |x−x*| (r ≤ 2.9)": (err, 1e-10),
                      "max violation [0,1]": (max(0., -samples.min(), samples.max()-1), 1e-12)})
    answer["bifurcation"] = samples.T.tolist()
    return answer


def chaos_query(q):
    if q in ("bifurcacao logistica", "logistic bifurcation"):
        return _logistic()
    number = r"(\d+(?:\.\d+)?)"
    for name, param in (("lorenz", "rho"), ("rossler", "c")):
        match = re.fullmatch(name + " " + param + "=" + number + " t=" + number, q)
        if match:
            return _orbit(name, float(match[1]), float(match[2]))
    raise ValueError("try lorenz rho=28 t=60, rossler c=5.7 t=60 or logistic bifurcation")
