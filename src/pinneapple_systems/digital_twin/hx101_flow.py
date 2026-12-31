"""HX-101 straight-tube verification and a bounded pressure-drop surrogate.

Steady, fully developed, axisymmetric flow. Integrate momentum over coaxial
control volumes: tau(r) = G*r/2 for positive pressure gradient magnitude G.
Use uniform inlet sharing, smooth walls and the water properties of hx101.
Not a shell-side, entrance, conjugate heat transfer or multiphase simulation.
"""
import math

import numpy as np

RHO, MU = 988., .000547


def solve(diameter, length, mass, cells):
    """SI inputs per tube. Integrate from a stationary wall to the axis."""
    if min(diameter, length, mass) <= 0 or type(cells) is not int or not 8 <= cells <= 4096:
        raise ValueError("Invalid tube or mesh")
    radius = diameter / 2
    target = mass / (RHO * math.pi * radius**2)
    re = RHO * target * diameter / MU
    if 2300 < re < 4000:
        raise ValueError("Transition regime excluded")
    # Cluster faces at the wall and integrate shear at interval midpoints.
    y = radius * np.linspace(0, 1, cells + 1)**2
    dy = np.diff(y)
    mid = y[:-1] + dy / 2
    r = radius - mid
    weights = -np.diff((1 - y / radius)**2)

    def profile(g):
        tau = g * r / 2
        if re <= 2300:
            grad = tau / MU
        else:
            # Prandtl mixing length with van Driest wall damping.
            u_tau = math.sqrt(g * radius / (2 * RHO))
            mixing = .41 * mid * (-np.expm1(-mid * u_tau * RHO / (26 * MU)))
            grad = 2 * tau / (MU + np.sqrt(MU**2 + 4 * RHO * mixing**2 * tau))
        velocity = np.r_[0., np.cumsum(grad * dy)]
        return float(weights @ ((velocity[:-1] + velocity[1:]) / 2)), velocity

    lo, hi = 0., 32 * MU * target / diameter**2
    for _ in range(32):
        if profile(hi)[0] >= target:
            break
        hi *= 2
    else:
        raise ArithmeticError("Failed to bracket tube pressure")
    for _ in range(48):
        g = (lo + hi) / 2
        if profile(g)[0] < target:
            lo = g
        else:
            hi = g
    mean, velocity = profile(g)
    return dict(cells=cells, dp=g*length, re=re, balance=abs(mean/target-1),
                radius_fraction=(1-y/radius).tolist(), velocity=velocity.tolist())


def predict(model, kg_s):
    """Predict tube pressure drop for total bundle flow inside the fitted interval."""
    if not model["low"] <= kg_s <= model["high"]:
        raise ValueError("Outside surrogate training range")
    return math.exp(np.polynomial.polynomial.polyval(math.log(kg_s), model["coefficients"]))


def evaluate(study, bore_mm=None):
    """Train on 13 flows, evaluate on 12 disjoint geometric midpoints."""
    from pinneapple_veriphysics.surrogate_gates import relative_l2
    from pinneapple_veriphysics.usecase import ValidationProfile
    from pinneapple_veriphysics.validation_case import CheckVerdict, ModelVersion, ProblemRef, ValidationCase

    p = study["inputs"]
    d = p["diameter_mm"] - 3
    if bore_mm is not None and not math.isclose(bore_mm, d, abs_tol=1e-5):
        raise ValueError("CAD and input bore disagree")
    diameter = (bore_mm if bore_mm is not None else d) / 1000
    q, n = p["hot_kg_s"], p["tubes"]
    re = study["flow"]["re"]
    if 2300 < re < 4000:
        return {"status": "unvalidated", "reason": "Re em transição. Simulação radial e treino indisponíveis."}

    def run(flow, cells=256):
        return solve(diameter, p["length_m"], flow/n, cells)

    meshes = [run(q, cells) for cells in (32, 64, 128, 256)]
    fine = meshes[-1]
    low, high = max(.1, q*.7), min(10., q*1.3)
    if re <= 2300:
        high = min(high, q*2299/re)
    else:
        low = max(low, q*4001/re)
    if high <= low:
        return {"status": "unvalidated", "reason": "Faixa de treino insuficiente."}
    flows = np.geomspace(low, high, 25)
    train, test = flows[::2], flows[1::2]
    labels = np.array([run(x)["dp"] for x in train])
    coef = np.polynomial.polynomial.polyfit(np.log(train), np.log(labels), 2)
    model = dict(low=low, high=high, coefficients=coef.tolist(), diameter_m=diameter,
                 length_m=p["length_m"], tubes=n)
    held = [dict(flow=float(x), reference=run(x)["dp"], predicted=predict(model, x)) for x in test]
    error = relative_l2([v["predicted"] for v in held], [v["reference"] for v in held])
    change = abs(meshes[-2]["dp"]/fine["dp"] - 1)
    checks = [CheckVerdict("mesh", "verification", change <= .005, change, .005),
              CheckVerdict("mass", "physics", fine["balance"] <= 1e-8, fine["balance"], 1e-8),
              CheckVerdict("held-out", "verification", error <= .01, error, .01)]
    profile = ValidationProfile("HX-101", "industrial", "pressure drop", 1.,
                                reference_evidence=("experimental data",),
                                required_checks=("mesh", "mass", "held-out"))
    case = ValidationCase.open(profile=profile, model=ModelVersion("log-polynomial", "1"),
                               problem=ProblemRef("HX-101 straight tube"), actor="Studio")
    case = case.with_checks(checks, actor="Studio")
    return dict(status=case.assess().status,
                correlation_difference_pct=100 * (fine["dp"] / study["flow"]["dp_pa"] - 1),
                bore_mm=diameter*1000, cad=bore_mm is not None,
                mesh=[dict(cells=m["cells"], dp=m["dp"]) for m in meshes], change=change,
                fine=fine, model=model, held=held, error=error,
                checks={v.check_id: bool(v.passed) for v in checks},
                train=[dict(flow=float(x), dp=float(dp)) for x, dp in zip(train, labels)])
