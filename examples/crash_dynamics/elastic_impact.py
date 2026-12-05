"""One-dimensional elastic bar hitting a rigid wall, before first reflection.
SI units. Small strain, frictionless axial motion, no plasticity.
Not a Taylor plastic impact simulation.
"""
import argparse
import json
import numpy as np

def reference(x, t, length=0.016, young=210e9, rho=7850., speed=1.):
    if not np.isfinite([length, young, rho, speed, t]).all() or min(length, young, rho, speed)<=0:
        raise ValueError("invalid physical parameters")
    c = np.sqrt(young / rho)
    if not (0 <= t < length / c):
        raise ValueError("Reference valid only before first free-end reflection")
    x = np.asarray(x)
    if np.any((x < 0) | (x > length)):
        raise ValueError("Position outside bar")
    stopped = x <= c*t
    velocity = np.where(stopped, 0., -speed)
    stress = np.where(stopped, -rho*c*speed, 0.)
    displacement = -speed*np.minimum(t, x/c)
    return displacement, velocity, stress

def run(n=4096):
    L, E, rho, v = .016, 210e9, 7850., 1.
    c = np.sqrt(E/rho)
    x = (np.arange(n)+.5)*L/n
    initial = .5*rho*v*v*L
    errors = []
    for fraction in np.linspace(.05,.95,19):
        u, vel, stress = reference(x, fraction*L/c, L,E,rho,v)
        energy = np.mean(.5*rho*vel**2 + stress**2/(2*E))*L
        errors.append(abs(energy-initial)/initial)
    result = {"case":"elastic_bar_pre_reflection", "wave_speed_m_s":float(c),
              "max_relative_energy_error":float(max(errors)),
              "analytical_self_check_pass":bool(max(errors)<1e-12),
              "status":"reference_only", "independent_solver_verified":False}
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells",type=int,default=4096)
    args = parser.parse_args()
    if args.cells < 1:
        parser.error("cells must be positive")
    result = run(args.cells)
    print(json.dumps(result,indent=2))
    if not result["analytical_self_check_pass"]:
        raise SystemExit(1)
