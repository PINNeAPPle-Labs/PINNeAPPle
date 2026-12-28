"""Verification of the explicit crash solver against references it did not produce.

The unit tests of ``crash_fem`` check the pieces (kinematics, return map, energy without contact, the stable step).
This script checks the assembled solver on impacts whose answer is known independently:

V1  elastic bar on a rigid wall (nu = 0): exact 1-D wave solution — wall force rho c v A for 2 L / c, rebound at -v;
V2  elastic-plastic bar on a rigid wall: an independent 1-D Lagrangian bar code on a mesh 50x finer (uniaxial stress,
    linear hardening, unilateral wall), compared force history against force history;
V3  mesh convergence of V1 and V2 (force plateau, contact duration);
V4  Galilean invariance: a free body driven into a still pole and a still body hit by a moving pole are the same
    impact seen from two frames — same relative displacement, same force history (an offset pole makes the lateral
    direction of the contact normal matter);
V5  momentum: the impulse of the contact force equals the change of momentum of a free body.

Run:  python examples/crash_verification/verify.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from pinneapple_simulation.numerical_solvers.crash_fem import (  # noqa: E402
    CrashSolver,
    Material,
    RigidPole,
    RigidWall,
)
from pinneapple_simulation.numerical_solvers.solid_fem import box_mesh  # noqa: E402

RHO, E = 7.8e3, 2.1e11
L, A_SIDE = 0.20, 0.02                      # bar length and square side [m]
V0 = 5.0                                    # impact speed [m/s]


# ------------------------------------------------------------------------------------------- 1-D reference
def bar_1d(n: int, *, L: float, rho: float, E: float, sy: float, H: float, v0: float, area: float,
           t_end: float, cfl: float = 0.5):
    """Lagrangian 1-D bar (uniaxial stress) driven at v0 into a rigid wall at its right end.

    Staggered central difference: velocities at nodes, stress in cells; linear isotropic hardening in 1-D, so the
    tangent modulus is E H / (E + H) — the uniaxial-stress reduction of the 3-D J2 model with the same H.
    Returns (times, wall force)."""
    h = L / n
    c = np.sqrt(E / rho)
    dt = cfl * h / c
    m = np.full(n + 1, rho * area * h)
    m[0] *= 0.5
    m[-1] *= 0.5
    v = np.full(n + 1, v0)
    u = np.zeros(n + 1)
    sig = np.zeros(n)
    eps_p = np.zeros(n)
    alpha = np.zeros(n)                     # accumulated plastic strain
    eps_prev = np.zeros(n)
    steps = int(np.ceil(t_end / dt))
    ts, fs = np.empty(steps), np.empty(steps)
    for k in range(steps):
        eps = np.diff(u) / h
        trial = sig + E * (eps - eps_prev)
        f_y = np.abs(trial) - (sy + H * alpha)
        pl = f_y > 0
        dg = np.where(pl, f_y / (E + H), 0.0)
        sgn = np.sign(trial)
        sig = trial - E * dg * sgn
        eps_p += dg * sgn
        alpha += dg
        eps_prev = eps
        f_int = np.zeros(n + 1)
        f_int[:-1] += sig * area            # a tensile cell pulls its left node towards +x
        f_int[1:] -= sig * area             # and its right node towards -x
        v_pred = v + dt * f_int / m
        # unilateral rigid wall at u_N = 0 (the bar's right end touches it at t = 0)
        reaction = 0.0
        if u[-1] + dt * v_pred[-1] > 0.0:
            v_new = -u[-1] / dt
            reaction = m[-1] * (v_pred[-1] - v_new) / dt      # force the wall exerts, along -x
            v_pred[-1] = v_new
        v = v_pred
        u = u + dt * v
        ts[k], fs[k] = (k + 1) * dt, reaction
    return ts, fs, v


def bar_3d(nx: int, *, sy: float, H: float, nu: float = 0.0, t_end: float, frames: int = 11):
    ny = nz = 2
    mesh = box_mesh(L, A_SIDE, A_SIDE, nx, ny, nz)
    mat = Material(rho=RHO, E=E, nu=nu, yield_stress=sy, hardening=H)
    s = CrashSolver(mesh, material=mat, contact=RigidWall(x0=L), initial_velocity=(V0, 0, 0),
                    end_time=t_end, frames=frames)
    return s.run(), s


def plateau(t, f, t0, t1):
    sel = (t >= t0) & (t <= t1)
    return float(np.mean(f[sel]))


def duration(t, f, frac=0.05):
    on = np.abs(f) > frac * np.abs(f).max()
    idx = np.nonzero(on)[0]
    return float(t[idx[-1]] - t[idx[0]]) if idx.size else 0.0


# ------------------------------------------------------------------------------------------- checks
def v1_v3_elastic(out: dict, figs: list):
    c = np.sqrt(E / RHO)
    T = 2 * L / c
    F_exact = RHO * c * V0 * A_SIDE ** 2
    rows = []
    hist = {}
    for nx in (10, 20, 40, 80):
        res, s = bar_3d(nx, sy=1e12, H=0.0, t_end=1.6 * T)
        t, f = res.time_history, -res.force_history                       # force on the wall, +x
        Fp = plateau(t, f, 0.2 * T, 0.8 * T)
        dur = duration(t, f)
        v_end = float(res.velocity[-1][:, 0].mean())
        e = res.energies
        ke_ratio = float(e["kinetic"][-1] / e["kinetic"][0])
        rows.append({"nx": nx, "plateau_force_N": Fp, "plateau_err": Fp / F_exact - 1, "duration_s": dur,
                     "duration_err": dur / T - 1, "rebound_velocity": v_end, "rebound_err": -v_end / V0 - 1,
                     "ke_restored": ke_ratio, "dt": s.dt,
                     # the reported quantity takes the raw per-step maximum, i.e. the top of the penalty chatter
                     "qoi_peak_wall_force_err": res.qoi()["peak_wall_force"] / F_exact - 1})
        hist[nx] = (t, f)
    out["V1_elastic_bar"] = {"exact": {"plateau_force_N": F_exact, "duration_s": T, "rebound_velocity": -V0},
                             "runs": rows}
    figs.append(("V1 elastic bar on a rigid wall", hist, (F_exact, T)))
    return rows


def v2_plastic(out: dict, figs: list, H: float = 2.0e9, sy: float = 1.0e8):
    c = np.sqrt(E / RHO)
    T = 2 * L / c
    t_end = 3.0 * T
    t1, f1, _ = bar_1d(4000, L=L, rho=RHO, E=E, sy=sy, H=H, v0=V0, area=A_SIDE ** 2, t_end=t_end)
    rows, hist = [], {"1-D reference (4000 cells)": (t1, f1)}
    for nx in (20, 40, 80):
        res, _ = bar_3d(nx, sy=sy, H=H, t_end=t_end)
        t, f = res.time_history, -res.force_history
        fr = np.interp(t, t1, f1)
        sel = (t > 0.05 * T) & (t < t_end)
        rel_l2 = float(np.linalg.norm(f[sel] - fr[sel]) / np.linalg.norm(fr[sel]))
        imp3, imp1 = float(np.trapezoid(f, t)), float(np.trapezoid(f1, t1))
        e = res.energies
        bal = (e["kinetic"][-1] + e["internal"][-1] + e["contact"][-1]) / e["kinetic"][0] - 1
        rows.append({"nx": nx, "force_rel_l2_vs_1d": rel_l2, "impulse_3d": imp3, "impulse_1d": imp1,
                     "impulse_err": imp3 / imp1 - 1, "plastic_work_J": float(e["plastic"][-1]),
                     "energy_balance_err": float(bal), "max_eps_p": float(res.plastic_strain[-1].max()),
                     "out_of_envelope": bool(res.out_of_envelope)})
        hist[f"3-D nx={nx}"] = (t, f)
    out["V2_plastic_bar"] = {"yield_Pa": sy, "hardening_Pa": H, "yield_force_N": sy * A_SIDE ** 2, "runs": rows}
    figs.append(("V2 elastic-plastic bar vs 1-D reference", hist, (sy * A_SIDE ** 2, T)))
    return rows


def v4_galilean(out: dict, figs: list):
    """Same impact in two frames. Body frame: pole still, body at +v. Pole frame: body still, pole at -v."""
    mesh = box_mesh(0.10, 0.06, 0.012, 20, 12, 2)
    mat = Material(rho=RHO, E=E, nu=0.3, yield_stress=3.9e8, hardening=4.0e8)
    v, R, off, gap = 12.0, 0.025, 0.012, 0.0005
    x0 = 0.10 + gap + R
    T = 1.2e-3
    a = CrashSolver(mesh, material=mat, contact=RigidPole(radius=R, x0=x0, y0=off),
                    initial_velocity=(v, 0, 0), end_time=T, frames=13).run()
    b = CrashSolver(mesh, material=mat, contact=RigidPole(radius=R, x0=x0, y0=off, vx=-v),
                    initial_velocity=(0, 0, 0), end_time=T, frames=13).run()
    # relative displacement: remove the rigid translation of the body frame
    ua = a.displacement - (v * a.times)[:, None, None] * np.array([1.0, 0, 0])
    ub = b.displacement
    du = float(np.linalg.norm(ua[-1] - ub[-1]) / max(np.linalg.norm(ub[-1]), 1e-30))
    fa, fb = a.force_history, b.force_history
    n = min(len(fa), len(fb))
    df = float(np.linalg.norm(fa[:n] - fb[:n]) / max(np.linalg.norm(fa[:n]), 1e-30))
    lat_a = float(np.abs(a.contact_force[:, 1]).max())
    lat_b = float(np.abs(b.contact_force[:, 1]).max())
    wa, wb = float(a.energies["plastic"][-1]), float(b.energies["plastic"][-1])
    out["V4_galilean"] = {"displacement_rel_diff": du, "force_x_rel_diff": df,
                          "peak_lateral_force_body_frame_N": lat_a, "peak_lateral_force_pole_frame_N": lat_b,
                          "plastic_work_body_frame_J": wa, "plastic_work_pole_frame_J": wb,
                          "plastic_work_rel_diff": abs(wa - wb) / max(wa, 1e-30)}
    figs.append(("V4 Galilean invariance (offset pole)",
                 {"body moves, pole still": (a.time_history[:n], -fa[:n]),
                  "pole moves, body still": (b.time_history[:n], -fb[:n])}, None))


def v5_momentum(out: dict):
    mesh = box_mesh(0.10, 0.06, 0.012, 20, 12, 2)
    mat = Material(rho=RHO, E=E, nu=0.3, yield_stress=3.9e8, hardening=4.0e8)
    s = CrashSolver(mesh, material=mat, contact=RigidPole(radius=0.025, x0=0.1255, y0=0.0),
                    initial_velocity=(12.0, 0, 0), end_time=1.2e-3, frames=7)
    r = s.run()
    mass = float(s.node_mass.sum())
    p0 = mass * 12.0
    p1 = float((s.node_mass[:, None] * s.v).sum(0)[0])
    impulse = float(np.sum(r.force_history) * s.dt)        # the force acts over exactly one step each
    out["V5_momentum"] = {"delta_p": p1 - p0, "impulse": impulse,
                          "rel_err": abs((p1 - p0) - impulse) / abs(p1 - p0)}


# ------------------------------------------------------------------------------------------- figures
def plot(figs, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(figs), figsize=(5.2 * len(figs), 4.2))
    for ax, (title, hist, ref) in zip(np.atleast_1d(axes), figs, strict=False):
        for label, (t, f) in hist.items():
            ax.plot(np.asarray(t) * 1e6, np.asarray(f) / 1e3, lw=1.0, label=str(label) if not isinstance(
                label, int) else f"nx={label}")
        if ref is not None and title.startswith("V1"):
            F, T = ref
            ax.plot([0, 0, T * 1e6, T * 1e6], [0, F / 1e3, F / 1e3, 0], "k--", lw=1.2, label="exact")
        if ref is not None and title.startswith("V2"):
            ax.axhline(ref[0] / 1e3, color="k", ls=":", lw=0.8, label="yield force sy·A")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("t (µs)")
        ax.set_ylabel("wall / pole force along x (kN)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "_out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out, figs = {}, []
    t0 = time.time()
    v1_v3_elastic(out, figs)
    v2_plastic(out, figs)
    v4_galilean(out, figs)
    v5_momentum(out)
    out["wall_time_s"] = time.time() - t0
    with open(os.path.join(a.out, "verification.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    plot(figs, os.path.join(a.out, "verification.png"))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
