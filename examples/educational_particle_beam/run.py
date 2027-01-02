"""Low-energy academic test particles in prescribed uniform E and B.

No accelerator geometry, electrodes, field-generation or collective beam
dynamics are simulated. The nonrelativistic mode enables exact verification.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from pinneapple_simulation.electromagnetics import particles as P


def simulate(n_steps=1600):
    """Return native trajectory and exact classical uniform-field solution."""
    # An intentionally low-energy academic example, not device specifications.
    q, m = -P.Q_E, P.M_E
    Ez, Bz, end = -5., 2e-5, 1.2e-6
    az, omega = q*Ez/m, q*Bz/m
    phases = np.linspace(0, 2*np.pi, 9, endpoint=False)
    vperp = np.linspace(2e5, 3e5, len(phases))
    x0 = np.column_stack((.012*np.cos(phases), .012*np.sin(phases), np.zeros(len(phases))))
    v0 = np.column_stack((vperp*np.cos(phases), vperp*np.sin(phases), np.full(len(phases), 2e5)))
    out = P.push(x0, v0, q, m, E=P.uniform((0,0,Ez)), B=P.uniform((0,0,Bz)),
                 dt=end/n_steps, n_steps=n_steps, relativistic=False)
    t = out["t"][:, None]
    w = omega*t
    c, s = np.cos(w), np.sin(w)
    vx0, vy0, vz0 = v0.T
    exact_v = np.stack((vx0*c+vy0*s, -vx0*s+vy0*c, vz0+az*t), axis=-1)
    exact_x = x0 + np.stack(((vx0*s+vy0*(1-c))/omega,
                              (vx0*(c-1)+vy0*s)/omega,
                              vz0*t+.5*az*t*t), axis=-1)
    exact_energy = .5*m*np.sum(exact_v**2, axis=-1)/P.Q_E
    # This uses numerical positions independently of numerical kinetic energy.
    work = q*Ez*(out["x"][:,:,2]-x0[:,2])/P.Q_E
    energy = out["kinetic_energy"]/P.Q_E
    return out, exact_x, exact_v, energy, exact_energy, work


def run(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    convergence = []
    for n in (100,200,400,800,1600):
        out, exact_x, exact_v, energy, exact_energy, work = simulate(n)
        convergence.append({"steps":n,"dt_s":float(out["t"][1]),
                            "max_position_error_m":float(np.max(np.linalg.norm(out["x"]-exact_x, axis=-1))),
                            "max_velocity_error_m_s":float(np.max(np.linalg.norm(out["v"]-exact_v, axis=-1))),
                            "max_energy_error_eV":float(np.max(np.abs(energy-exact_energy))),
                            "max_discrete_work_energy_error_eV":float(np.max(np.abs(energy-energy[0]-work)))})
    order_x = np.log2(convergence[-2]["max_position_error_m"]/convergence[-1]["max_position_error_m"])
    order_v = np.log2(convergence[-2]["max_velocity_error_m_s"]/convergence[-1]["max_velocity_error_m_s"])
    max_speed = np.linalg.norm(out["v"],axis=-1).max()
    metrics = {"scope":"noninteracting low-energy classical test electrons; no device model",
               "particles":len(out["x"][0]),"initial_energy_eV_range":energy[0,[0,-1]].tolist(),
               "final_energy_eV_range":energy[-1,[0,-1]].tolist(),
               "max_speed_over_c":float(max_speed/P.C0),"max_position_error_m":convergence[-1]["max_position_error_m"],
               "max_discrete_work_energy_error_eV":convergence[-1]["max_discrete_work_energy_error_eV"],
               "observed_position_order":float(order_x),"observed_velocity_order":float(order_v),
               "convergence":convergence}
    (out_dir/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    np.savez_compressed(out_dir/"trajectories.npz", t_s=out["t"],positions_m=out["x"],velocities_m_s=out["v"],
                        kinetic_energy_eV=energy,exact_positions_m=exact_x,exact_velocities_m_s=exact_v,
                        exact_energy_eV=exact_energy,work_eV=work)
    # Blender's bundled Python does not require numpy to read this compact scene input.
    (out_dir/"scene_input.json").write_text(json.dumps({"trajectories":out["x"][::8].tolist(),
                                                      "energy_eV":energy[::8].tolist(),
                                                      "time_s":out["t"][::8].tolist()}))
    print(json.dumps(metrics,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
