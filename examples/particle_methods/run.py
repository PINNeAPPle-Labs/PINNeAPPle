"""CPU particle-method demonstrations using PINNeAPPle's existing native solvers.

Run python examples/particle_methods/run.py --out /tmp/particle_methods .
Checks are numerical sanity checks or analytical/reference checks, not field validation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from pinneapple_simulation.granular import ForceModel, Material, Sphere, World
from pinneapple_simulation.granular.coupling import FluidCoupling
from pinneapple_simulation.numerical_solvers.dfsph import DFSPHSolver
from pinneapple_simulation.numerical_solvers.isph import ISPHSolver
from pinneapple_simulation.numerical_solvers.particles import DEM, Liquid, terminal_velocity
from pinneapple_simulation.numerical_solvers.sph import SPHSolver
from pinneapple_simulation.particle_dynamics.geo_mpm import GeoMPM, Sand, box, runout
from pinneapple_simulation.particle_dynamics.molecular_dynamics import (
    MDState,
    MolecularDynamicsSimulator,
)
from pinneapple_simulation.particle_dynamics.mpm import MPMSimulator, MPMState
from pinneapple_simulation.particle_dynamics.particles import SPHParticles


def _record(case, method, reference, limit, error, units, **extra):
    return dict(case=case, method=method, reference=reference, limit=limit,
                error=float(error), error_units=units,
                passes=bool(np.isfinite(error) and error <= limit), **extra)


def sph_cases():
    """Water-packet free flight: center of mass is analytic before wall contact."""
    coords = torch.arange(3, dtype=torch.float32) * .02 + .4
    pos = torch.cartesian_prod(coords, coords, coords)
    dt, steps, g = 1e-4, 10, -9.81
    exact = float(pos[:, 2].mean()) + g * dt ** 2 * steps * (steps + 1) / 2
    states = {}
    rows = []
    for name, cls in [("WCSPH", SPHSolver), ("DFSPH", DFSPHSolver), ("ISPH", ISPHSolver)]:
        solver = cls(h=.045, mass=.008, gravity=[0., 0., g])
        out = solver(pos.clone(), dt=dt, steps=steps)
        points = out.result if name == "WCSPH" else torch.stack([pos, *out.extras["traj_pos"]])
        rho = out.extras["rho"]
        key = name.lower()
        states[key] = points.detach().numpy()
        error = abs(float(points[-1, :, 2].mean()) - exact)
        finite = bool(torch.isfinite(points).all() and torch.isfinite(rho).all() and (rho > 0).all())
        rows.append(_record("Free-falling fluid packet", name, "Discrete constant-g center of mass",
                            2e-5, error, "m", finite_positive_density=finite,
                            n_particles=int(len(pos)), duration_s=dt*steps,
                            min_density_kg_m3=float(rho.min()), max_density_kg_m3=float(rho.max())))
        rows[-1]["passes"] = rows[-1]["passes"] and finite
    # SPHParticles specifically assumes unit mass. Set the corresponding
    # nominal lattice spacing at rho0=1000, not the configurable-mass solver's
    # much finer seed spacing.
    seed_coords = torch.arange(3, dtype=torch.float32) * .1 + .4
    seed = torch.cartesian_prod(seed_coords, seed_coords, seed_coords)
    seed_exact = float(seed[:, 2].mean()) + g * dt ** 2 * steps * (steps + 1) / 2
    solver = SPHParticles(len(seed), .15, dim=3, gravity=(0., 0., g))
    vel = torch.zeros_like(seed)
    trajectory = [seed.clone()]
    pts = seed.clone()
    for _ in range(steps):
        pts, vel = solver(pts, vel, dt)
        trajectory.append(pts)
    points = torch.stack(trajectory)
    states["differentiable_sph"] = points.detach().numpy()
    rows.append(_record("Free-falling fluid packet", "Differentiable SPHParticles",
                        "Discrete constant-g center of mass", 2e-5,
                        abs(float(points[-1, :, 2].mean()) - seed_exact), "m",
                        n_particles=int(len(seed)), duration_s=dt*steps,
                        spacing_m=.1, particle_mass_kg=1.0))
    return rows, states


def mpm_cases():
    """Soft block handling: check free flight; granular silo discharge proxy: column collapse."""
    coords = torch.linspace(.4, .5, 5)
    pos = torch.cartesian_prod(coords, coords)
    dt, steps, gravity = 1e-4, 50, -9.81
    sim = MPMSimulator(grid_resolution=32, dt=dt, dim=2, gravity=(0., gravity),
                       particle_volume=.02**2)
    state = sim(MPMState(pos), n_steps=steps)
    exact = float(pos[:, 1].mean()) + gravity * dt**2 * steps * (steps+1) / 2
    error = abs(float(state.pos[:, 1].mean()) - exact)
    row1 = _record("Soft material transfer before impact", "MLS-MPM/APIC",
                   "Discrete free-flight center of mass", 1e-5, error, "m")
    geo = GeoMPM(domain=(.8, .25), dx=.02, floor="sticky", walls="slip")
    geo.add_body(box((0, 0), (.2, .1)), Sand(friction_deg=30.))
    frames = geo.run(t_end=.8, save_every=.2)
    spread = float((runout(frames[-1]["position"]) - .2) / .2)
    residual_speed = float(np.linalg.norm(frames[-1]["velocity"], axis=1).max())
    row2 = _record("Sand pile / stockpile collapse proxy", "Geomechanics MLS-MPM/APIC",
                   "Maximum final particle speed below 0.05 m/s", .05, residual_speed,
                   "m/s", normalized_runout=spread, qualitative_runout_range=[.2, 1.0])
    row2["passes"] = row2["passes"] and .2 < spread < 1.
    return [row1, row2], {"mpm": np.stack([pos.numpy(), state.pos.detach().numpy()]),
                         "geo_mpm": np.stack([f["position"] for f in frames])}


def dem_cases():
    """Granular contact handling and isolated particle sedimentation in a liquid."""
    world = World(gravity=(0., 0., 0.), model=ForceModel(mode="hertz"))
    material = Material(density=1000., E=5e7, nu=.3, restitution=1., mu=.5, mu_roll=.05)
    world.add(Sphere(.01, density=1000.), position=(-.011, 0., 0.),
              velocity=(.5, 0., 0.), material=material)
    world.add(Sphere(.01, density=1000.), position=(.011, .002, 0.),
              velocity=(-.5, 0., 0.), material=material)
    world.finalize()
    initial = world.position.copy()
    momentum = world.momentum().copy()
    world.run(steps=3000, dt=1e-6)
    err = float(np.linalg.norm(world.momentum() - momentum))
    row1 = _record("Granular material contacts", "DEM Hertz",
                   "Conservation of net momentum in isolated pair", 1e-12, err, "kg m/s")
    # Independent scalar drag force balance under prescribed quiescent water.
    liquid = Liquid(rho=998., mu=.001)
    diameter, density, dt, time = .001, 2500., 1e-4, .25
    ref = terminal_velocity(diameter, density, liquid)
    grain = DEM(np.array([[0., 0., .5]]), diameter, density, liq=liquid, dt=dt)
    traj = [grain.x.copy()]
    for i in range(round(time/dt)):
        grain.step(np.zeros((1, 3)), sigma=0., T_L=1.)
        if (i+1) % 100 == 0:
            traj.append(grain.x.copy())
    measured = float(-grain.v[0, 2])
    row2 = _record("Settling tank, dilute sphere", "Lagrangian DEM / prescribed-liquid drag",
                   "Schiller–Naumann terminal-velocity force balance", .02,
                   abs(measured-ref)/ref, "relative", ref_m_s=ref, measured_m_s=measured)
    world2 = World(gravity=(0., -9.81, 0.))
    world2.add(Sphere(diameter/2, density=density), position=(0., .5, 0.))
    world2.finalize()
    FluidCoupling(velocity=np.zeros(3), rho=liquid.rho, mu=liquid.mu).attach(world2)
    world2.run(steps=round(time/dt), dt=dt)
    measured2 = float(-world2.velocity[0, 1])
    row3 = _record("Settling tank, granular-fluid coupling", "DEM granular FluidCoupling",
                   "Schiller–Naumann terminal-velocity force balance", .02,
                   abs(measured2-ref)/ref, "relative", ref_m_s=ref, measured_m_s=measured2)
    return [row1, row2, row3], {"dem": np.stack([initial, world.position.copy()]),
                               "settling": np.asarray(traj),
                               "granular_coupling_final": world2.position.copy()}


def molecular_case():
    """Small material-screening surrogate for simple LJ pair interactions, reduced units."""
    pos = torch.cartesian_prod(*[torch.arange(2, dtype=torch.float32)*1.2 + 2.] * 3)
    vel = .05 * torch.randn(pos.shape, generator=torch.Generator().manual_seed(0))
    sim = MolecularDynamicsSimulator(epsilon=1., sigma=1., mass=1., cutoff=2.5,
                                     box_size=10., dim=3)
    state = MDState(pos, vel)
    energies = [float(sim.total_energy(state))]
    for _ in range(300):
        state = sim.step(state, 1e-3)
        energies.append(float(sim.total_energy(state)))
    energy = np.asarray(energies)
    err = float(np.max(np.abs(energy-energy[0])) / max(abs(energy[0]), 1.))
    row = _record("Lennard-Jones equilibrium lattice perturbation", "NVE molecular dynamics",
                  "Relative max energy drift in short velocity-Verlet trajectory", .05, err, "relative",
                  system_units="Lennard-Jones reduced units")
    return [row], {"md_energy": energy, "md_final": state.pos.detach().numpy()}


def charged_case():
    """Basic low-energy uniform-field textbook check, not an RF/device design."""
    from pinneapple_simulation.electromagnetics.particles import M_P, Q_E, push, uniform
    speed, field = 1000., .01
    dt = (2*math.pi*M_P/(Q_E*field))/200
    out = push([[0., 0., 0.]], [[speed, 0., 0.]], Q_E, M_P,
               B=uniform((0., 0., field)), dt=dt, n_steps=200)
    energy = out["kinetic_energy"][:, 0]
    err = float(np.max(np.abs(energy-energy[0]))/energy[0])
    return [_record("Low-energy laboratory ion motion", "Boris particle pusher",
                    "Kinetic energy invariant in uniform magnetic field", 1e-10, err, "relative")], {
        "charged_trajectory": out["x"]}


def run_all():
    rows, arrays = [], {}
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for case in [sph_cases, mpm_cases, dem_cases, molecular_case, charged_case]:
            checks, trajectories = case()
            rows.extend(checks)
            arrays.update(trajectories)
    finally:
        torch.set_num_threads(previous_threads)
    return rows, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, arrays = run_all()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "checks.json").write_text(json.dumps(rows, indent=2) + "\n")
    np.savez_compressed(args.out / "trajectories.npz", **arrays)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
