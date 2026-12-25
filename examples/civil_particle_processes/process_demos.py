"""Small interacting free-surface and bulk-solid process demos (exploratory)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pinneapple_simulation.granular import Material, Sphere, Wall, World
from pinneapple_simulation.numerical_solvers.sph import SPHSolver, SPHState
from pinneapple_simulation.numerical_solvers.sph_boundaries import reflect_box


def water_release():
    """A coarse 2D water column releasing into a rectangular flume.

    Native WCSPH interactions and a separate explicit hard-box wall operator.
    Mass and density use unit depth. This is an exploratory free-surface
    snapshot case, not a validated dam-break reference.
    """
    dx, dt, steps = 0.04, 0.0005, 500
    x = torch.arange(5) * dx + dx / 2
    y = torch.arange(6) * dx + dx / 2
    pos = torch.cartesian_prod(x, y)
    state = SPHState(
        pos, torch.zeros_like(pos), torch.zeros(len(pos)), torch.zeros(len(pos))
    )
    solver = SPHSolver(h=0.08, mass=1000 * dx**2, c0=5.0, mu=0.02, gravity=[0.0, -9.81])
    low, high = torch.tensor([0.0, 0.0]), torch.tensor([0.8, 0.45])
    frames = [state.pos.detach().numpy().copy()]
    for n in range(steps):
        state = solver.step(state, dt)
        p, v = reflect_box(state.pos, state.vel, low, high, restitution=0.0)
        state = SPHState(p, v, state.rho, state.p)
        if (n + 1) % 50 == 0:
            frames.append(p.detach().numpy().copy())
    a = np.asarray(frames)
    stats = {
        "method": "WCSPH with hard reflecting box",
        "n_particles": len(pos),
        "duration_s": steps * dt,
        "spacing_m": dx,
        "density_kg_m3_range": [float(state.rho.min()), float(state.rho.max())],
        "initial_front_m": float(a[0, :, 0].max()),
        "final_front_m": float(a[-1, :, 0].max()),
        "finite": bool(np.isfinite(a).all()),
        "contained": bool((a >= 0.0).all() and (a <= high.numpy() + 1e-7).all()),
        "limit": "Coarse qualitative simulation; no experimental free-surface reference, pressure/density convergence or mesh study.",
    }
    return a, stats


def silo_receiving_bin():
    """Ideal granular beads dropping from an open chute into a receiving bin."""
    mat = Material(density=2500.0, E=5e7, nu=0.3, restitution=0.3, mu=0.5, mu_roll=0.05)
    # Finite plane contact via n·x <= offset; floor, left, right and depth bounds.
    walls = [
        Wall(np.array([[0.0, -1.0, 0.0]]), np.array([0.0]), material=mat),
        Wall(np.array([[-1.0, 0.0, 0.0]]), np.array([0.12]), material=mat),
        Wall(np.array([[1.0, 0.0, 0.0]]), np.array([0.12]), material=mat),
        Wall(np.array([[0.0, 0.0, -1.0]]), np.array([0.05]), material=mat),
        Wall(np.array([[0.0, 0.0, 1.0]]), np.array([0.05]), material=mat),
    ]
    world = World(gravity=(0.0, -9.81, 0.0), walls=walls)
    for i in range(3):
        for j in range(4):
            world.add(
                Sphere(0.009, density=2500.0),
                position=((i - 1) * 0.021 + 0.001 * j, 0.04 + j * 0.022, 0.0),
                material=mat,
            )
    world.finalize()
    initial = world.position.copy()
    hist = world.run(steps=5000, dt=5e-5, every=500, snapshot=True)
    a = np.concatenate([initial[None], np.asarray(hist["frames"])])
    stats = {
        "method": "Native granular World DEM",
        "n_particles": len(initial),
        "duration_s": 0.25,
        "initial_com_height_m": float(initial[:, 1].mean()),
        "final_com_height_m": float(a[-1, :, 1].mean()),
        "final_max_speed_m_s": float(np.linalg.norm(world.velocity, axis=1).max()),
        "peak_contacts": int(max(hist["contacts"])),
        "finite": bool(np.isfinite(a).all()),
        "limit": "Uncalibrated laboratory-scale receiving bin; fixed ideal spheres not a measured hopper discharge-rate case.",
    }
    return a, stats


def run(out: Path):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        water, ws = water_release()
        beads, bs = silo_receiving_bin()
    finally:
        torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    (out / "process_checks.json").write_text(
        json.dumps({"water": ws, "beads": bs}, indent=2) + "\n"
    )
    np.savez_compressed(out / "process_snapshots.npz", water=water, beads=beads)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for col, i in enumerate([0, len(water) // 2, len(water) - 1]):
        ax = axes[0, col]
        ax.scatter(water[i, :, 0], water[i, :, 1], c="#1572a1", s=24)
        ax.set(
            xlim=(-0.02, 0.82),
            ylim=(-0.02, 0.47),
            aspect="equal",
            title=f"Water release — {i / (len(water) - 1) * 0.25:.3f} s",
            xlabel="x (m)",
            ylabel="y (m)",
        )
        ax.grid(alpha=0.2)
    for col, i in enumerate([0, len(beads) // 2, len(beads) - 1]):
        ax = axes[1, col]
        for x, y, _ in beads[i]:
            ax.add_patch(plt.Circle((x, y), 0.009, fc="#c18b53", ec="#664624", lw=0.5))
        ax.set(
            xlim=(-0.13, 0.13),
            ylim=(0.0, 0.13),
            aspect="equal",
            title=f"Bead bin — frame {i}/{len(beads) - 1}",
            xlabel="x (m)",
            ylabel="y (m)",
        )
        ax.grid(alpha=0.2)
    fig.suptitle(
        "PINNeAPPle | actual computed snapshots (exploratory, not plant validation)"
    )
    fig.savefig(out / "process_snapshots.png", dpi=140)
    plt.close(fig)
    print(json.dumps({"water": ws, "beads": bs}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
