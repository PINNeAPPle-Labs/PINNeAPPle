"""Run and visualize the small water-column release (not a physical validation)."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pinneapple_simulation.numerical_solvers import PICFLIP2D, PICFLIPConfig


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cfg = PICFLIPConfig(nx=30, ny=20, dx=.04, flip_ratio=.95)
    sim = PICFLIP2D.rectangle(cfg, 9, 13)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharex=True, sharey=True)
    snapshots = []
    for t, ax in zip((0., .15, .30), axes, strict=False):
        if t:
            sim.advance(t-sim.time)
        velocity = np.linalg.norm(sim.velocities, axis=1)
        snapshots.append((sim.positions.copy(), velocity.copy()))
        ax.scatter(sim.positions[:, 0], sim.positions[:, 1], c=velocity, s=4,
                   vmin=0., vmax=3., cmap="viridis")
        ax.set(xlim=(0., cfg.nx*cfg.dx), ylim=(0., cfg.ny*cfg.dx), aspect="equal",
               xlabel="x (m)", title=f"t = {t:.2f} s")
    axes[0].set_ylabel("y (m)")
    fig.colorbar(axes[-1].collections[0], ax=list(axes), label="Particle speed (m/s)", shrink=.8)
    fig.suptitle("Experimental 2D MAC PIC/FLIP liquid column release")
    fig.savefig(out / "tank.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(out / "snapshots.npz", positions=np.stack([p for p, _ in snapshots]),
                        speed=np.stack([v for _, v in snapshots]), times_s=[0., .15, .30])
    fine_cfg = PICFLIPConfig(nx=60, ny=40, dx=.02, flip_ratio=.95)
    fine = PICFLIP2D.rectangle(fine_cfg, 18, 26)
    fine.advance(.30)
    sensitivity = []
    for trial in (sim, fine):
        sensitivity.append({
            "dx_m": trial.config.dx,
            "particles": len(trial.positions),
            "front_max_particle_x_m": float(trial.positions[:, 0].max()),
            "center_of_mass_x_m": float(trial.positions[:, 0].mean()),
            "center_of_mass_y_m": float(trial.positions[:, 1].mean()),
            "max_projected_divergence_1_s": max(x["divergence_after_1_s"] for x in trial.history),
        })
    metrics = {
        "particle_count": len(sim.positions),
        "time_s": sim.time,
        "substeps": len(sim.history),
        "mass_kg_per_m_depth": sim.mass*len(sim.positions),
        "max_p2g_mass_error_kg": max(x["p2g_mass_error_kg"] for x in sim.history),
        "max_projected_divergence_1_s": max(x["divergence_after_1_s"] for x in sim.history),
        "max_projected_cfl": max(x["projected_cfl"] for x in sim.history),
        "wall_collisions": sum(x["wall_collisions"] for x in sim.history),
        "release_grid_sensitivity": sensitivity,
        "scope": "numerical demonstration; grid sensitivity only; not experimental validation",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)
