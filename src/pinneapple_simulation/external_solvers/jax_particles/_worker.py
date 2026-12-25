"""Isolated JAX-SPH/JAX-MD worker for numerical reference cases only."""

import argparse
import json
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

SPH_COMMIT = "808f87489e2d4d1f39efa69709fda45118d8f7f3"


def md_reference(out):
    if version("jax-md") != "0.2.29" or version("jax") != "0.6.2":
        raise RuntimeError(
            "JAX-MD reference requires documented isolated 0.2.29/JAX 0.6.2 environment"
        )
    import jax
    import jax.numpy as jnp
    from jax_md import energy, simulate, space

    jax.config.update("jax_enable_x64", True)
    # Abstract inert pair, reduced mathematical units, no material calibration.
    displacement, shift = space.free()
    spring = energy.simple_spring_bond(displacement, jnp.array([[0, 1]]), length=1.0, epsilon=2.0)
    levels = []
    for n in (100, 200, 400):
        dt = 2.0 / n
        init, step = simulate.nve(spring, shift, dt)
        initial = jnp.array([[-0.55, 0.0], [0.55, 0.0]], dtype=jnp.float64)
        state = init(
            jax.random.PRNGKey(0),
            initial,
            kT=0.0,
            mass=jnp.float64(1.0),
            momenta=jnp.zeros_like(initial),
        )
        pos, momenta, force, potentials = [], [], [], []
        for i in range(n + 1):
            pos.append(np.asarray(state.position))
            momenta.append(np.asarray(state.momentum))
            force.append(np.asarray(state.force))
            potentials.append(float(spring(state.position)))
            if i < n:
                state = step(state)
        p, v, f = (np.stack(x) for x in (pos, momenta, force))
        en = np.asarray(potentials) + 0.5 * (v**2).sum(axis=(1, 2))
        t = np.arange(n + 1) * dt
        # Independent exact relative displacement and velocity.
        extension = 0.1 * np.cos(2 * t)
        expected = np.zeros_like(p)
        expected[:, 0, 0], expected[:, 1, 0] = -(1 + extension) / 2, (1 + extension) / 2
        force_ref = np.zeros_like(f)
        observed_extension = p[:, 1, 0] - p[:, 0, 0] - 1
        force_ref[:, 0, 0], force_ref[:, 1, 0] = 2 * observed_extension, -2 * observed_extension
        if not all(np.isfinite(x).all() for x in (p, v, f, en)):
            raise RuntimeError("MD produced nonfinite history")
        row = {
            "steps": n,
            "dt": dt,
            "max_position_error": float(abs(p - expected).max()),
            "max_force_error": float(abs(f - force_ref).max()),
            "energy_relative_drift": float(abs(en - en[0]).max() / en[0]),
            "max_momentum": float(np.linalg.norm(v.sum(axis=1), axis=1).max()),
            "max_center_of_mass": float(np.linalg.norm(p.mean(axis=1), axis=1).max()),
        }
        levels.append(row)
        np.savez_compressed(
            out / f"md_{n}.npz",
            time=t,
            coordinates=p,
            velocity=v,
            force=f,
            potential=np.asarray(potentials),
            energy=en,
            exact_coordinates=expected,
        )
    report = {
        "backend": "JAX-MD",
        "jax": version("jax"),
        "upstream": version("jax-md"),
        "scope": "dimensionless inert spring-pair, analytical reference",
        "levels": levels,
        "device": jax.default_backend(),
        "native": True,
    }
    return report


def sph_reference(out, checkout):
    import h5py
    import yaml

    checkout = checkout.resolve(strict=True)
    commit = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != SPH_COMMIT:
        raise RuntimeError(f"JAX-SPH checkout must match {SPH_COMMIT}; found {commit}")
    if subprocess.check_output(
        [
            "git",
            "-C",
            str(checkout),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "main.py",
            "cases/tgv.py",
            "cases/tgv.yaml",
            "jax_sph",
        ],
        text=True,
    ).strip():
        raise RuntimeError("JAX-SPH selected source is dirty")
    if version("jax-sph") != "0.1.0" or version("jax") != "0.6.2":
        raise RuntimeError(
            "JAX-SPH reference requires the documented isolated 0.1.0/JAX 0.6.2 environment"
        )
    levels = []
    for n in (10, 20, 40):
        level = out / f"sph_{n}"
        level.mkdir()
        dx, dt = 1 / n, 0.01 / n
        # The pinned native runner saves label k *after* k+1 steps; use actual time.
        # Request 40,80,160 steps with integer-aligned snapshot cadence.
        cadence = n
        output = subprocess.run(
            [
                sys.executable,
                str(checkout / "main.py"),
                "config=cases/tgv.yaml",
                "gpu=-1",
                f"case.dx={dx}",
                "solver.t_end=0.04",
                f"solver.dt={dt}",
                f"io.write_every={cadence}",
                f"io.data_path={level}",
            ],
            cwd=checkout,
            capture_output=True,
            text=True,
            timeout=120,
        )
        (level / "run.log").write_text(output.stdout + "\n" + output.stderr)
        if output.returncode:
            raise RuntimeError(f"JAX-SPH native runner failed; see {level / 'run.log'}")
        files = sorted(level.glob("*/traj_*.h5"))
        if len(files) != 5:
            raise RuntimeError(f"unexpected native snapshot count: {len(files)}")
        cfg = yaml.safe_load((files[0].parent / "config.yaml").read_text())
        if not np.isclose(cfg["solver"]["dt"], dt):
            raise ValueError("upstream timestep mismatch")
        pos, velocity, density, pressure, masses, time, exact = [], [], [], [], [], [], []
        for path in files:
            label = int(path.stem.split("_")[-1])
            t = (label + 1) * dt
            with h5py.File(path) as f:
                if np.any(f["tag"][:] != 0):
                    raise RuntimeError("unexpected non-fluid particle")
                r, u, rho, p, m = (f[k][:] for k in ("r", "u", "rho", "p", "mass"))
            if (
                r.shape != (n * n, 2)
                or u.shape != r.shape
                or any(x.shape != (n * n,) for x in (rho, p, m))
            ):
                raise ValueError("unexpected native field shapes")
            if (
                not all(np.isfinite(x).all() for x in (r, u, rho, p, m))
                or np.any(rho <= 0)
                or np.any(m <= 0)
            ):
                raise ValueError("nonfinite or inadmissible native fields")
            decay = math.exp(
                -8
                * math.pi**2
                * float(cfg["case"]["viscosity"])
                * t
                / float(cfg["case"]["rho_ref"])
            )
            x, y = r.T
            k = 2 * math.pi
            analytic = decay * np.column_stack(
                [-np.cos(k * x) * np.sin(k * y), np.sin(k * x) * np.cos(k * y)]
            )
            pos.append(r)
            velocity.append(u)
            density.append(rho)
            pressure.append(p)
            masses.append(m)
            time.append(t)
            exact.append(analytic)
        r, u, rho, p, m, ref = (
            np.stack(x) for x in (pos, velocity, density, pressure, masses, exact)
        )
        ek = 0.5 * (m * (u * u).sum(axis=-1)).sum(axis=1)
        momentum = (m[..., None] * u).sum(axis=1)
        rms = np.linalg.norm((u - ref).reshape(len(time), -1), axis=1) / np.linalg.norm(
            ref.reshape(len(time), -1), axis=1
        )
        level_report = {
            "n": n,
            "particles": n * n,
            "dt": dt,
            "times": time,
            "mass_relative_change": float(abs(m.sum(axis=1) / m.sum(axis=1)[0] - 1).max()),
            "maximum_momentum_norm": float(np.linalg.norm(momentum, axis=1).max()),
            "relative_velocity_l2": rms.tolist(),
            "kinetic_energy": ek.tolist(),
            "incompressible_continuum_kinetic_energy": (
                0.25
                * np.exp(
                    -16
                    * math.pi**2
                    * float(cfg["case"]["viscosity"])
                    * np.asarray(time)
                    / float(cfg["case"]["rho_ref"])
                )
            ).tolist(),
            "density_min": float(rho.min()),
            "density_max": float(rho.max()),
            "max_periodic_coordinate_violation": float(max(0, -r.min(), r.max() - 1)),
        }
        levels.append(level_report)
        np.savez_compressed(
            level / "fields.npz",
            time=time,
            coordinates=r,
            velocity=u,
            density=rho,
            pressure=p,
            mass=m,
            exact_velocity=ref,
            kinetic_energy=ek,
            momentum=momentum,
        )
    return {
        "backend": "JAX-SPH",
        "jax": version("jax"),
        "upstream": version("jax-sph"),
        "commit": commit,
        "scope": "periodic dimensionless Taylor-Green viscous benchmark; weakly compressible numerical approximation",
        "native": True,
        "levels": levels,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["md", "sph"])
    p.add_argument("out", type=Path)
    p.add_argument("--checkout", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = (
        md_reference(args.out) if args.backend == "md" else sph_reference(args.out, args.checkout)
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
