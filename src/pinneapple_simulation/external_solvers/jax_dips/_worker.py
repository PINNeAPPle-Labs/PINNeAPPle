"""Native JAX-DIPS passive interface translation (dimensionless mathematics)."""

import argparse
import hashlib
import json
import math
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

COMMIT = "b9c8a95ee62381d9f4d3d087bb9280706d542ba4"


def native_geometry(grid, phi):
    import jax
    import jax.numpy as jnp
    from jax_dips.domain import interpolate
    from jax_dips.geometry import geometric_integrations_per_point as geom

    interp = interpolate.nonoscillatory_quadratic_interpolation(phi, grid)
    vertices, classify = geom.get_vertices_of_cell_intersection_with_interface(interp)

    def one(points):
        return jnp.ones(points.shape[0], dtype=points.dtype)

    surface, bulk = geom.integrate_over_gamma_and_omega_m(vertices, classify, one)
    # Native quadrature per grid-centered cell; batching bounds CPU memory.
    evaluate = jax.jit(
        jax.vmap(
            lambda point: jnp.stack(
                [
                    surface(point, grid.dx, grid.dy, grid.dz),
                    bulk(point, grid.dx, grid.dy, grid.dz),
                ]
            )
        )
    )
    values = []
    for start in range(0, len(grid.R), 256):
        points = grid.R[start : start + 256]
        size = len(points)
        if size < 256:
            points = jnp.concatenate([points, jnp.repeat(points[-1:], 256 - size, axis=0)])
        values.append(np.asarray(evaluate(points))[:size])
    return np.concatenate(values)


def case(out, n, steps):
    import jax
    import jax.numpy as jnp
    from jax_dips.domain import mesh
    from jax_dips.solvers.advection import solver_advection

    center = jnp.array([-0.2, 0.1, 0.0], dtype=jnp.float32)
    velocity = jnp.array([0.15, 0.07, 0.0], dtype=jnp.float32)
    radius = 0.4
    duration = 0.4
    dt = duration / steps
    axis = jnp.linspace(-1, 1, n, dtype=jnp.float32)
    init_mesh, _ = mesh.construct(3)
    grid = init_mesh(axis, axis, axis)

    def initial(r):
        return jnp.linalg.norm(r - center) - radius

    def vel(r, time):
        del time
        return jnp.broadcast_to(velocity, r.shape)

    init, advance, _, _ = solver_advection.level_set(initial, dt)
    state = init(vel, grid.R)
    native_advance = jax.jit(lambda state, t: advance(vel, state, grid, t))
    frames, exact, times, geometries = [], [], [], []
    for i in range(steps + 1):
        if i in (0, steps // 2, steps):
            time = i * dt
            native_phi = np.asarray(state.phi)
            ref = (
                np.linalg.norm(np.asarray(grid.R) - np.asarray(center + time * velocity), axis=1)
                - radius
            )
            if not np.isfinite(native_phi).all():
                raise ValueError("nonfinite native level set")
            frames.append(native_phi)
            exact.append(ref)
            times.append(time)
            geometries.append(native_geometry(grid, state.phi))
        if i < steps:
            state = native_advance(state, jnp.float32(i * dt))
    xyz, phi, reference, geom = (
        np.asarray(grid.R),
        np.stack(frames),
        np.stack(exact),
        np.stack(geometries),
    )
    area, vol = geom.sum(axis=1).T
    if not np.isfinite(geom).all():
        raise ValueError("nonfinite native geometric quadrature")
    ideal_area, ideal_volume = 4 * math.pi * radius**2, 4 * math.pi * radius**3 / 3
    # Analytic narrow-band error: boundary extrapolation is not part of this interior interface study.
    band = abs(reference) < 2 * float(grid.dx)
    rms = np.sqrt(((phi - reference) ** 2 * band).sum(axis=1) / band.sum(axis=1))
    row = {
        "n": n,
        "steps": steps,
        "dt": dt,
        "dx": float(grid.dx),
        "time": times,
        "band_rms": rms.tolist(),
        "area": area.tolist(),
        "volume": vol.tolist(),
        "analytic_area": ideal_area,
        "analytic_volume": ideal_volume,
        "max_relative_area_error": float(abs(area / ideal_area - 1).max()),
        "max_relative_volume_error": float(abs(vol / ideal_volume - 1).max()),
        "relative_volume_drift": float(abs(vol / vol[0] - 1).max()),
        # Divergence-theorem consistency for a known mathematical radial field:
        # prescribed exact-sphere normal integrand r versus constant divergence 3,
        # not an evaluated numerical interface normal or a solved flux field.
        "analytic_flux_identity_relative": float(
            abs(radius * area - 3 * vol).max() / (3 * ideal_volume)
        ),
    }
    np.savez_compressed(
        out / f"interface_{n}.npz",
        coordinates=xyz,
        axis=np.asarray(axis),
        time=times,
        phi=phi,
        exact_phi=reference,
        cell_area=geom[..., 0],
        cell_volume=geom[..., 1],
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    args = p.parse_args()
    checkout = args.checkout.resolve(strict=True)
    sha = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if sha != COMMIT:
        raise ValueError("unsupported JAX-DIPS checkout")
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(checkout),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "jax_dips",
            "setup.py",
        ],
        text=True,
    )
    if dirty.strip():
        raise ValueError("JAX-DIPS source is dirty")
    if version("jax-dips") != "0.2.1" or version("jax") != "0.6.2":
        raise ValueError("unsupported isolated JAX-DIPS runtime")
    import jax_dips

    # Match installed source to the exact official checkout, not merely version metadata.
    installed = Path(jax_dips.__file__).parent
    source_hashes = {}
    for path in sorted(installed.rglob("*.py")):
        rel = path.relative_to(installed)
        expected = checkout / "jax_dips" / rel
        if not expected.is_file() or path.read_bytes() != expected.read_bytes():
            raise ValueError(f"installed JAX-DIPS source differs: {rel}")
        source_hashes[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = [case(out, n, s) for n, s in ((17, 8), (25, 16), (33, 32))]
    report = {
        "backend": "JAX-DIPS",
        "native": True,
        "installed_source_hashes": source_hashes,
        "commit": sha,
        "upstream": version("jax-dips"),
        "jax": version("jax"),
        "scope": "dimensionless passive 3D interface advection and native geometric quadrature, not Poisson or Navier-Stokes",
        "levels": rows,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
