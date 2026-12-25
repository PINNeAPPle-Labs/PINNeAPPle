"""Optional external scientific JAX package adapters.

No third-party code is bundled. Each native result remains on its backend
until explicit host export to PhysicalSample. Missing or failed backends
raise; importing this module does not install or select a backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np


def require_package(module: str, distribution: str, tested_version: str):
    """Load explicitly tested versions; do not silently substitute another backend."""
    try:
        # Some packages initialize constants at import time; enable the
        # precision used by the verified contract before importing them.
        import jax

        jax.config.update("jax_enable_x64", True)
        native = import_module(module)
        actual = version(distribution)
    except (ImportError, PackageNotFoundError) as exc:
        raise ImportError(f"Install the optional {distribution}=={tested_version} runtime") from exc
    if actual != tested_version:
        raise RuntimeError(
            f"{distribution} {actual} is not validated by this adapter; tested {tested_version}"
        )
    return native


@dataclass(frozen=True)
class JAXGridResult:
    """Named fields with explicit coordinate arrays and recorded backend."""

    fields: dict[str, Any]
    coords: dict[str, np.ndarray]
    diagnostics: dict[str, Any]
    backend: str
    backend_version: str
    equation: str
    boundary: str
    units: dict[str, str]

    def to_physical_sample(self):
        """Intentional host copy; no gradients cross the export boundary."""
        import xarray as xr

        from pinneapple_data.physical_sample import PhysicalSample

        dims = tuple(self.coords)
        if not dims or not self.fields:
            raise ValueError("grid has no coordinates or fields")
        for name, values in self.coords.items():
            axis = np.asarray(values)
            if (
                axis.ndim != 1
                or len(axis) == 0
                or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)
            ):
                raise ValueError(f"invalid coordinate axis {name}")
        shape = tuple(len(self.coords[k]) for k in dims)
        values = {}
        for name, field in self.fields.items():
            arr = np.asarray(field)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"invalid {name} grid shape or values")
            values[name] = (dims, arr, {"units": self.units.get(name, "")})
        state = xr.Dataset(values, coords=self.coords)
        return PhysicalSample(
            state=state,
            schema={"equation": self.equation, "boundary": self.boundary, "units": self.units},
            domain={"type": "grid", "axes": dims},
            provenance={
                "backend": self.backend,
                "backend_version": self.backend_version,
                "scope": "numerical experiment, not experimental validation",
            },
            extras={"diagnostics": self.diagnostics},
        )


def _positive(value, name):
    v = float(value)
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return v


def exponax_vorticity_stepper(
    n: int,
    length: float,
    dt: float,
    viscosity: float,
    *,
    injection_mode: int | None = None,
    injection_scale: float = 1.0,
    drag: float = -0.1,
):
    """Actual Exponax 2D periodic Navier-Stokes vorticity ETDRK4 stepper.

    Native input/output convention: (1, n, n) with channel-first vorticity.
    JAX transformations remain usable on the returned callable. Constructor
    accepts a fixed physical configuration, not traced geometry or viscosity.
    """
    if isinstance(n, bool) or int(n) != n or not 8 <= n <= 512 or n % 2:
        raise ValueError("n must be an even integer in [8,512]")
    length = _positive(length, "length")
    dt = _positive(dt, "dt")
    viscosity = _positive(viscosity, "viscosity")
    ex = require_package("exponax", "exponax", "0.2.1")
    if injection_mode is None:
        return ex.stepper.NavierStokesVorticity(
            2, length, int(n), dt, diffusivity=viscosity, order=4
        )
    # This Exponax version scales its vorticity forcing by integer wavenumber;
    # restrict the forced contract to L=2*pi so physical k equals integer k.
    if not np.isclose(length, 2 * np.pi, rtol=1e-12, atol=0):
        raise ValueError("forced Kolmogorov bridge requires L=2*pi")
    if (
        isinstance(injection_mode, bool)
        or int(injection_mode) != injection_mode
        or not 1 <= injection_mode < n / 3
    ):
        raise ValueError("injection mode must lie in the retained Fourier band")
    if not np.isfinite(drag) or drag > 0:
        raise ValueError("drag must be finite and nonpositive")
    scale = _positive(injection_scale, "injection scale")
    return ex.stepper.KolmogorovFlowVorticity(
        2,
        length,
        int(n),
        dt,
        diffusivity=viscosity,
        injection_mode=int(injection_mode),
        injection_scale=scale,
        drag=float(drag),
        order=4,
    )


def _velocity_from_omega(omega, length):
    # Independent spectral diagnostic; solver time integration is Exponax's.
    import jax.numpy as jnp

    n = omega.shape[-1]
    k = 2 * jnp.pi * jnp.fft.fftfreq(n, d=length / n)
    kx, ky = jnp.meshgrid(k, k, indexing="ij")
    norm = kx * kx + ky * ky
    wh = jnp.fft.fft2(omega)
    psi = wh / jnp.where(norm == 0, 1.0, norm)
    psi = jnp.where(norm == 0, 0.0, psi)
    # Nyquist derivatives are ambiguous on a real periodic grid; the
    # dealiased benchmark excludes these modes.
    dx = kx.at[n // 2, :].set(0.0)
    dy = ky.at[:, n // 2].set(0.0)
    u = jnp.fft.ifft2(1j * dy * psi).real
    v = jnp.fft.ifft2(-1j * dx * psi).real
    div = jnp.fft.ifft2(1j * dx * jnp.fft.fft2(u) + 1j * dy * jnp.fft.fft2(v)).real
    curl = jnp.fft.ifft2(1j * dx * jnp.fft.fft2(v) - 1j * dy * jnp.fft.fft2(u)).real
    return u, v, div, curl


def run_exponax_vorticity(
    omega0,
    *,
    length=2 * np.pi,
    dt=0.01,
    viscosity=0.01,
    steps=20,
    injection_mode=None,
    injection_scale=1.0,
    drag=-0.1,
):
    """Run a finite, mean-zero, 2D periodic vorticity initial condition.

    Native arrays in the result have axes (t,x,y); t includes t=0. No labels
    such as 'DNS validated' are inferred from the flow configuration.
    """
    require_package("exponax", "exponax", "0.2.1")
    import jax
    import jax.numpy as jnp

    arr = np.asarray(omega0)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or not np.isfinite(arr).all():
        raise ValueError("omega0 must be a finite square 2D grid")
    if abs(arr.mean()) > 1e-10 * max(1.0, float(np.max(np.abs(arr)))):
        raise ValueError("periodic vorticity must have zero spatial mean")
    if isinstance(steps, bool) or int(steps) != steps or not 1 <= steps <= 1000:
        raise ValueError("steps must be an integer in [1,1000]")
    n = arr.shape[0]
    if (steps + 1) * n * n > 20_000_000:
        raise ValueError("requested trajectory is too large")
    jax.config.update("jax_enable_x64", True)
    ex = require_package("exponax", "exponax", "0.2.1")
    steps = int(steps)
    stepper = exponax_vorticity_stepper(
        n,
        length,
        dt,
        viscosity,
        injection_mode=injection_mode,
        injection_scale=injection_scale,
        drag=drag,
    )
    trajectory = ex.rollout(stepper, int(steps), include_init=True)(
        jnp.asarray(arr, dtype=jnp.float64)[None]
    )[:, 0]
    u, v, div, curl = jax.vmap(lambda w: _velocity_from_omega(w, length))(trajectory)
    curl_error = np.linalg.norm(np.asarray(curl - trajectory).reshape(steps + 1, -1), axis=1)
    scale = np.maximum(np.linalg.norm(np.asarray(trajectory).reshape(steps + 1, -1), axis=1), 1e-15)
    curl_relative = float(np.max(curl_error / scale))
    if not np.isfinite(curl_relative) or curl_relative > 1e-8:
        raise RuntimeError(
            "vorticity is not representable by the reconstructed real periodic velocity (check Nyquist modes)"
        )
    if any(not np.isfinite(np.asarray(q)).all() for q in (trajectory, u, v, div)):
        raise RuntimeError("Exponax returned non-finite fields")
    energy = 0.5 * jnp.mean(u * u + v * v, axis=(1, 2))
    enstrophy = 0.5 * jnp.mean(trajectory * trajectory, axis=(1, 2))
    axis = np.arange(n) * length / n
    power = -2 * viscosity * enstrophy
    if injection_mode is not None:
        forcing = injection_scale * jnp.sin(injection_mode * jnp.asarray(axis))[None, None, :]
        power = power + 2 * drag * energy + jnp.mean(u * forcing, axis=(1, 2))
    power = np.asarray(power)
    energy_budget = np.diff(np.asarray(energy)) - 0.5 * dt * (power[1:] + power[:-1])
    diag = {
        "energy": np.asarray(energy).tolist(),
        "enstrophy": np.asarray(enstrophy).tolist(),
        "divergence_rms_max": float(jnp.max(jnp.sqrt(jnp.mean(div * div, axis=(1, 2))))),
        "curl_relative_l2_max": curl_relative,
        "energy_balance_trapezoid_abs_max": float(np.max(np.abs(energy_budget))),
        "viscosity": float(viscosity),
        "dt": float(dt),
        "jax_version": jax.__version__,
        "injection_mode": injection_mode,
        "injection_scale": injection_scale if injection_mode is not None else None,
        "drag": drag if injection_mode is not None else 0.0,
    }
    return JAXGridResult(
        {"omega": trajectory, "u": u, "v": v},
        {"t": np.arange(steps + 1) * dt, "x": axis, "y": axis},
        diag,
        "exponax",
        "0.2.1",
        (
            "2D forced Kolmogorov flow, vorticity"
            if injection_mode is not None
            else "2D incompressible Navier-Stokes, vorticity"
        ),
        "periodic",
        {"omega": "1/s", "u": "m/s", "v": "m/s"},
    )


def phiflow_periodic_step(velocity, viscosity, dt):
    """Advance a native PhiFlow staggered periodic field with the JAX backend."""
    require_package("phi", "phiflow", "3.4.0")
    from phi import flow as p
    from phi.jax import JAX
    from phiml.backend import precision

    if not velocity.is_staggered or velocity.spatial_rank != 2:
        raise ValueError("PhiFlow bridge requires a 2D staggered velocity field")
    if velocity.boundary != p.extrapolation.PERIODIC:
        raise ValueError("only fully periodic boundaries are supported")
    with JAX, precision(64):
        velocity = p.advect.semi_lagrangian(velocity, velocity, dt)
        velocity = p.diffuse.explicit(velocity, viscosity, dt)
        velocity, pressure = p.fluid.make_incompressible(
            velocity, solve=p.Solve("CG", 1e-9, 1e-10, max_iterations=1000, rank_deficiency=1)
        )
    return velocity, pressure


def run_phiflow_periodic(
    initial_velocity,
    *,
    shape=(32, 32),
    lengths=(2 * np.pi, 2 * np.pi),
    viscosity=0.05,
    dt=0.01,
    steps=20,
):
    """Run caller-supplied PhiFlow initializer on periodic MAC grid.

    Export cell-centred velocity by explicit resampling. Native face
    divergences checked separately. Pressure is a projection correction
    potential and not exported as dimensional physical pressure.
    """
    require_package("phi", "phiflow", "3.4.0")
    import jax
    import jax.numpy as jnp
    from phi import flow as p
    from phi.jax import JAX
    from phiml.backend import precision

    if len(shape) != 2 or any(
        isinstance(n, bool) or int(n) != n or not 8 <= n <= 256 for n in shape
    ):
        raise ValueError("shape must contain two integers in [8,256]")
    if len(lengths) != 2:
        raise ValueError("lengths must contain two physical extents")
    nx, ny = map(int, shape)
    lx, ly = (_positive(x, "length") for x in lengths)
    nu, dt = _positive(viscosity, "viscosity"), _positive(dt, "dt")
    if (
        isinstance(steps, bool)
        or int(steps) != steps
        or not 1 <= steps <= 1000
        or (steps + 1) * nx * ny > 10_000_000
    ):
        raise ValueError("invalid PhiFlow trajectory extent")
    if nu * dt * ((nx / lx) ** 2 + (ny / ly) ** 2) > 0.5:
        raise ValueError("explicit diffusion timestep exceeds stability bound")
    jax.config.update("jax_enable_x64", True)
    steps = int(steps)
    states = []
    divergences = []
    energies = []
    with JAX, precision(64):
        velocity = p.StaggeredGrid(
            initial_velocity,
            p.extrapolation.PERIODIC,
            bounds=p.Box(x=(0, lx), y=(0, ly)),
            x=nx,
            y=ny,
        )
        for i in range(steps + 1):
            if i:
                velocity, _ = phiflow_periodic_step(velocity, nu, dt)
            native = velocity.at_centers().values.native("x,y,vector")
            div = p.field.divergence(velocity).values.native("x,y")
            if not isinstance(native, jax.Array) or not isinstance(div, jax.Array):
                raise RuntimeError("PhiFlow failed to use native JAX arrays")
            if native.shape != (nx, ny, 2) or not np.isfinite(np.asarray(native)).all():
                raise RuntimeError("invalid PhiFlow velocity field")
            rms = float(jnp.sqrt(jnp.mean(div * div)))
            if not np.isfinite(rms) or rms > 1e-6:
                raise RuntimeError(
                    "initial or advanced PhiFlow velocity is not discretely divergence-free"
                )
            states.append(native)
            divergences.append(rms)
            energies.append(float(0.5 * jnp.mean(jnp.sum(native * native, axis=-1))))
    path = jnp.stack(states)
    x = (np.arange(nx) + 0.5) * lx / nx
    y = (np.arange(ny) + 0.5) * ly / ny
    return JAXGridResult(
        {"u": path[..., 0], "v": path[..., 1]},
        {"t": np.arange(steps + 1) * dt, "x": x, "y": y},
        {
            "face_divergence_rms_max": max(divergences),
            "energy": energies,
            "viscosity": nu,
            "dt": dt,
            "jax_version": jax.__version__,
            "velocity_export": "cell_centres",
        },
        "phiflow",
        "3.4.0",
        "2D incompressible velocity advection/diffusion/projection",
        "periodic",
        {"u": "m/s", "v": "m/s"},
    )


def assemble_fluxfem_elasticity(mesh, *, young, poisson):
    """Assemble native FluxFEM isotropic small-strain 3D hex matrix and space."""
    ff = require_package("fluxfem", "fluxfem", "0.3.10")
    import fluxfem.helpers_wf as h

    young = _positive(young, "Young's modulus")
    poisson = float(poisson)
    if not np.isfinite(poisson) or not -1 < poisson < 0.5:
        raise ValueError("Poisson ratio must lie in (-1,0.5)")
    import jax

    jax.config.update("jax_enable_x64", True)
    space = ff.make_hex_space(mesh, dim=3, intorder=2)
    constitutive = ff.isotropic_3d_D(young, poisson)
    weak_form = ff.BilinearForm.volume(
        lambda u, v, D: h.ddot(v.sym_grad, h.matmul_std(D, u.sym_grad)) * h.dOmega()
    )
    matrix = ff.assemble_bilinear_form(
        ff.BilinearSpaces(test=ff.NamedSpace("V", space), trial=ff.NamedSpace("U", space)),
        weak_form,
        constitutive,
    )
    return space, matrix, constitutive


@dataclass(frozen=True)
class FluxFEMResult:
    """Native displacement, element topology and quadrature stress for a tensile coupon."""

    coords: np.ndarray
    cells: np.ndarray
    displacement: Any
    stress_voigt: Any
    diagnostics: dict[str, Any]

    def to_physical_sample(self):
        """Export nodal fields on verified tensor grid; quadrature stress remains separate."""
        axes = {name: np.unique(self.coords[:, i]) for i, name in enumerate("xyz")}
        indices = tuple(
            np.searchsorted(axis, self.coords[:, i]) for i, axis in enumerate(axes.values())
        )
        shape = tuple(len(a) for a in axes.values())
        perm = np.ravel_multi_index(indices, shape)
        if len(np.unique(perm)) != np.prod(shape) or len(perm) != np.prod(shape):
            raise ValueError("only complete structured coupon grids are exportable")
        u = np.asarray(self.displacement)
        ordered = np.empty_like(u)
        ordered[perm] = u
        field = ordered.reshape((*shape, 3))
        report = JAXGridResult(
            {f"u_{axis}": field[..., i] for i, axis in enumerate("xyz")},
            axes,
            self.diagnostics,
            "fluxfem",
            "0.3.10",
            "3D isotropic small-strain static elasticity",
            "normal displacement zero on x/y/z minimum faces; axial traction on x maximum face",
            {f"u_{axis}": "m" for axis in "xyz"},
        ).to_physical_sample()
        report.extras.update(
            {
                "mesh_connectivity": self.cells,
                "mesh_nodes": self.coords,
                "stress_voigt_quadrature": np.asarray(self.stress_voigt),
                "stress_components": ("xx", "yy", "zz", "xy", "yz", "zx"),
                "stress_unit": "Pa",
            }
        )
        return report


def run_fluxfem_tension(
    *, elements=(4, 2, 2), lengths=(1.0, 0.2, 0.2), young=1000.0, poisson=0.3, traction=1.0
):
    """Actual FluxFEM HEX8 linear elastic tensile coupon, small deformation.

    Normal displacement only is constrained on three minimum faces, and
    positive axial traction on opposite x face. Sparse direct host solve;
    assembly and quadrature use JAX, not an end-to-end gradient claim.
    """
    ff = require_package("fluxfem", "fluxfem", "0.3.10")
    import jax
    import jax.numpy as jnp
    from fluxfem.physics.elasticity.materials import evaluate_j2_quadrature_strain

    if (
        len(elements) != 3
        or any(isinstance(n, bool) or int(n) != n or n < 1 for n in elements)
        or np.prod(elements) > 1000
    ):
        raise ValueError("invalid structured HEX8 mesh extent")
    if len(lengths) != 3:
        raise ValueError("expected three dimensions")
    lx, ly, lz = (_positive(x, "length") for x in lengths)
    young = _positive(young, "Young's modulus")
    traction = _positive(traction, "traction")
    if traction / young > 0.01:
        raise ValueError("coupon scope requires small axial strain (traction/E <= 0.01)")
    jax.config.update("jax_enable_x64", True)
    nx, ny, nz = map(int, elements)
    mesh = ff.StructuredHexBox(nx, ny, nz, lx, ly, lz).build()
    space, matrix, D = assemble_fluxfem_elasticity(mesh, young=young, poisson=poisson)
    coords = np.asarray(mesh.coords)
    facets = mesh.boundary_facets_where(
        lambda pts: np.allclose(pts[:, 0], lx, rtol=0, atol=1e-10 * lx)
    )
    surface = ff.make_surface_from_facets(coords, np.asarray(facets))
    import fluxfem.helpers_wf as h

    loads = surface.assemble_linear_form_on_space(
        space,
        ff.LinearForm.surface(lambda v, p: (v | p) * h.ds()),
        params=np.array([traction, 0.0, 0.0]),
    )
    lengths = (lx, ly, lz)
    dofs = np.sort(
        np.concatenate(
            [
                3 * np.where(np.isclose(coords[:, i], 0, rtol=0, atol=1e-10 * lengths[i]))[0] + i
                for i in range(3)
            ]
        )
    )
    displacement, info = ff.LinearSolver(method="spsolve").solve(
        matrix,
        loads,
        dirichlet=ff.DirichletBC(dofs, np.zeros(len(dofs))),
        dirichlet_mode="condense",
    )
    u = displacement.reshape(-1, 3)
    strain = evaluate_j2_quadrature_strain(space, displacement)
    stress = jnp.einsum("ij,...j->...i", D, strain)
    residual = np.asarray(matrix.matvec(displacement) - loads)
    free = np.setdiff1d(np.arange(residual.size), dofs)
    scale = float(np.linalg.norm(np.asarray(loads)))
    load_sum = np.asarray(loads).reshape(-1, 3).sum(axis=0)
    reaction_sum = residual.reshape(-1, 3).sum(axis=0)
    expected = traction * ly * lz
    err = float(np.linalg.norm(residual[free]) / scale)
    balance = float(np.linalg.norm(load_sum + reaction_sum) / expected)
    if (
        not info.get("converged", False)
        or not np.isfinite(np.asarray(u)).all()
        or not np.isfinite(np.asarray(stress)).all()
        or not np.isfinite(err + balance)
        or err > 1e-8
        or balance > 1e-8
        or abs(load_sum[0] - expected) / expected > 1e-8
    ):
        raise RuntimeError(
            f"FluxFEM solution or force balance failed: residual={err}, balance={balance}, info={info}"
        )
    diag = {
        "free_dof_relative_residual": err,
        "relative_force_balance": balance,
        "applied_force": load_sum.tolist(),
        "reaction_force": reaction_sum.tolist(),
        "elements": list(elements),
        "young": young,
        "poisson": poisson,
        "traction": traction,
        "jax_version": jax.__version__,
        "solver": "FluxFEM spsolve (host direct)",
    }
    return FluxFEMResult(coords, np.asarray(mesh.conn), u, stress, diag)
