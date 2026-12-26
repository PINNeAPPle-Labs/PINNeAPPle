"""Native radial finite-volume reference for fully-developed laminar pipe flow.

Dimensionless, steady, incompressible Newtonian liquid in a straight circular
pipe with stationary no-slip wall. The radial momentum balance is integrated
over annular cells; axial velocity and pressure gradient are unknown, with
independently prescribed bulk velocity. No empirical friction correlation,
external solver, or fitted measurement enters the solve.

Scope: Re_D in (0, 1800), fully-developed flow only. Not entrance flow,
transition/turbulence, absolute SI pressure, compressible flow, or general 3D CFD.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class LaminarPipeResult:
    radius_over_diameter: np.ndarray
    axial_velocity_over_bulk: np.ndarray
    pressure_gradient_dimensionless: float
    darcy_friction_factor: float
    bulk_velocity_dimensionless: float
    relative_momentum_residual: float
    relative_wall_force_balance: float
    relative_work_balance: float


def solve_laminar_pipe(reynolds: float, cells: int = 32) -> LaminarPipeResult:
    """Solve using diameter, mean velocity and liquid density as reference scales.

    The axial pressure-gradient magnitude is scaled by rho U_bulk^2 / D.
    The Darcy friction factor is twice this computed dimensionless gradient.
    Reynolds is a prescribed independent experimental or design input.
    """
    if not np.isfinite(reynolds) or not 0 < reynolds < 1800:
        raise ValueError("Fully-developed laminar scope requires 0 < Re_D < 1800")
    if type(cells) is not int or not 4 <= cells <= 4096:
        raise ValueError("Four to 4096 annular control volumes required")
    viscosity = 1.0 / float(reynolds)
    faces = np.linspace(0, 0.5, cells + 1)
    radius = 0.5 * (faces[:-1] + faces[1:])
    dr = faces[1] - faces[0]
    volume = np.pi * np.diff(faces**2)
    conductance = viscosity * 2 * np.pi * faces[1:-1] / dr
    wall = viscosity * 2 * np.pi * faces[-1] / (0.5 * dr)
    diag = np.zeros(cells)
    diag[:-1] += conductance
    diag[1:] += conductance
    diag[-1] += wall
    band = np.zeros((3, cells))
    band[0, 1:] = -conductance
    band[1] = diag
    band[2, :-1] = -conductance

    # Solve linear viscous momentum with unit pressure gradient. Enforce
    # independent mean-flow constraint using Stokes linearity, not 64/Re.
    unit_velocity = solve_banded((1, 1), band, volume)
    gradient = float(volume.sum() / (volume @ unit_velocity))
    u = unit_velocity * gradient
    rhs = gradient * volume
    kv = diag * u
    kv[:-1] -= conductance * u[1:]
    kv[1:] -= conductance * u[:-1]
    residual = float(np.linalg.norm(kv - rhs) / np.linalg.norm(rhs))
    force = float(wall * u[-1])
    expected = float(rhs.sum())
    wall_error = abs(force - expected) / expected
    dissipation = float(conductance @ np.diff(u)**2 + wall * u[-1]**2)
    work = float(rhs @ u)
    energy_error = abs(dissipation - work) / work
    bulk = float(volume @ u / volume.sum())
    vals = (gradient, residual, wall_error, energy_error, bulk)
    if (
        not np.isfinite(vals).all()
        or not np.isfinite(u).all()
        or not np.all(u > 0)
        or gradient <= 0
        or max(residual, wall_error, energy_error, abs(bulk - 1)) > 1e-6
    ):
        raise RuntimeError("Invalid annular finite-volume momentum/balance solution")
    return LaminarPipeResult(
        radius, u, gradient, 2 * gradient, bulk, residual, wall_error, energy_error
    )
