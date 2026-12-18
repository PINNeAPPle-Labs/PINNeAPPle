"""Structural field checks for homogeneous isotropic linear tetrahedral cases.

This is a small independent physics audit, not a certificate of fitness for
service. The stress field is nodal and its P1 cell average enters the weak
equilibrium check; gradients of the displacement are constant per tetrahedron.
"""
from __future__ import annotations

import numpy as np


def _tensor(stress):
    a, b, c, xy, yz, xz = stress.T
    return np.stack((a, xy, xz, xy, b, yz, xz, yz, c), axis=1).reshape(-1, 3, 3)


def _ratio(a, b):
    denom = np.linalg.norm(b)
    numer = np.linalg.norm(a - b)
    return float(numer / denom) if denom else (0.0 if numer == 0 else float("inf"))


def measure_static(case, result, *, reference=None):
    """Measure BC, equilibrium, constitutive and optional reference errors.

    Thresholds and evidence records belong to VeriPhysics, not the physics layer.
    """
    case.check_result(result)
    if reference is not None:
        case.check_result(reference)
    mesh = case.simplex
    grad = mesh.cell_gradient(result.displacement)
    strain = (grad + grad.transpose(0, 2, 1)) / 2
    mu = case.young / (2 * (1 + case.poisson))
    lam = case.young * case.poisson / ((1 + case.poisson) * (1 - 2 * case.poisson))
    law = 2 * mu * strain + lam * np.trace(strain, axis1=1, axis2=2)[:, None, None] * np.eye(3)
    sigma = _tensor(result.stress)[mesh.cells].mean(axis=1)
    internal = np.zeros_like(case.forces)
    fe = np.einsum("mij,mkj,m->mki", sigma, mesh.grad_lambda, mesh.cell_volumes)
    for k in range(4):
        np.add.at(internal, mesh.cells[:, k], fe[:, k])
    residual = internal - case.forces
    free = ~case.fixed
    scale = max(np.linalg.norm(internal), np.linalg.norm(case.forces))
    free_error = np.linalg.norm(residual[free])
    eq = float(free_error / scale) if scale else (0.0 if free_error == 0 else float("inf"))
    bc = float(np.max(np.abs(result.displacement[case.fixed] - case.prescribed[case.fixed]))) if case.fixed.any() else None
    w = np.sqrt(mesh.cell_volumes)[:, None, None]
    return {
        "prescribed_displacement_m": bc,
        "free_dof_equilibrium_relative": eq if free.any() else None,
        "constitutive_relative": _ratio(w * sigma, w * law),
        "displacement_relative_l2": None if reference is None else _ratio(result.displacement, reference.displacement),
        "stress_relative_l2": None if reference is None else _ratio(result.stress, reference.stress),
    }
