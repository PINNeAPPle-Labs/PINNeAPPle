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


def validate_static(case, result, *, bc_atol_m, equilibrium_rtol, constitutive_rtol,
                    reference=None, displacement_rtol=None, stress_rtol=None):
    """Explicit thresholds; a missing reference is REVIEW, never a pass.

    Nodal force balance on free DOFs, constitutive consistency of cell-mean
    predicted stress vs displacement gradient, and independent field accuracy.
    No extrapolation or model applicability certification is implied.
    """
    case.check_result(result)
    thresholds = [bc_atol_m, equilibrium_rtol, constitutive_rtol]
    if reference is not None:
        case.check_result(reference)
        thresholds += [displacement_rtol, stress_rtol]
    if any(v is None or not np.isfinite(v) or v < 0 for v in thresholds):
        raise ValueError("all applicable acceptance tolerances must be explicit, finite and nonnegative")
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
    checks = {}

    def add(name, value, limit):
        checks[name] = {"value": value, "limit": limit,
                        "status": "NOT_RUN" if value is None else
                        ("PASS" if np.isfinite(value) and value <= limit else "FAIL")}

    add("prescribed_displacement_m", bc, bc_atol_m)
    add("free_dof_equilibrium_relative", eq if free.any() else None, equilibrium_rtol)
    add("constitutive_relative", _ratio(w * sigma, w * law), constitutive_rtol)
    add("displacement_relative_l2", None if reference is None else
        _ratio(result.displacement, reference.displacement), displacement_rtol)
    add("stress_relative_l2", None if reference is None else
        _ratio(result.stress, reference.stress), stress_rtol)
    statuses = {c["status"] for c in checks.values()}
    decision = "FAIL" if "FAIL" in statuses else ("REVIEW" if "NOT_RUN" in statuses else "CHECKS_PASSED")
    return {"decision": decision, "checks": checks,
            "applicability": "NOT_ASSESSED", "certified": False}
