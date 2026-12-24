"""Civil reservoir 2D plane-strain coupled linear Biot finite elements.

Conforming P1 triangles for displacement and pressure, consistent storage and
backward Euler diffusion. Finite positive storage and finite permeability only;
no incompressible/undrained inf-sup claim, plasticity, fractures, faults, gravity,
large strain, full 3D basin, field history matching or qualification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import splu, spsolve

SCOPE = (
    "Actual 2D plane-strain small-strain linear Biot poroelasticity using conforming triangular P1/P1 "
    "finite elements with positive compressible storage, heterogeneous layered elastic and Darcy coefficients, "
    "backward Euler coupling. Side rollers, fixed vertical base, top compressive traction, localized top "
    "pressure control and other boundaries sealed. No incompressible limit, plastic yielding, fracture/fault "
    "slip, gravity, multiphase, 3D basin or field qualification."
)


@dataclass(frozen=True)
class Biot2DConfig:
    length_m: float = 40.0
    height_m: float = 20.0
    thickness_m: float = 5.0
    nx: int = 24
    nz: int = 12
    young_modulus_pa: float = 5e9
    poisson_ratio: float = 0.27
    biot_alpha: float = 0.78
    storage_pa_inv: float = 2.2e-10
    permeability_m2: float = 2e-15
    viscosity_pa_s: float = 0.001
    layer_stiffness_ratio: float = 1.6
    layer_permeability_ratio: float = 3.0
    lateral_heterogeneity: float = 0.12
    drain_fraction: float = 0.5
    initial_pressure_pa: float = 12e6
    depletion_pa: float = 3e6
    load_increment_pa: float = 0.5e6
    recovery_fraction: float = 0.12
    ramp_s: float = 15000.0
    hold_s: float = 40000.0
    recovery_s: float = 25000.0
    steps_per_stage: int = 50

    def __post_init__(self):
        a = np.asarray(list(self.__dict__.values()), float)
        if (
            not np.isfinite(a).all()
            or min(a) < 0
            or any(type(x) is not int for x in (self.nx, self.nz, self.steps_per_stage))
        ):
            raise ValueError("invalid Biot configuration")
        if not (
            8 <= self.nx <= 80
            and 4 <= self.nz <= 60
            and self.nz % 2 == 0
            and 4 <= self.steps_per_stage <= 300
            and min(
                self.length_m,
                self.height_m,
                self.thickness_m,
                self.young_modulus_pa,
                self.storage_pa_inv,
                self.permeability_m2,
                self.viscosity_pa_s,
                self.initial_pressure_pa,
                self.ramp_s,
                self.hold_s,
                self.recovery_s,
            )
            > 0
            and 0.15 <= self.poisson_ratio <= 0.35
            and 0.5 <= self.biot_alpha <= 1
            and self.storage_pa_inv >= 5e-11
            and 0.5 <= self.layer_stiffness_ratio <= 4
            and 0.2 <= self.layer_permeability_ratio <= 8
            and 0 <= self.lateral_heterogeneity <= 0.3
            and 0.25 <= self.drain_fraction <= 1
            and 0 < self.depletion_pa < 0.65 * self.initial_pressure_pa
            and 0 <= self.recovery_fraction <= 0.5
        ):
            raise ValueError("outside bounded positive-storage plane-strain Biot domain")


def grid(c):
    x, z = np.meshgrid(
        np.linspace(0, c.length_m, c.nx + 1), np.linspace(0, c.height_m, c.nz + 1), indexing="ij"
    )
    nodes = np.column_stack([x.ravel(), z.ravel()])
    ids = np.arange(len(nodes)).reshape(c.nx + 1, c.nz + 1)
    tri = []
    for i in range(c.nx):
        for j in range(c.nz):
            a, b, d, e = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            tri.extend([(a, b, e), (a, e, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, e, d)])
    return nodes, np.asarray(tri), ids


def material(c, centres):
    layer = centres[:, 1] >= c.height_m / 2
    h = 1 + c.lateral_heterogeneity * np.sin(2 * np.pi * centres[:, 0] / c.length_m) * np.cos(
        np.pi * centres[:, 1] / c.height_m
    )
    E = c.young_modulus_pa * np.where(layer, c.layer_stiffness_ratio, 1.0) * h
    k = c.permeability_m2 * np.where(layer, c.layer_permeability_ratio, 1.0) / h
    S = np.full(len(centres), c.storage_pa_inv)
    alpha = np.full(len(centres), c.biot_alpha)
    G = E / (2 * (1 + c.poisson_ratio))
    lam = E * c.poisson_ratio / ((1 + c.poisson_ratio) * (1 - 2 * c.poisson_ratio))
    D = np.zeros((len(E), 3, 3))
    D[:, 0, 0] = D[:, 1, 1] = lam + 2 * G
    D[:, 0, 1] = D[:, 1, 0] = lam
    D[:, 2, 2] = G
    return E, k, S, alpha, D


@dataclass(frozen=True)
class FEMSystem:
    nodes: np.ndarray
    triangles: np.ndarray
    ids: np.ndarray
    area_m2: np.ndarray
    gradients: np.ndarray
    strain_matrix: np.ndarray
    strain_dofs: np.ndarray
    elastic_matrix: object
    coupling_matrix: object
    storage_matrix: object
    flow_matrix: object
    displacement_fixed: np.ndarray
    pressure_fixed: np.ndarray
    top_load_unit: np.ndarray
    D: np.ndarray
    alpha: np.ndarray
    storage: np.ndarray
    permeability: np.ndarray


def assemble(c):
    nodes, tri, ids = grid(c)
    xyz = nodes[tri]
    # Gradient of linear basis via exact triangle affine inverse.
    affine = np.concatenate([np.ones((len(tri), 3, 1)), xyz], axis=2)
    det = np.linalg.det(affine)
    if np.any(det <= 0):
        raise ValueError("invalid triangle orientation")
    area = det / 2
    grad = np.linalg.inv(affine)[:, 1:, :].transpose(0, 2, 1)
    _, k, S, alpha, D = material(c, xyz.mean(1))
    B = np.zeros((len(tri), 3, 6))
    B[:, 0, 0::2] = grad[:, :, 0]
    B[:, 1, 1::2] = grad[:, :, 1]
    B[:, 2, 0::2] = grad[:, :, 1]
    B[:, 2, 1::2] = grad[:, :, 0]
    udofs = (2 * tri[:, :, None] + np.arange(2)).reshape(len(tri), 6)
    vol = area * c.thickness_m

    def sparse(a, rows, cols, shape):
        rr = np.broadcast_to(rows[:, :, None], a.shape)
        cc = np.broadcast_to(cols[:, None, :], a.shape)
        return coo_matrix((a.ravel(), (rr.ravel(), cc.ravel())), shape=shape).tocsc()

    n = len(nodes)
    K = sparse(
        np.einsum("eai,eab,ebj->eij", B, D, B) * vol[:, None, None], udofs, udofs, (2 * n, 2 * n)
    )
    div = B[:, 0] + B[:, 1]
    coupling = np.broadcast_to((alpha * vol / 3)[:, None, None] * div[:, None, :], (len(tri), 3, 6))
    Q = sparse(coupling, tri, udofs, (n, 2 * n))
    C = sparse(
        (S * vol / 12)[:, None, None] * (np.ones((1, 3, 3)) + np.eye(3)[None]), tri, tri, (n, n)
    )
    H = sparse(
        np.einsum("eia,eja->eij", grad, grad) * (vol * k / c.viscosity_pa_s)[:, None, None],
        tri,
        tri,
        (n, n),
    )
    fixed = np.unique(np.r_[2 * ids[0], 2 * ids[-1], 2 * ids[:, 0] + 1])
    top = ids[:, -1]
    px = nodes[top, 0]
    drain = top[abs(px - c.length_m / 2) <= c.drain_fraction * c.length_m / 2 + 1e-10]
    if len(drain) < 2:
        raise ValueError("unresolved drained pressure patch")
    f = np.zeros(2 * n)
    edge = c.thickness_m * c.length_m / c.nx
    for a, b in zip(top[:-1], top[1:], strict=True):
        f[2 * a + 1] -= edge / 2
        f[2 * b + 1] -= edge / 2
    return FEMSystem(
        nodes, tri, ids, area, grad, B, udofs, K, Q, C, H, fixed, drain, f, D, alpha, S, k
    )


def schedule(c):
    n = c.steps_per_stage
    t = np.r_[
        np.linspace(0, c.ramp_s, n + 1),
        c.ramp_s + np.linspace(0, c.hold_s, n + 1)[1:],
        c.ramp_s + c.hold_s + np.linspace(0, c.recovery_s, n + 1)[1:],
    ]
    p = np.r_[
        np.linspace(0, -c.depletion_pa, n + 1),
        np.full(n, -c.depletion_pa),
        np.linspace(-c.depletion_pa, c.recovery_fraction * c.depletion_pa, n + 1)[1:],
    ]
    load = np.r_[np.linspace(0, c.load_increment_pa, n + 1), np.full(2 * n, c.load_increment_pa)]
    return t, p, load


@dataclass(frozen=True)
class Biot2DResult:
    time_s: np.ndarray
    drain_pressure_increment_pa: np.ndarray
    load_increment_pa: np.ndarray
    pressure_increment_pa: np.ndarray
    displacement_m: np.ndarray
    strain: np.ndarray
    effective_stress_pa: np.ndarray
    total_stress_pa: np.ndarray
    fluid_content: np.ndarray
    darcy_flux_m_s: np.ndarray
    mechanical_reaction_n: np.ndarray
    fluid_reaction_m3: np.ndarray

    def diagnostics(self, c, sys):
        vol = sys.area_m2 * c.thickness_m
        fluid = self.fluid_content @ vol
        boundary = self.fluid_reaction_m3[1:].sum(1)
        balance = fluid[1:] - fluid[0] - np.cumsum(boundary)
        scale = max(float(np.max(abs(fluid))), float(np.sum(abs(boundary))), 1e-12)
        f = self.mechanical_reaction_n.reshape(len(self.time_s), -1, 2)
        imposed = self.load_increment_pa[:, None, None] * sys.top_load_unit.reshape(1, -1, 2)
        total = f + imposed
        force = np.linalg.norm(total.sum(1), axis=1)
        moment = (
            sys.nodes[None, :, 0] * total[:, :, 1] - sys.nodes[None, :, 1] * total[:, :, 0]
        ).sum(1)
        fscale = max(
            float(np.max(abs(self.load_increment_pa))) * c.length_m * c.thickness_m,
            float(np.max(np.linalg.norm(f, axis=2).sum(1))),
            1.0,
        )
        top = self.displacement_m[:, sys.ids[:, -1], 1]
        return {
            "fluid_balance_relative": float(np.max(abs(balance)) / scale),
            "force_balance_relative": float(np.max(force) / fscale),
            "moment_balance_relative": float(
                np.max(abs(moment)) / (fscale * max(c.length_m, c.height_m))
            ),
            "peak_settlement_m": float(np.max(-top)),
            "final_mean_settlement_m": float(np.mean(-top[-1])),
            "peak_abs_strain": float(np.max(abs(self.strain))),
            "peak_abs_horizontal_displacement_m": float(np.max(abs(self.displacement_m[:, :, 0]))),
            "net_boundary_outflow_m3": float(-boundary.sum()),
            "max_abs_horizontal_darcy_m_s": float(np.max(abs(self.darcy_flux_m_s[:, :, 0]))),
        }


def solve_history(c, sys, t, pb, L, initial_p=None, initial_u=None):
    n = len(sys.nodes)
    K = sys.elastic_matrix
    Q = sys.coupling_matrix
    C = sys.storage_matrix
    H = sys.flow_matrix
    uf = np.setdiff1d(np.arange(2 * n), sys.displacement_fixed)
    pf = np.setdiff1d(np.arange(n), sys.pressure_fixed)
    pd = sys.pressure_fixed
    p = np.zeros(n) if initial_p is None else np.asarray(initial_p, float).copy()
    u = np.zeros(2 * n) if initial_u is None else np.asarray(initial_u, float).copy()
    ps = [p.copy()]
    us = [u.reshape(n, 2).copy()]
    strain = []
    eff = []
    total = []
    fluid = []
    flux = []
    mr = []
    fr = [np.zeros(n)]
    cache = {}
    # Dimensionless unknowns and separate mechanical/fluid row units.
    # Unscaled SI saddle block mixes N/m, m² and m³/Pa across >18 orders.
    # Scaling changes conditioning only; dimensional residuals are still checked.
    pressure_scale = c.depletion_pa
    displacement_scale = c.height_m * pressure_scale / c.young_modulus_pa
    force_scale = pressure_scale * c.thickness_m * c.height_m / c.nz
    mass_scale = (
        c.storage_pa_inv * pressure_scale * c.length_m * c.height_m * c.thickness_m / (c.nx * c.nz)
    )

    def store():
        e = np.einsum("eij,ej->ei", sys.strain_matrix, u[sys.strain_dofs])
        pavg = p[sys.triangles].mean(1)
        stress = np.einsum("eij,ej->ei", sys.D, e)
        s = stress.copy()
        s[:, :2] -= (sys.alpha * pavg)[:, None]
        strain.append(e)
        eff.append(stress)
        total.append(s)
        fluid.append(sys.storage * pavg + sys.alpha * (e[:, 0] + e[:, 1]))
        flux.append(
            -sys.permeability[:, None]
            / c.viscosity_pa_s
            * np.einsum("eij,ei->ej", sys.gradients, p[sys.triangles])
        )
        mr.append(K @ u - Q.T @ p - L[len(strain) - 1] * sys.top_load_unit)

    store()
    for i, dt in enumerate(np.diff(t), 1):
        # Time stages share a factored coupled sparse system; do not approximate
        # physical dt in either matrix or right-hand side.
        key = float(dt)
        A = C + dt * H
        if key not in cache:
            block = bmat(
                [
                    [
                        K[uf][:, uf] * (displacement_scale / force_scale),
                        -Q.T[uf][:, pf] * (pressure_scale / force_scale),
                    ],
                    [
                        Q[pf][:, uf] * (displacement_scale / mass_scale),
                        A[pf][:, pf] * (pressure_scale / mass_scale),
                    ],
                ],
                format="csc",
            )
            cache[key] = (splu(block), block)
        rhs = np.r_[
            L[i] * sys.top_load_unit[uf] + Q.T[uf][:, pd] @ np.full(len(pd), pb[i]),
            (C @ p + Q @ u)[pf] - A[pf][:, pd] @ np.full(len(pd), pb[i]),
        ]
        rhs[: len(uf)] /= force_scale
        rhs[len(uf) :] /= mass_scale
        factor, block = cache[key]
        v = factor.solve(rhs)
        # One residual correction in balanced units, no changed physics.
        v += factor.solve(rhs - block @ v)
        oldp = p.copy()
        oldu = u.copy()
        p = np.empty(n)
        p[pd] = pb[i]
        p[pf] = pressure_scale * v[len(uf) :]
        u = np.zeros(2 * n)
        u[uf] = displacement_scale * v[: len(uf)]
        fr.append(C @ (p - oldp) + Q @ (u - oldu) + dt * (H @ p))
        ps.append(p.copy())
        us.append(u.reshape(n, 2).copy())
        store()
    result = Biot2DResult(
        np.asarray(t),
        np.asarray(pb),
        np.asarray(L),
        *(np.asarray(x) for x in (ps, us, strain, eff, total, fluid, flux, mr, fr)),
    )
    if (
        not all(np.isfinite(v).all() for v in result.__dict__.values())
        or np.max(abs(result.strain)) > 0.025
        or np.min(c.initial_pressure_pa + result.pressure_increment_pa) <= 0
    ):
        raise ValueError("outside native small-strain positive-pressure domain")
    d = result.diagnostics(c, sys)
    dimensional_scale = max(
        float(np.max(abs(result.fluid_content @ (sys.area_m2 * c.thickness_m)))),
        float(np.sum(abs(result.fluid_reaction_m3[1:].sum(1)))),
        1e-12,
    )
    free_fluid_residual = float(np.max(abs(result.fluid_reaction_m3[1:, pf])) / dimensional_scale)
    if (
        max(
            d["fluid_balance_relative"],
            d["force_balance_relative"],
            d["moment_balance_relative"],
            free_fluid_residual,
        )
        > 1e-8
    ):
        raise ValueError("native Biot force/fluid balance failed")
    return result


def solve_biot2d(c):
    sys = assemble(c)
    return solve_history(c, sys, *schedule(c)), sys


def terzaghi_reference(c, dimensionless_time=0.2):
    """Independent homogeneous full-width drained top, impermeable base step load."""
    from dataclasses import replace

    c = replace(
        c,
        layer_stiffness_ratio=1.0,
        layer_permeability_ratio=1.0,
        lateral_heterogeneity=0.0,
        drain_fraction=1.0,
    )
    sys = assemble(c)
    E = c.young_modulus_pa
    nu = c.poisson_ratio
    M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    storage = c.storage_pa_inv + c.biot_alpha**2 / M
    cv = c.permeability_m2 / (c.viscosity_pa_s * storage)
    applied = c.load_increment_pa
    p0 = c.biot_alpha * applied / (M * c.storage_pa_inv + c.biot_alpha**2)
    initial_p = np.full(len(sys.nodes), p0)
    uf = np.setdiff1d(np.arange(2 * len(sys.nodes)), sys.displacement_fixed)
    initial_u = np.zeros(2 * len(sys.nodes))
    initial_u[uf] = spsolve(
        sys.elastic_matrix[uf][:, uf],
        (applied * sys.top_load_unit + sys.coupling_matrix.T @ initial_p)[uf],
    )
    t = np.linspace(0, dimensionless_time * c.height_m**2 / cv, 101)
    r = solve_history(c, sys, t, np.zeros_like(t), np.full_like(t, applied), initial_p, initial_u)
    mode = np.arange(100)
    a = (mode + 0.5) * np.pi
    mean_exact = float(np.sum(2 / a**2 * np.exp(-a * a * dimensionless_time))) * p0
    pavg = r.pressure_increment_pa[-1, sys.triangles].mean(1)
    mean_native = float(pavg @ sys.area_m2 / sys.area_m2.sum())
    sett_exact = c.height_m * (applied - c.biot_alpha * mean_exact) / M
    sett_native = float(-r.displacement_m[-1, sys.ids[:, -1], 1].mean())
    return (
        {
            "p0_pa": p0,
            "cv_m2_s": cv,
            "time_s": float(t[-1]),
            "mean_pressure_native_pa": mean_native,
            "mean_pressure_exact_pa": mean_exact,
            "pressure_error": abs(mean_native - mean_exact) / abs(mean_exact),
            "settlement_native_m": sett_native,
            "settlement_exact_m": sett_exact,
            "settlement_error": abs(sett_native - sett_exact) / abs(sett_exact),
        },
        r,
        sys,
    )
