"""Civil electric heat-treatment chamber: 3D solid transient shell and sample.

No combustion, burners or flow. Conservative conduction in refractory,
insulation, casing, front door and separate sample. Prescribed electric
power into a zero-capacitance diffuse exchange node (not ray/view factors).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized

SB = 5.670374419e-8
LIMITATIONS = (
    "Civil electric heat-treatment chamber solid thermal reference: rectangular multicompartment shell, "
    "distinct front door, sample, prescribed electrical power into ideal diffuse radiant exchange node. "
    "No combustion, gas CFD, actual view factors, door opening, support conduction, phase transformation, "
    "degradation, design optimization or industrial calibration."
)
# k W/(m K), volumetric heat capacity J/(m³ K), surface emittance (illustrative)
PROPS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.5, 2.0e6, 0.8],
        [0.12, 2.5e5, 0.8],
        [42.0, 3.8e6, 0.75],
        [1.0, 1.5e6, 0.75],
        [0.22, 4e5, 0.75],
        [28.0, 4.5e6, 0.65],
    ]
)


@dataclass(frozen=True)
class FurnaceConfig:
    cavity_length_m: float = 1.2
    cavity_width_m: float = 0.85
    cavity_height_m: float = 0.75
    refractory_m: float = 0.075
    insulation_m: float = 0.10
    casing_m: float = 0.012
    sample_fraction: float = 0.36
    ambient_k: float = 295.0
    power_w: float = 3500.0
    duration_s: float = 7200.0
    heat_fraction: float = 0.60
    outer_h_w_m2k: float = 8.0
    outer_emissivity: float = 0.75
    n: int = 1
    n_steps: int = 120

    def validate(self):
        v = [
            self.cavity_length_m,
            self.cavity_width_m,
            self.cavity_height_m,
            self.refractory_m,
            self.insulation_m,
            self.casing_m,
            self.sample_fraction,
            self.ambient_k,
            self.power_w,
            self.duration_s,
            self.heat_fraction,
            self.outer_h_w_m2k,
            self.outer_emissivity,
        ]
        if (
            not np.all(np.isfinite(v))
            or min(v[:8] + [self.duration_s]) <= 0
            or not 0.2 <= self.sample_fraction <= 0.5
            or self.power_w < 0
            or self.power_w > 10000
            or not 0.25 <= self.heat_fraction <= 0.75
            or self.outer_h_w_m2k < 0
            or not 0 <= self.outer_emissivity <= 1
            or not isinstance(self.n, int)
            or not 1 <= self.n <= 4
            or not isinstance(self.n_steps, int)
            or not 20 <= self.n_steps <= 2000
            or self.n_steps % 4
        ):
            raise ValueError("Unsupported civil electric chamber reference parameters")


def build_mesh(c):
    c.validate()
    L = (c.cavity_length_m, c.cavity_width_m, c.cavity_height_m)
    t = (c.casing_m, c.insulation_m, c.refractory_m)
    w = sum(t)
    a = c.sample_fraction
    axes = []
    for ell in L:
        b = np.array(
            [
                0,
                t[0],
                t[0] + t[1],
                w,
                w + ell * (1 - a) / 2,
                w + ell * (1 + a) / 2,
                w + ell,
                w + ell + t[2],
                w + ell + t[2] + t[1],
                2 * w + ell,
            ]
        )
        axes.append(
            np.concatenate(
                [
                    np.linspace(lo, hi, c.n, endpoint=False)
                    for lo, hi in zip(b[:-1], b[1:], strict=True)
                ]
                + [b[-1:]]
            )
        )
    q = np.stack(np.meshgrid(*[(v[:-1] + v[1:]) / 2 for v in axes], indexing="ij"), axis=-1)
    seg = np.indices(q.shape[:3]) // c.n
    rank = np.array([3, 2, 1, 0, 0, 0, 1, 2, 3])
    region = np.max(rank[seg], axis=0)
    load = np.all(seg == 4, axis=0)
    region[load] = 6
    door = (seg[0] < 3) & (seg[1] >= 3) & (seg[1] <= 5) & (seg[2] >= 3) & (seg[2] <= 5)
    region[door & (region == 1)] = 4
    region[door & (region == 2)] = 5
    return axes, q, region


def assemble_grid(axes, region, props=PROPS):
    """Actual orthogonal active solid grid; signed face area/distance."""
    shape = region.shape
    centers = np.stack(np.meshgrid(*[(a[:-1] + a[1:]) / 2 for a in axes], indexing="ij"), axis=-1)
    widths = np.stack(np.meshgrid(*[np.diff(a) for a in axes], indexing="ij"), axis=-1)
    active = region > 0
    ids = np.full(shape, -1, int)
    ids[active] = np.arange(active.sum())
    vol = np.prod(widths, axis=-1)[active]
    k = props[region, 0]
    capacity = props[region[active], 1] * vol
    ii = []
    jj = []
    gg = []
    inner = []
    outer = []
    for axis in range(3):
        for side in (-1, 1):
            offset = np.roll(ids, -side, axis=axis)
            outside = np.zeros(shape, bool)
            sl = [slice(None)] * 3
            sl[axis] = -1 if side > 0 else 0
            outside[tuple(sl)] = True
            surf = active & ((offset < 0) | outside)
            idx = np.where(surf)
            A = np.prod(widths[idx], axis=1) / widths[idx][:, axis]
            d = widths[idx][:, axis] / 2
            p = centers[idx].copy()
            p[:, axis] += side * d
            n = np.zeros_like(p)
            n[:, axis] = side
            data = (ids[idx], A, k[idx] * A / d, props[region[idx], 2], p, n)
            for flag, ls in ((outside[idx], outer), (~outside[idx], inner)):
                if np.any(flag):
                    ls.append(tuple(v[flag] for v in data))
        a = np.take(np.arange(shape[axis]), range(shape[axis] - 1))
        b = a + 1
        left = np.take(ids, a, axis=axis)
        right = np.take(ids, b, axis=axis)
        valid = (left >= 0) & (right >= 0)
        wl = np.take(widths, a, axis=axis)[valid]
        wr = np.take(widths, b, axis=axis)[valid]
        kl = np.take(k, a, axis=axis)[valid]
        kr = np.take(k, b, axis=axis)[valid]
        A = np.prod(wl, axis=1) / wl[:, axis]
        G = A / (wl[:, axis] / (2 * kl) + wr[:, axis] / (2 * kr))
        ii.append(left[valid])
        jj.append(right[valid])
        gg.append(G)
    i = np.concatenate(ii)
    j = np.concatenate(jj)
    G = np.concatenate(gg)
    N = len(vol)
    K = coo_matrix(
        (np.r_[G, G, -G, -G], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(N, N)
    ).tocsc()

    def pack(rows):
        return (
            tuple(np.concatenate([r[k] for r in rows], axis=0) for k in range(6))
            if rows
            else (
                np.array([], int),
                np.array([]),
                np.array([]),
                np.array([]),
                np.empty((0, 3)),
                np.empty((0, 3)),
            )
        )

    return dict(
        points=centers[active],
        region=region[active],
        volume=vol,
        capacity=capacity,
        edge_i=i,
        edge_j=j,
        edge_g=G,
        K=K,
        inner=pack(inner),
        outer=pack(outer),
    )


def irradiance_flux(T, inner, P):
    ids, A, g, e, _, _ = inner
    tc = T[ids]
    coef = SB * A * e
    if P == 0 and np.ptp(tc) == 0:
        return np.zeros_like(tc), tc.copy(), float(tc[0])

    def face(tr):
        ts = tc.copy()
        for _ in range(9):
            ts -= (g * (ts - tc) - coef * (tr**4 - ts**4)) / (g + 4 * coef * ts**3)
        return g * (ts - tc), ts

    lo = max(1.0, float(np.min(tc)) - 1)
    hi = max(float(np.max(tc)), lo) + 100
    while np.sum(face(hi)[0]) < P:
        hi += 100
        if hi > 1500:
            raise ValueError("Radiant-node temperature exceeded scoped thermal reference")
    for _ in range(45):
        mid = (lo + hi) / 2
        if np.sum(face(mid)[0]) < P:
            lo = mid
        else:
            hi = mid
    tr = (lo + hi) / 2
    q, ts = face(tr)
    return q, ts, tr


def exterior_flux(T, outer, h, epsilon, ambient):
    ids, A, g, _, _, _ = outer
    tc = T[ids]
    ts = tc.copy()
    for _ in range(9):
        F = h * A * (ts - ambient) + epsilon * SB * A * (ts**4 - ambient**4)
        ts -= (g * (tc - ts) - F) / (-g - h * A - 4 * epsilon * SB * A * ts**3)
    return g * (tc - ts), ts


def power_schedule(c, t):
    # Exact average power over each step, including a cut-off crossing.
    return c.power_w * np.clip((c.heat_fraction * c.duration_s - t[:-1]) / np.diff(t), 0.0, 1.0)


def solve(c):
    axes, coords, regions = build_mesh(c)
    m = assemble_grid(axes, regions)
    t = np.linspace(0, c.duration_s, c.n_steps + 1)
    dt = t[1]
    P = power_schedule(c, t)
    C = m["capacity"]
    K = m["K"]
    step = factorized(K + diags(C / dt))
    T = np.full((len(t), len(C)), c.ambient_k, dtype=float)
    Qi = []
    Qo = []
    Si = []
    So = []
    Tr = []
    for j in range(c.n_steps):
        qi, si, tr = irradiance_flux(T[j], m["inner"], P[j])
        qo, so = exterior_flux(T[j], m["outer"], c.outer_h_w_m2k, c.outer_emissivity, c.ambient_k)
        b = np.bincount(m["inner"][0], weights=qi, minlength=len(C)) - np.bincount(
            m["outer"][0], weights=qo, minlength=len(C)
        )
        T[j + 1] = c.ambient_k + step(C / dt * (T[j] - c.ambient_k) + b)
        if (
            not np.all(np.isfinite(T[j + 1]))
            or np.min(T[j + 1]) < c.ambient_k - 1e-6
            or np.max(T[j + 1]) > 1100
        ):
            raise ValueError("Native temperature outside illustrative material scope")
        Qi.append(qi)
        Qo.append(qo)
        Si.append(si)
        So.append(so)
        Tr.append(tr)
    return dict(
        points_m=m["points"],
        material_region=m["region"],
        cell_volume_m3=m["volume"],
        capacity_j_k=C,
        inner_points_m=m["inner"][4],
        inner_normals=m["inner"][5],
        outer_points_m=m["outer"][4],
        outer_normals=m["outer"][5],
        time_s=t,
        power_w=P,
        temperature_k=T,
        inner_flux_w=np.array(Qi),
        outer_flux_w=np.array(Qo),
        inner_surface_k=np.array(Si),
        outer_surface_k=np.array(So),
        radiant_node_k=np.array(Tr),
    )


def audit(c, r):
    ax, coords, reg = build_mesh(c)
    m = assemble_grid(ax, reg)
    C = m["capacity"]
    K = m["K"]
    for k, v in (
        ("points_m", m["points"]),
        ("material_region", m["region"]),
        ("cell_volume_m3", m["volume"]),
        ("capacity_j_k", C),
        ("inner_points_m", m["inner"][4]),
        ("inner_normals", m["inner"][5]),
        ("outer_points_m", m["outer"][4]),
        ("outer_normals", m["outer"][5]),
    ):
        if not np.array_equal(r[k], v):
            raise ValueError("Native geometry/material archive mismatch")
    t = np.linspace(0, c.duration_s, c.n_steps + 1)
    dt = t[1]
    P = power_schedule(c, t)
    if not np.array_equal(r["time_s"], t) or not np.array_equal(r["power_w"], P):
        raise ValueError("Native time/power mismatch")
    T = r["temperature_k"]
    Q = r["inner_flux_w"]
    outer_flow = r["outer_flux_w"]
    S = r["inner_surface_k"]
    U = r["outer_surface_k"]
    Tr = r["radiant_node_k"]
    if T.shape != (len(t), len(C)) or not np.all(np.isfinite(T)):
        raise ValueError("Native invalid thermal field")
    ii, A, g, e, *_ = m["inner"]
    oo, B, k, _, *_ = m["outer"]
    dtE = np.diff(T, axis=0) * C
    qrad = SB * A * e * (Tr[:, None] ** 4 - S**4)
    qout = c.outer_h_w_m2k * B * (U - c.ambient_k) + c.outer_emissivity * SB * B * (
        U**4 - c.ambient_k**4
    )
    qi = g * (S - T[:-1, ii])
    qo = k * (T[:-1, oo] - U)
    scale = max(float(np.sum(abs(P)) * dt), 1.0)
    local = 0.0
    for j in range(c.n_steps):
        ext = np.bincount(ii, weights=Q[j], minlength=len(C)) - np.bincount(
            oo, weights=outer_flow[j], minlength=len(C)
        )
        local += np.sum(abs(dtE[j] + dt * (K @ T[j + 1] - ext)))
    global_E = np.sum(dtE, axis=1) - dt * (P - np.sum(outer_flow, axis=1))
    expected_volume = np.prod(
        [v[-1] for v in ax]
    ) - c.cavity_length_m * c.cavity_width_m * c.cavity_height_m * (1 - c.sample_fraction**3)
    sample = m["region"] == 6
    door = np.isin(m["region"], [4, 5])
    return {
        "local_energy_relative": float(local / scale),
        "global_energy_relative": float(np.max(abs(np.cumsum(global_E))) / scale),
        "radiant_node_balance_relative": float(np.sum(abs(np.sum(Q, axis=1) - P)) * dt / scale),
        "surface_physics_relative": float(
            dt
            * (
                np.sum(abs(Q - qrad))
                + np.sum(abs(Q - qi))
                + np.sum(abs(outer_flow - qout))
                + np.sum(abs(outer_flow - qo))
            )
            / scale
        ),
        "volume_relative": abs(np.sum(m["volume"]) - expected_volume) / expected_volume,
        "initial_max_error_k": float(np.max(abs(T[0] - c.ambient_k))),
        "electric_energy_j": float(np.sum(P) * dt),
        "ambient_loss_j": float(np.sum(outer_flow) * dt),
        "stored_energy_j": float(np.sum((T[-1] - T[0]) * C)),
        "sample_peak_k": float(np.max(T[:, sample])),
        "sample_final_mean_k": float(np.average(T[-1, sample], weights=C[sample])),
        "door_peak_k": float(np.max(T[:, door])),
        "outer_peak_k": float(np.max(U)),
        "radiant_node_peak_k": float(np.max(Tr)),
    }


def analytic_box_control(n, steps):
    """Independent insulated homogeneous box cosine decay using same conductance builder."""
    axes = [np.linspace(0, 1, n + 1), np.linspace(0, 0.8, n + 1), np.linspace(0, 0.6, n + 1)]
    m = assemble_grid(axes, np.ones((n, n, n), int))
    C = m["capacity"]
    K = m["K"]
    alpha = PROPS[1, 0] / PROPS[1, 1]
    duration = 0.1 / (alpha * np.pi**2)
    dt = duration / steps
    step = factorized(K + diags(C / dt))
    # Cosine has zero normal flux at both x ends. Exact cell-average factor.
    initial = np.cos(np.pi * m["points"][:, 0]) * np.sinc(1 / (2 * n))
    T = initial.copy()
    for _ in range(steps):
        T = step(C / dt * T)
    ref = initial * np.exp(-alpha * np.pi**2 * duration)
    return {
        "analytic_relative_l2": float(np.linalg.norm(T - ref) / np.linalg.norm(ref)),
        "inventory_relative": float(abs(np.sum(C * (T - initial))) / np.sum(C * abs(initial))),
    }
