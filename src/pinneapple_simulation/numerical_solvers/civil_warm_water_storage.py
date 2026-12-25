"""Ordinary terrestrial nonpressurized warm-water sensible heat storage.

Radially lumped axial water bins and annular r-z insulation finite volumes,
constant illustrative properties, linear film/end losses, passive cooldown.
No pressure/structure, buoyancy model, fuels, aerospace or qualification.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.linalg import expm
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized


@dataclass(frozen=True)
class WaterStorageConfig:
    radius_m: float = 0.45
    height_m: float = 1.3
    insulation_m: float = 0.08
    conductivity_w_m_k: float = 0.045
    insulation_capacity_j_m3_k: float = 65000.0
    inner_h_w_m2_k: float = 35.0
    outer_h_w_m2_k: float = 8.0
    end_u_w_m2_k: float = 0.35
    bottom_rise_k: float = 22.0
    top_delta_k: float = 14.0
    insulation_initial_rise_k: float = 0.0
    duration_s: float = 14400.0
    nr: int = 6
    nz: int = 12
    steps: int = 80

    def __post_init__(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or not 0.25 <= self.radius_m <= 0.7
            or not 0.7 <= self.height_m <= 2
            or not 0.035 <= self.insulation_m <= 0.16
            or not 0.025 <= self.conductivity_w_m_k <= 0.09
            or not 3e4 <= self.insulation_capacity_j_m3_k <= 2e5
            or not 5 <= self.inner_h_w_m2_k <= 100
            or not 0 <= self.outer_h_w_m2_k <= 25
            or not 0 <= self.end_u_w_m2_k <= 2
            or not 10 <= self.bottom_rise_k <= 30
            or not 0 <= self.top_delta_k <= 20
            or self.bottom_rise_k + self.top_delta_k > 42
            or not 0 <= self.insulation_initial_rise_k <= self.bottom_rise_k
            or not 1800 <= self.duration_s <= 28800
            or not isinstance(self.nr, int)
            or not 1 <= self.nr <= 32
            or not isinstance(self.nz, int)
            or not 1 <= self.nz <= 72
            or not isinstance(self.steps, int)
            or self.steps < 4
        ):
            raise ValueError("Outside ordinary nonpressurized terrestrial warm-water storage scope")


WATER_CAPACITY = 4.18e6
WATER_AXIAL_K = 0.60


def mesh(c):
    r = np.r_[0.0, np.linspace(c.radius_m, c.radius_m + c.insulation_m, c.nr + 1)]
    z = np.linspace(0, c.height_m, c.nz + 1)
    dz = z[1] - z[0]
    rc = np.r_[0.0, np.sqrt(r[1:-1] * r[2:])]
    areas = np.pi * np.diff(r * r)
    vol = np.broadcast_to((areas * dz)[:, None], (c.nr + 1, c.nz)).copy()
    M = vol * np.r_[WATER_CAPACITY, np.full(c.nr, c.insulation_capacity_j_m3_k)][:, None]
    return r, z, rc, vol, M


def network(c):
    r, z, rc, vol, M = mesh(c)
    dz = z[1] - z[0]
    ids = np.arange(vol.size).reshape(vol.shape)
    i = []
    j = []
    g = []
    bi = []
    bg = []
    kind = []
    A = np.pi * np.diff(r * r)
    k = c.conductivity_w_m_k
    for k0 in range(c.nr):
        if k0 == 0:
            R = 1 / (c.inner_h_w_m2_k * 2 * np.pi * c.radius_m * dz) + np.log(
                rc[1] / c.radius_m
            ) / (2 * np.pi * k * dz)
        else:
            R = np.log(rc[k0 + 1] / rc[k0]) / (2 * np.pi * k * dz)
        i.extend(ids[k0])
        j.extend(ids[k0 + 1])
        g.extend(np.full(c.nz, 1 / R))
    for k0 in range(c.nr + 1):
        i.extend(ids[k0, :-1])
        j.extend(ids[k0, 1:])
        g.extend(np.full(c.nz - 1, (WATER_AXIAL_K if k0 == 0 else k) * A[k0] / dz))
    if c.outer_h_w_m2_k > 0:
        R = np.log(r[-1] / rc[-1]) / (2 * np.pi * k * dz) + 1 / (
            c.outer_h_w_m2_k * 2 * np.pi * r[-1] * dz
        )
        bi.extend(ids[-1])
        bg.extend(np.full(c.nz, 1 / R))
        kind.extend(np.zeros(c.nz, int))
    if c.end_u_w_m2_k > 0:
        bi.extend([ids[0, 0], ids[0, -1]])
        bg.extend([c.end_u_w_m2_k * A[0]] * 2)
        kind.extend([1, 1])
    return (
        r,
        z,
        rc,
        vol,
        M,
        np.asarray(i, int),
        np.asarray(j, int),
        np.asarray(g),
        np.asarray(bi, int),
        np.asarray(bg),
        np.asarray(kind, int),
    )


def initial(c, net):
    _, z, _, vol, *_ = net
    T = np.full(vol.shape, c.insulation_initial_rise_k, dtype=float)
    T[0] = c.bottom_rise_k + c.top_delta_k * (z[:-1] + z[1:]) / (2 * c.height_m)
    return T.ravel()


def heat_out(net, t):
    _, _, _, vol, _, i, j, g, bi, bg, _ = net
    f = g * (t[i] - t[j])
    bf = bg * t[bi]
    out = np.zeros(vol.size)
    np.add.at(out, i, f)
    np.add.at(out, j, -f)
    np.add.at(out, bi, bf)
    return out, bf, f


def solve(c):
    net = network(c)
    r, z, rc, vol, M, i, j, g, bi, bg, kind = net
    d = np.zeros(vol.size)
    np.add.at(d, bi, bg)
    ids = np.arange(vol.size)
    K = coo_matrix(
        (np.r_[g, g, -g, -g, d], (np.r_[i, j, i, j, ids], np.r_[i, j, j, i, ids])),
        shape=(vol.size, vol.size),
    ).tocsc()
    times = np.linspace(0, c.duration_s, c.steps + 1)
    dt = times[1] - times[0]
    mass = M.ravel()
    run = factorized((diags(mass) + dt * K).tocsc())
    T = initial(c, net)
    H = [T.copy()]
    boundary = []
    inner = []
    for _ in range(c.steps):
        T = run(mass * T)
        if np.min(T) < -1e-10:
            raise ValueError("Passive thermal nonnegativity violated")
        H.append(T.copy())
        _, bf, f = heat_out(net, T)
        boundary.append(bf)
        inner.append(f[: c.nz])
    H = np.asarray(H)
    integ = dt * np.sum(H[1:], axis=0)
    return dict(
        r_edges=r,
        z_edges=z,
        r_query=rc,
        volume_m3=vol,
        capacity_j_k=M,
        times_s=times,
        history_rise_k=H,
        integral_k_s=integ,
        boundary_flux_w=np.asarray(boundary),
        water_wall_flux_w=np.asarray(inner),
    )


def diagnostics(c, final, integral, *, net=None):
    net = network(c) if net is None else net
    r, z, rc, vol, M, i, j, g, bi, bg, kind = net
    M = M.ravel()
    t0 = initial(c, net)
    if (
        final.shape != M.shape
        or integral.shape != M.shape
        or not np.isfinite(final).all()
        or not np.isfinite(integral).all()
    ):
        raise ValueError("Complete water and insulation thermal field required")
    out, bf, f = heat_out(net, integral)
    stored = M * (final - t0)
    res = stored + out
    scale = max(float(np.dot(M, t0)), 1e-12)
    top = c.bottom_rise_k + c.top_delta_k
    exact_water = np.pi * c.radius_m**2 * c.height_m
    exact_shell = np.pi * ((c.radius_m + c.insulation_m) ** 2 - c.radius_m**2) * c.height_m
    wm = M[: c.nz]
    sm = M[c.nz :]
    water_loss = float(f[: c.nz].sum())
    ends = float(bf[kind == 1].sum())
    # Internal axial flux cancels under sum over all water bins.
    wb = float(stored[: c.nz].sum() + water_loss + ends)
    sb = float(stored[c.nz :].sum() + bf[kind == 0].sum() - water_loss)
    return dict(
        volume_relative=max(
            abs(float(vol[0].sum()) - exact_water) / exact_water,
            abs(float(vol[1:].sum()) - exact_shell) / exact_shell,
        ),
        local_energy_relative=float(np.sum(abs(res))) / scale,
        global_energy_relative=abs(float(res.sum())) / scale,
        water_energy_relative=abs(wb) / scale,
        insulation_energy_relative=abs(sb) / scale,
        bounds_relative=max(
            0.0,
            float(-final.min()),
            float(final.max() - top),
            float(-integral.min()) / c.duration_s,
            float(integral.max() / c.duration_s - top),
        )
        / top,
        initial_stored_j=scale,
        final_stored_j=float(np.dot(M, final)),
        ambient_loss_j=float(bf.sum()),
        radial_loss_j=float(bf[kind == 0].sum()),
        end_loss_j=ends,
        water_wall_transfer_j=water_loss,
        mean_water_rise_k=float(np.dot(wm, final[: c.nz]) / wm.sum()),
        mean_insulation_rise_k=float(np.dot(sm, final[c.nz :]) / sm.sum()),
        water_top_bottom_difference_k=float(final[c.nz - 1] - final[0]),
    )


def two_node_exact(c):
    if c.nr != 1 or c.nz != 1:
        raise ValueError("Two-capacity control requires one water bin and one insulation shell")
    R = c.radius_m
    Ro = R + c.insulation_m
    mid = np.sqrt(R * Ro)
    H = c.height_m
    k = c.conductivity_w_m_k
    Cw = WATER_CAPACITY * np.pi * R**2 * H
    Ci = c.insulation_capacity_j_m3_k * np.pi * (Ro**2 - R**2) * H
    Gi = 1 / (1 / (c.inner_h_w_m2_k * 2 * np.pi * R * H) + np.log(mid / R) / (2 * np.pi * k * H))
    Go = (
        0.0
        if c.outer_h_w_m2_k == 0
        else 1
        / (np.log(Ro / mid) / (2 * np.pi * k * H) + 1 / (c.outer_h_w_m2_k * 2 * np.pi * Ro * H))
    )
    Ge = 2 * c.end_u_w_m2_k * np.pi * R * R
    A = np.array([[-(Gi + Ge) / Cw, Gi / Cw], [Gi / Ci, -(Gi + Go) / Ci]])
    return expm(A * c.duration_s) @ np.array(
        [c.bottom_rise_k + c.top_delta_k / 2, c.insulation_initial_rise_k]
    )


def audit(c, r):
    net = network(c)
    re, ze, rc, vol, M, *_ = net
    times = np.linspace(0, c.duration_s, c.steps + 1)
    dt = times[1] - times[0]
    H = r["history_rise_k"]
    for key, v in (
        ("r_edges", re),
        ("z_edges", ze),
        ("r_query", rc),
        ("volume_m3", vol),
        ("capacity_j_k", M),
        ("times_s", times),
    ):
        if not np.array_equal(r[key], v):
            raise ValueError(f"Native water storage archive mesh mismatch: {key}")
    if (
        H.shape != (len(times), vol.size)
        or not np.array_equal(H[0], initial(c, net))
        or not np.isfinite(H).all()
    ):
        raise ValueError("Native storage history mismatch")
    integral = dt * np.sum(H[1:], axis=0)
    if not np.array_equal(integral, r["integral_k_s"]):
        raise ValueError("Native storage integral mismatch")
    scale = max(float(np.dot(M.ravel(), H[0])), 1e-12)
    step = 0.0
    for k in range(c.steps):
        out, bf, f = heat_out(net, H[k + 1])
        if not np.array_equal(bf, r["boundary_flux_w"][k]) or not np.array_equal(
            f[: c.nz], r["water_wall_flux_w"][k]
        ):
            raise ValueError("Native storage flux history mismatch")
        step = max(step, float(np.sum(abs(M.ravel() * (H[k + 1] - H[k]) + dt * out))) / scale)
    d = diagnostics(c, H[-1], integral, net=net)
    d["step_energy_relative"] = step
    if c.nr == c.nz == 1:
        exact = two_node_exact(c)
        d["two_node_relative_l2"] = float(
            np.linalg.norm(H[-1] - exact) / max(np.linalg.norm(exact), 1e-12)
        )
    return d
